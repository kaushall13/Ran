"""Limit request bodies and upload time before schema parsing.

HTTP means Hypertext Transfer Protocol. ASGI means Asynchronous Server Gateway Interface.
Create one request identity before reading the body. Reuse the existing admission controller.
Count received body bytes without using the Content-Length header.
Use the service maximum during upload. Check body-specific deadlines after parsing.
Replay only a complete body. Close a connection when rejection leaves body data unread.

Flow: Request arrives → Create request context → Acquire intake permit → Read bounded body →
Replay body → Check schema → Run service → Release intake permit
If intake fails: Record outcome → Send bounded error response → Release intake permit
"""
from __future__ import annotations

import asyncio
import math
import re
import time
import uuid
from dataclasses import dataclass
from typing import Any

from fastapi.responses import JSONResponse

from telemetry.metrics import record_outcome
from .cancellation import ClientDisconnected, send_with_limit
from .concurrency import AdmissionController, finish_cleanup


class BodyTooLarge(Exception):
    """Report that the observed request body exceeds the configured byte limit.

    Flow: Body fragment received → Add fragment bytes → Compare with limit → Raise BodyTooLarge
    """


class UploadTimeout(Exception):
    """Report that the request body did not finish within the upload budget.

    Flow: Upload budget expires → Receive operation stops → Raise UploadTimeout
    """


@dataclass
class RequestContext:
    """Store one request identity and its intake measurements.

    Flow: ASGI request arrives → Store identity and arrival time → Read body → Store byte count and upload time → Record one outcome
    """

    request_id: str
    arrival_time: float
    run_id: str | None = None
    client_request_id: str | None = None
    warmup: bool = False
    body_bytes: int = 0
    upload_ms: float | None = None
    timeout_stage: str | None = None
    recorded: bool = False
    delivery_owned: bool = False


class RequestIntakeMiddleware:
    """Bound generation request bodies before FastAPI parses them.

    Use received bytes for size checks, including uploads without a Content-Length header.
    Keep health and readiness outside the intake permit limit.

    Flow: Receive ASGI scope → Select generation path → Normalize trailing slash → Acquire intake permit → Read or reject body → Replay body → Release permit
    """

    def __init__(self, app: Any, cfg: Any, controller: AdmissionController):
        """Store the service settings, intake controller, and wrapped application.

        Flow: Application, settings, and controller received → Store references → Middleware ready
        """

        self.app = app
        self.cfg = cfg
        self.controller = controller

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        """Bound body reads and unowned error writes. Release intake after application cleanup.

        Flow: Check request path → Create context and bounded error sender → Acquire permit → Read and replay body → Await response owner → Release permit
        If the body is invalid, too large, incomplete, or disconnected: Record and return the applicable result
        """

        if (
            scope["type"] != "http"
            or scope["method"] != "POST"
            or scope["path"] not in ("/generate", "/generate/")
        ):
            await self.app(scope, receive, send)
            return
        if scope["path"] == "/generate/":
            scope = dict(scope)
            scope["path"] = "/generate"
            scope["raw_path"] = b"/generate"

        headers = dict(scope["headers"])
        context = RequestContext(
            request_id=uuid.uuid4().hex,
            arrival_time=time.monotonic(),
            run_id=_benchmark_id(headers.get(b"x-benchmark-run-id", b"")),
            client_request_id=_benchmark_id(headers.get(b"x-benchmark-request-id", b"")),
            warmup=headers.get(b"x-benchmark-warmup") == b"1",
        )
        scope.setdefault("state", {})["intake_context"] = context
        error_deadline: float | None = None

        async def send_error_bounded(message: dict) -> None:
            """Limit unowned response writes to one shared error allowance.

            Flow: ASGI response message arrives → Check response owner → Reuse one error deadline →
            Send under the configured limit or propagate the send failure
            """
            nonlocal error_deadline
            if context.delivery_owned:
                await send(message)
                return
            allowance = min(1.0, self.cfg.send_stall_s)
            if error_deadline is None:
                error_deadline = time.monotonic() + allowance
            await send_with_limit(send, message, deadline=error_deadline,
                                  send_stall_s=allowance)

        if not self.controller.try_intake():
            await self._reject(scope, send_error_bounded, context, 429, "intake_full",
                               retry_after=self.cfg.admission.retry_after_s)
            return

        try:
            encodings = [value.strip().lower() for name, value in scope["headers"]
                         if name.lower() == b"content-encoding"]
            if any(value not in (b"", b"identity") for value in encodings):
                await self._reject(scope, send_error_bounded, context, 415, "unsupported_content_encoding")
                return
            total_deadline = context.arrival_time + self.cfg.timeouts.max_total_s
            upload_deadline = min(total_deadline, context.arrival_time + self.cfg.max_upload_s)
            try:
                body = await _read_body(receive, context, self.cfg.max_body_bytes, upload_deadline)
            except BodyTooLarge:
                await self._reject(scope, send_error_bounded, context, 413, "body_too_large")
                return
            except UploadTimeout:
                total_expired = time.monotonic() >= total_deadline
                status, reason = (504, "execution_timeout") if total_expired else (408, "upload_timeout")
                context.timeout_stage = "intake" if status == 504 else "upload"
                await self._reject(scope, send_error_bounded, context, status, reason)
                return
            except ClientDisconnected:
                await self._reject(scope, send_error_bounded, context, 499, "cancelled", write_response=False)
                return

            context.upload_ms = (time.monotonic() - context.arrival_time) * 1000.0
            await self.app(scope, _replay_body(body, receive), send_error_bounded)
        except asyncio.CancelledError:
            await finish_cleanup(self._record(context, "cancelled", 499))
            raise
        finally:
            self.controller.release_intake()

    async def _reject(
        self,
        scope: dict,
        send: Any,
        context: RequestContext,
        status: int,
        reason: str,
        *,
        retry_after: float | None = None,
        write_response: bool = True,
    ) -> None:
        """Record one intake failure and send a small response when the connection is open.

        Flow: Failure status and reason received → Store upload time → Append one final record → Send through the shared bounded wrapper or return without writing
        """

        context.upload_ms = (time.monotonic() - context.arrival_time) * 1000.0
        await finish_cleanup(self._record(context, reason, status))
        if not write_response:
            return

        headers = {"Connection": "close"}
        if retry_after is not None:
            headers["Retry-After"] = str(math.ceil(retry_after))
        response = JSONResponse({"reason": reason, "request_id": context.request_id},
                                status_code=status, headers=headers)
        try:
            await response(scope, _empty_receive, send)
        except (OSError, TimeoutError):
            return

    async def _record(self, context: RequestContext, outcome: str, status: int) -> None:
        """Append one service outcome with the request identity and intake measurements.

        Flow: Context and outcome received → Create a checked service record → Append one JSONL line
        """

        if context.recorded:
            return
        finished = time.monotonic()
        await asyncio.to_thread(record_outcome, self.cfg.telemetry_path, {
            "request_id": context.request_id,
            "run_id": context.run_id,
            "client_request_id": context.client_request_id,
            "warmup": context.warmup,
            "record_kind": "service",
            "endpoint": "gateway",
            "runtime": self.cfg.runtime,
            "model": self.cfg.model["logical_name"],
            "status_code": status,
            "outcome": outcome,
            "arrival_monotonic_s": context.arrival_time,
            "finished_monotonic_s": finished,
            "total_ms": (finished - context.arrival_time) * 1000.0,
            "body_bytes": context.body_bytes,
            "upload_ms": context.upload_ms,
            "timeout_stage": context.timeout_stage,
        })
        context.recorded = True


async def _read_body(receive: Any, context: RequestContext, byte_limit: int,
                     deadline: float) -> bytes:
    """Count received body fragments under one byte limit and one monotonic deadline.

    Count encoded bytes before extending one body buffer. Stop immediately when the observed count exceeds the limit.

    Flow: Receive fragment under remaining time → Check ASGI message → Count bytes → Extend bounded buffer → Return complete body
    If size exceeds the limit: Stop reading → Raise BodyTooLarge
    If upload expires: Cancel receive → Raise UploadTimeout
    If the connection closes: Raise ClientDisconnected
    """

    body = bytearray()
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise UploadTimeout
        try:
            message = await asyncio.wait_for(receive(), timeout=remaining)
        except TimeoutError:
            raise UploadTimeout from None
        if message["type"] == "http.disconnect":
            raise ClientDisconnected
        if message["type"] != "http.request":
            raise RuntimeError("unexpected ASGI message during body read")
        fragment = message.get("body", b"")
        if not isinstance(fragment, bytes):
            raise RuntimeError("ASGI request body must contain bytes")
        context.body_bytes += len(fragment)
        if context.body_bytes > byte_limit:
            raise BodyTooLarge
        body.extend(fragment)
        if not message.get("more_body", False):
            return bytes(body)


def _replay_body(body: bytes, receive: Any):
    """Return a receive function that replays the complete body once.

    Flow: Complete body and original receive function received → Yield body once → Forward later disconnect messages
    """

    sent = False

    async def replay() -> dict:
        """Yield the stored body once and then forward original connection messages.

        Flow: Receive called → Check replay state → Yield complete body or await original receive
        """

        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": body, "more_body": False}
        return await receive()

    return replay


async def _empty_receive() -> dict:
    """Return an empty request message for an immediate error response.

    Flow: Response requests an unused receive channel → Return an empty completed body
    """

    return {"type": "http.request", "body": b"", "more_body": False}


def _benchmark_id(value: bytes) -> str | None:
    """Return a benchmark identity only when it has the required hexadecimal form.

    Flow: Header bytes received → Decode ASCII → Check 32 lowercase hexadecimal characters → Return identity or None
    """

    try:
        text = value.decode("ascii")
    except UnicodeDecodeError:
        return None
    return text if re.fullmatch(r"[a-f0-9]{32}", text) else None



