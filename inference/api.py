"""Serve one model through a bounded application programming interface (API).

HTTP means Hypertext Transfer Protocol. SSE means server-sent events.
Read the request body before watching disconnects. Preserve one deadline across all request stages.
Hold admission through stream delivery and engine cleanup. Record one final outcome per request.

Flow: Read settings → Open shared client → Check request schema → Create deadline and
session → Acquire admission → Check backend readiness → Open upstream response → Read events →
Observe output and usage → Deliver text or events → Confirm cleanup → Release or retain slot → Record final outcome
"""
from __future__ import annotations

import argparse
import asyncio
import math
import os
import re
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

from telemetry.metrics import record_outcome
from .cancellation import ClientDisconnected, cancel_and_wait, run_with_deadline, watch_disconnect
from .client import BackendError, BackendInputError, EngineClient, RequestHandle
from .concurrency import AdmissionController, AdmissionRejected, QueueTimeout, finish_cleanup
from .config import ServiceConfig, load_service_config, validate_service_config
from .request import InferenceRequest
from .streaming import StreamError, StreamEvent, collect_text, encode_event
from .timeout import ExecutionTimeout, check, compute_deadline, queue_budget_s


class GenRequest(BaseModel):
    """Define checked generation input at module level for schema resolution.

    Flow: Request data received → Check field types and limits → Check prompt text → Create
    checked input
    If schema fails: Validation handler records invalid input → Return field errors
    """

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    prompt: str = Field(min_length=1, max_length=65536, strict=True)
    max_tokens: int = Field(default=128, ge=1, strict=True)
    priority: int = Field(default=1, ge=0, le=2, strict=True)
    timeout_s: float | None = Field(default=None, gt=0, strict=True)
    stream: bool = Field(default=False, strict=True)

    @field_validator("prompt")
    @classmethod
    def check_prompt(cls, value: str) -> str:
        """Reject a prompt that contains only space characters.

        Flow: Prompt received → Remove surrounding space for the check → Return original text when
        content exists
        If text contains only spaces: Raise ValueError
        """
        if not value.strip():
            raise ValueError("prompt must contain text")
        return value


def _benchmark_id(request: Request, header: str) -> str | None:
    """Read a bounded benchmark identity from request metadata.

    Flow: Header name supplied → Read header → Check hexadecimal identity → Return identity or None
    """
    value = request.headers.get(header, "")
    return value if re.fullmatch(r"[a-f0-9]{32}", value) else None


@dataclass
class RequestSession:
    """Own request resources from arrival through the final record.

    Flow: Request session created → Store disconnect watcher → Store acquired slot and handle →
    Complete generation or cleanup → Write one final record
    """

    request: InferenceRequest
    service: Any
    disconnect: asyncio.Task
    slot: Any = None
    handle: RequestHandle | None = None
    finish_task: asyncio.Task | None = None
    admitted_at: float | None = None
    dispatched_at: float | None = None
    first_output_at: float | None = None
    upstream_finished_at: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    run_id: str | None = None
    client_request_id: str | None = None
    warmup: bool = False
    status_code: int | None = None

    async def events(self):
        """Observe upstream text and usage without changing engine events.

        Flow: Engine events arrive → Record first nonempty text time → Read reported token usage →
        Record upstream end time → Yield unchanged events → Close upstream iterator
        If reading stops early: Record upstream stop time → Close upstream iterator
        """
        upstream = self.service.client.stream(self.handle)
        try:
            async for event in upstream:
                if event.done:
                    self.upstream_finished_at = time.monotonic()
                data = event.data or {}
                if data.get("text") and self.first_output_at is None:
                    self.first_output_at = time.monotonic()
                usage = data.get("usage")
                if isinstance(usage, dict):
                    for field in ("prompt_tokens", "completion_tokens"):
                        value = usage.get(field)
                        if type(value) is int and value >= 0:
                            setattr(self, field, value)
                yield event
        finally:
            if self.upstream_finished_at is None:
                self.upstream_finished_at = time.monotonic()
            await finish_cleanup(upstream.aclose())

    async def finish(self, outcome: str) -> None:
        """Complete resource cleanup and record one outcome through repeated task cancellation.

        Flow: Outcome received → Create cleanup task once → Await the same task through cancellation
        → Return after final cleanup and record
        """
        if self.finish_task is None:
            self.finish_task = asyncio.create_task(self._finish(outcome))
        await finish_cleanup(self.finish_task)

    async def _finish(self, outcome: str) -> None:
        """Confirm engine cleanup before releasing capacity. Retain uncertain work for later reconciliation.

        Flow: Outcome received → Confirm incomplete engine work cleanup → Release confirmed slot or
        retain uncertain slot → Stop disconnect watcher → Append one final record
        If confirmation fails: Store pending session → Record abort_unconfirmed
        """
        confirmed = True
        if self.handle is not None and not self.handle.completed:
            try:
                confirmed = await cancel_and_wait(self.handle)
            except Exception:
                confirmed = False
        if self.slot is not None:
            if confirmed:
                await self.slot.__aexit__(None, None, None)
            else:
                self.service.pending[self.request.request_id] = self
        self.disconnect.cancel()
        await asyncio.gather(self.disconnect, return_exceptions=True)
        finished = time.monotonic()
        await asyncio.to_thread(record_outcome, self.service.cfg.telemetry_path, {
            "record_kind": "service", "run_id": self.run_id,
            "client_request_id": self.client_request_id, "warmup": self.warmup,
            "endpoint": "gateway", "status_code": self.status_code,
            "request_id": self.request.request_id,
            "runtime": self.service.cfg.runtime,
            "model": self.service.cfg.model["logical_name"],
            "served_model_name": self.service.cfg.model["served_model_name"],
            "arrival_monotonic_s": self.request.arrival_time,
            "deadline_monotonic_s": self.request.deadline,
            "admitted_monotonic_s": self.admitted_at,
            "dispatched_monotonic_s": self.dispatched_at,
            "first_output_monotonic_s": self.first_output_at,
            "finished_monotonic_s": finished,
            "total_ms": (finished - self.request.arrival_time) * 1000,
            "first_output_ms": None if self.first_output_at is None else (self.first_output_at - self.request.arrival_time) * 1000,
            "queue_wait_ms": None if self.slot is None else self.slot.queue_wait_ms,
            "upstream_ms": None if self.dispatched_at is None or self.upstream_finished_at is None else (self.upstream_finished_at - self.dispatched_at) * 1000,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "token_count_method": "engine_reported_usage" if self.prompt_tokens is not None or self.completion_tokens is not None else None,
            "outcome": outcome if confirmed else "abort_unconfirmed",
            "requested_outcome": outcome,
            "abort_confirmed": confirmed if self.handle and not self.handle.completed else None,
        })


class ServiceState:
    """Store one controller, engine client, and uncertain cleanup set.

    Flow: Create one controller and client → Track uncertain sessions → Retry cleanup during
    readiness → Permit dispatch when backend state is ready
    """

    def __init__(self, cfg: ServiceConfig, client: Any):
        """Create service state for one backend and one process.

        Flow: Settings and client received → Create admission controller → Create pending session
        mapping → Create reconciliation lock
        """
        self.cfg, self.client = cfg, client
        self.controller = AdmissionController(cfg.admission)
        self.pending: dict[str, RequestSession] = {}
        self.guard = asyncio.Lock()

    async def ready(self) -> bool:
        """Retry uncertain aborts. Permit dispatch only after all aborts and backend checks succeed.

        Flow: Acquire reconciliation lock → Retry pending aborts → Release confirmed pending slots →
        Check backend identity and health → Return readiness
        If pending work remains or cleanup fails: Return False
        If caller cancels during release: Finish release and remove pending ownership
        """
        async with self.guard:
            for request_id, session in list(self.pending.items()):
                try:
                    confirmed = await cancel_and_wait(session.handle)
                except Exception:
                    return False
                if confirmed:
                    await finish_cleanup(session.slot.__aexit__(None, None, None))
                    del self.pending[request_id]
            return not self.pending and await self.client.ready()


def _error(error: BaseException) -> tuple[int, str, dict[str, str]]:
    """Map known request failures to response status, reason, and retry headers.

    Flow: Failure received → Check known failure type → Select status, outcome, and retry header
    → Return error mapping
    """
    if isinstance(error, AdmissionRejected):
        return 429, "queue_full", {"Retry-After": str(math.ceil(error.retry_after_s))}
    if isinstance(error, QueueTimeout):
        return 504, "queue_timeout", {}
    if isinstance(error, ExecutionTimeout):
        return 504, "execution_timeout", {}
    if isinstance(error, (ClientDisconnected, asyncio.CancelledError)):
        return 499, "cancelled", {}
    if isinstance(error, BackendInputError):
        return 422, "invalid_input", {}
    return 503, "backend_error", {}


class ControlledStreamResponse(Response):
    """Deliver events with deadline and disconnect control after upstream headers arrive.

    Flow: Upstream response open → Send stream headers → Read and send events within deadline →
    Close generator → Finish session cleanup and record
    """

    media_type = "text/event-stream"

    def __init__(self, session: RequestSession):
        """Store stream ownership and set response headers without a fixed body length.

        Flow: Session received → Set event response type and headers → Remove fixed body length →
        Store session ownership
        """
        super().__init__(status_code=200, headers={"Cache-Control": "no-cache",
                                                 "X-Request-Id": session.request.request_id})
        del self.headers["content-length"]
        self.session = session

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        """Send stream events under the original deadline. Record failures after headers as stream errors.

        Flow: Send headers → Read next event under request control → Send event → End response at
        final marker → Close generator → Finish session
        If stream fails after headers: Select outcome → Send error event when connected → Complete
        session cleanup
        """
        session = self.session
        outcome = "completed"
        events = None
        try:
            await run_with_deadline(send({"type": "http.response.start", "status": 200,
                                         "headers": self.raw_headers}),
                                    session.request.deadline, session.disconnect)
            events = session.events()
            while True:
                try:
                    event = await run_with_deadline(anext(events), session.request.deadline, session.disconnect)
                except StopAsyncIteration:
                    raise StreamError("engine ended without a final event") from None
                await run_with_deadline(send({"type": "http.response.body", "body": encode_event(event),
                                             "more_body": not event.done}), session.request.deadline, session.disconnect)
                if event.done:
                    break
        except (Exception, asyncio.CancelledError) as error:
            _, outcome, _ = _error(error)
            if outcome != "cancelled":
                try:
                    await asyncio.wait_for(send({"type": "http.response.body",
                        "body": encode_event(StreamEvent({"reason": outcome}, "error")),
                        "more_body": False}), timeout=1.0)
                except (OSError, asyncio.TimeoutError):
                    pass
        finally:
            try:
                if events is not None:
                    await finish_cleanup(events.aclose())
            finally:
                await session.finish(outcome)


class DisconnectedResponse(Response):
    """Finish a disconnected request without sending response data.

    Flow: Disconnect detected → Create response object → Return control without sending response
    data
    """

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        """Return without transport writes because the caller has closed the connection.

        Flow: Closed connection received → Skip transport writes → Return None
        """
        return None


def create_app(cfg: ServiceConfig | str = "configs/service.yaml", *, client: Any = None) -> FastAPI:
    """Create the common service from checked settings and an optional controlled test backend.

    Flow: Settings received → Load or check configuration → Create service state → Register
    lifecycle and handlers → Return application
    """
    cfg = load_service_config(cfg) if isinstance(cfg, str) else validate_service_config(cfg)
    state = ServiceState(cfg, client or EngineClient(cfg))

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        """Open the shared client at startup. Retry uncertain cleanup before closing connections.

        Flow: Application starts → Open shared client → Yield serving period → Retry pending cleanup
        at shutdown → Close shared client even if reconciliation fails
        """
        await state.client.open()
        try:
            yield
        finally:
            try:
                await state.ready()
            finally:
                await finish_cleanup(state.client.close())

    server = FastAPI(title="Single model inference service", lifespan=lifespan)
    server.state.service = state

    @server.exception_handler(RequestValidationError)
    async def invalid(request: Request, error: RequestValidationError) -> JSONResponse:
        """Record invalid input once and return serializable field errors.

        Flow: Schema error received → Create request identity → Record invalid input → Build field
        errors → Return status 422
        """
        request_id = uuid.uuid4().hex
        await asyncio.to_thread(record_outcome, cfg.telemetry_path, {
            "request_id": request_id, "runtime": cfg.runtime, "model": cfg.model["logical_name"],
            "record_kind": "service", "endpoint": "gateway", "status_code": 422,
            "run_id": _benchmark_id(request, "X-Benchmark-Run-Id"),
            "client_request_id": _benchmark_id(request, "X-Benchmark-Request-Id"),
            "warmup": request.headers.get("X-Benchmark-Warmup") == "1",
            "outcome": "invalid_input", "finished_monotonic_s": time.monotonic(),
        })
        fields = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in error.errors()]
        return JSONResponse({"detail": fields, "request_id": request_id}, status_code=422)

    @server.get("/health")
    async def health() -> dict:
        """Return process health and current admission counts.

        Flow: Health request received → Read process identity and admission counts → Count pending
        aborts → Return process health
        """
        return {"ok": True, "process_id": os.getpid(), "runtime": cfg.runtime, "model": cfg.model["logical_name"],
                "admission": state.controller.snapshot(), "abort_pending": len(state.pending)}

    @server.get("/ready")
    async def readiness() -> JSONResponse:
        """Return readiness from model identity, engine health, and cleanup state.

        Flow: Readiness request received → Retry uncertain cleanup and check backend → Return status
        200 or 503 with readiness state
        """
        ready = await state.ready()
        return JSONResponse({"ready": ready}, status_code=200 if ready else 503)

    @server.post("/generate")
    async def generate(req: GenRequest, request: Request) -> Response:
        """Check input, acquire admission, and execute within one deadline. Preserve ownership through cleanup.

        Flow: Input checked → Set one deadline → Start disconnect watcher → Check output limit and
        pending work → Acquire slot → Check readiness → Open upstream response → Stream or collect
        output
        At completion or failure: Finish session unless stream response owns cleanup
        If request fails: Map error → Return field, retry, or timeout response
        If caller disconnects: Return without transport writes
        """
        started = time.monotonic()
        envelope = InferenceRequest(prompt=req.prompt, max_tokens=req.max_tokens,
            priority=req.priority, arrival_time=started,
            deadline=compute_deadline(cfg.timeouts, req.priority, req.timeout_s, now=started))
        session = RequestSession(envelope, state, asyncio.create_task(watch_disconnect(request)),
            run_id=_benchmark_id(request, "X-Benchmark-Run-Id"),
            client_request_id=_benchmark_id(request, "X-Benchmark-Request-Id"),
            warmup=request.headers.get("X-Benchmark-Warmup") == "1")
        outcome = "completed"
        try:
            if req.max_tokens > cfg.max_output_tokens:
                outcome = "invalid_input"
                session.status_code = 422
                return JSONResponse({"detail": [{"loc": ["body", "max_tokens"],
                    "msg": f"max_tokens must be <= {cfg.max_output_tokens}"}]}, status_code=422)
            if state.pending:
                raise BackendError("engine cleanup is pending")
            slot = state.controller.slot(req.priority, queue_budget_s(envelope.deadline, cfg.admission.max_queue_wait_s))

            async def acquire() -> None:
                """Acquire admission and store ownership before another task can cancel this operation.

                Flow: Slot context received → Await admission → Store slot ownership immediately → Record
                admission time
                """
                await slot.__aenter__()
                session.slot, session.admitted_at = slot, time.monotonic()

            try:
                await run_with_deadline(acquire(), envelope.deadline, session.disconnect)
            except ExecutionTimeout as error:
                raise QueueTimeout("total budget expired during admission") from error
            if not await run_with_deadline(state.ready(), envelope.deadline, session.disconnect):
                raise BackendError("backend is not ready")
            budget = check(envelope.deadline, "dispatch")
            if state.pending:
                raise BackendError("engine cleanup is pending")
            session.handle = RequestHandle(envelope, state.client)
            session.dispatched_at = time.monotonic()
            await run_with_deadline(state.client.open_request(envelope, budget, session.handle),
                                    envelope.deadline, session.disconnect)
            session.status_code = 200
            if req.stream:
                return ControlledStreamResponse(session)
            result = await run_with_deadline(collect_text(session.events()),
                                            envelope.deadline, session.disconnect)
            return JSONResponse({**result, "request_id": envelope.request_id,
                "prompt": req.prompt, "model": cfg.model["logical_name"], "runtime": cfg.runtime,
                "served_model_name": cfg.model["served_model_name"]})
        except (Exception, asyncio.CancelledError) as error:
            status, outcome, headers = _error(error)
            session.status_code = status
            if outcome == "cancelled":
                return DisconnectedResponse(status_code=499)
            body = {"reason": outcome, "request_id": envelope.request_id}
            if isinstance(error, BackendInputError):
                body["detail"] = [{"loc": ["body"], "msg": str(error)}]
            return JSONResponse(body,
                                status_code=status, headers=headers)
        finally:
            if not (req.stream and session.handle is not None and outcome == "completed"):
                await session.finish(outcome)

    return server


def main() -> None:
    """Read service settings and start one service worker.

    Flow: Read command arguments → Load checked service settings → Create application → Start
    one service worker
    """
    import uvicorn

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/service.yaml")
    cfg = load_service_config(parser.parse_args().config)
    uvicorn.run(create_app(cfg), host=cfg.host, port=cfg.port, workers=1)


if __name__ == "__main__":
    main()
