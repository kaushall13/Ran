"""Serve one model through bounded intake, generation, and response delivery.

HTTP means Hypertext Transfer Protocol. SSE means server-sent events.
Limit body bytes and upload time before schema parsing. Start the request deadline at arrival.
Hold admission through stream delivery and engine cleanup. Record one final outcome per request.

Flow: Read settings → Open both clients → Limit and read request body → Check request schema →
Create deadline and session → Count prompt → Check token limits → Acquire admission → Check backend readiness → Open upstream response → Read events →
Observe output and usage → Guard each response write → Confirm cleanup → Release or retain slot → Record final outcome
"""
from __future__ import annotations

import argparse
import asyncio
import logging
import math
import os
import time
import uuid
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from starlette.exceptions import HTTPException

from telemetry.metrics import record_outcome
from .cancellation import (ClientDisconnected, SendStallTimeout, cancel_and_wait,
                           run_with_deadline, send_with_limit, watch_disconnect)
from .client import (BackendError, BackendInputError, EngineClient, RequestHandle,
                     TokenizerUnavailable)
from .concurrency import AdmissionController, AdmissionRejected, QueueTimeout, finish_cleanup
from .config import ServiceConfig, load_service_config, validate_service_config
from .intake import RequestContext, RequestIntakeMiddleware
from .request import InferenceRequest, TokenCapacityError
from .recovery import CancellationRecovery
from .streaming import StreamError, StreamEvent, collect_text, encode_event
from .timeout import ExecutionTimeout, check, compute_deadline, queue_budget_s

logger = logging.getLogger(__name__)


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


@dataclass
class RequestSession:
    """Own request resources from arrival through the final record.

    Flow: Request session created from intake context → Store output limit and disconnect watcher → Count and reserve tokens → Store slot and handle → Complete generation or cleanup → Write one final record
    """

    request: InferenceRequest
    service: Any
    disconnect: asyncio.Task
    intake_context: RequestContext | None = None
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
    body_bytes: int | None = None
    upload_ms: float | None = None
    timeout_stage: str | None = None
    admission_prompt_tokens: int | None = None
    admission_count_method: str | None = None
    requested_output_tokens: int | None = None
    token_cost: int | None = None
    reserved_tokens: int | None = None
    tokenization_ms: float | None = None
    max_send_ms: float | None = None
    response_started: bool | None = None
    response_completed: bool | None = None
    delivery_failed: bool = False

    def begin_delivery(self) -> None:
        """Claim response delivery and initialize its completion flags.

        Flow: Response owner starts → Mark delivery ownership → Set response flags to false
        """
        self.response_started = False
        self.response_completed = False
        if self.intake_context is not None:
            self.intake_context.delivery_owned = True

    async def send_response(self, send: Any, message: dict, *,
                            failure_write: bool = False) -> None:
        """Send one response message under the request and send-stall limits.

        Flow: Response message received → Select deadline and stall limit → Send and measure →
        Update response flags or mark delivery failure
        """
        started = time.monotonic()
        deadline = self.request.deadline
        stall_s = self.service.cfg.send_stall_s
        if failure_write:
            stall_s = min(1.0, stall_s)
            if deadline <= started:
                deadline = started + 1.0
        try:
            await send_with_limit(send, message, deadline=deadline,
                                  send_stall_s=stall_s, disconnect=self.disconnect)
        except (ExecutionTimeout, SendStallTimeout):
            self.delivery_failed = True
            self.timeout_stage = "delivery"
            raise
        except OSError as error:
            self.delivery_failed = True
            raise ClientDisconnected from error
        except BaseException:
            self.delivery_failed = True
            raise
        else:
            if message["type"] == "http.response.start":
                self.response_started = True
            if (message["type"] == "http.response.body"
                    and not message.get("more_body", False)):
                self.response_completed = True
        finally:
            duration_ms = (time.monotonic() - started) * 1000.0
            self.max_send_ms = max(self.max_send_ms or 0.0, duration_ms)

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

    async def prepare_tokens(self) -> int:
        """Count the prompt and check its reservation before admission.

        Flow: Request deadline checked → Native count requested → Count duration recorded → Frozen request updated → Capacity checked → Cost returned
        On timeout: Record count duration → Raise tokenization timeout
        """
        started = time.monotonic()
        try:
            remaining = check(self.request.deadline, "tokenization")
            budget = min(self.service.cfg.tokenization_timeout_s, remaining)
            deadline = started + budget
            prompt_tokens = await run_with_deadline(
                self.service.client.count_prompt_tokens(self.request.prompt, budget),
                deadline, self.disconnect)
        except ExecutionTimeout as error:
            raise ExecutionTimeout(str(error), stage="tokenization") from error
        finally:
            self.tokenization_ms = (time.monotonic() - started) * 1000.0
        self.request = replace(self.request, prompt_tokens=prompt_tokens)
        self.admission_prompt_tokens = prompt_tokens
        self.admission_count_method = f"{self.service.cfg.runtime}_native_tokenize"
        self.token_cost = self.request.token_cost
        cfg = self.service.cfg
        return self.request.check_token_capacity(
            cfg.model["max_model_len"], cfg.admission.max_tokens_in_flight,
            cfg.model.get("max_prompt_tokens"))

    async def finish(self, outcome: str) -> None:
        """Complete resource cleanup and record one outcome through repeated task cancellation.

        Flow: Outcome received → Create cleanup task once → Await the same task through cancellation
        → Return after final cleanup and record
        """
        if self.finish_task is None:
            self.finish_task = asyncio.create_task(self._finish(outcome))
        await finish_cleanup(self.finish_task)

    async def _finish(self, outcome: str) -> None:
        """Confirm engine cleanup before release. Register uncertain work for automatic recovery.

        Flow: Outcome received → Confirm incomplete engine work → Release confirmed slot or register ownership → Stop disconnect watcher → Append one record with delivery state
        If confirmation fails: Retain slot and token reservation → Record abort_unconfirmed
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
                if self.reserved_tokens is None:
                    self.service.recovery.registration_failed(None)
                    logger.error("Unconfirmed request cleanup has no token reservation")
                else:
                    try:
                        self.service.recovery.add(
                            self.handle, self.slot, reserved_tokens=self.reserved_tokens,
                            run_id=self.run_id, client_request_id=self.client_request_id,
                            warmup=self.warmup,
                        )
                    except Exception:
                        self.service.recovery.registration_failed(self.reserved_tokens)
                        logger.exception("Unconfirmed request cleanup could not enter recovery")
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
            "body_bytes": self.body_bytes,
            "upload_ms": self.upload_ms,
            "timeout_stage": self.timeout_stage,
            "max_send_ms": self.max_send_ms,
            "response_started": self.response_started,
            "response_completed": self.response_completed,
            "admission_prompt_tokens": self.admission_prompt_tokens,
            "admission_count_method": self.admission_count_method,
            "requested_output_tokens": self.requested_output_tokens,
            "token_cost": self.token_cost,
            "reserved_tokens": self.reserved_tokens,
            "tokenization_ms": self.tokenization_ms,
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
        if self.intake_context is not None:
            self.intake_context.recorded = True


class ServiceState:
    """Store one admission controller, engine client, and recovery manager.

    Flow: Create admission and recovery controls → Start recovery with service lifecycle → Gate new dispatch while ownership is uncertain → Check backend readiness
    """

    def __init__(self, cfg: ServiceConfig, client: Any):
        """Create service state for one backend and one process.

        Flow: Settings and client received → Create admission controller → Create bounded recovery manager → Mark service active
        """
        self.cfg, self.client = cfg, client
        self.controller = AdmissionController(cfg.admission)
        self.recovery = CancellationRecovery(
            cfg.recovery, max_pending=cfg.admission.max_in_flight,
            telemetry_path=str(cfg.telemetry_path),
        )
        self.stopping = False

    async def ready(self) -> bool:
        """Check recovery state and backend readiness without starting cleanup attempts.

        Flow: Check local dispatch gate → Check backend identity and health → Recheck local gate → Return readiness
        If cleanup is pending or the worker is not healthy: Return false
        """
        return self.can_dispatch() and await self.client.ready() and self.can_dispatch()

    def can_dispatch(self) -> bool:
        """Block new work during pending cleanup or service shutdown.

        Flow: Shutdown and worker state read → Require active service, running worker, and no pending abort → Return result
        """
        return not self.stopping and self.recovery.can_dispatch()


def _error(error: BaseException) -> tuple[int, str, dict[str, str]]:
    """Map known request failures to response status, reason, and retry headers.

    Flow: Failure received → Check known failure type → Select status, outcome, and retry header, including slow-consumer timeout
    → Return error mapping
    """
    if isinstance(error, AdmissionRejected):
        return 429, "queue_full", {"Retry-After": str(math.ceil(error.retry_after_s))}
    if isinstance(error, QueueTimeout):
        return 504, "queue_timeout", {}
    if isinstance(error, ExecutionTimeout):
        return 504, "execution_timeout", {}
    if isinstance(error, SendStallTimeout):
        return 504, "slow_consumer", {}
    if isinstance(error, (ClientDisconnected, asyncio.CancelledError)):
        return 499, "cancelled", {}
    if isinstance(error, BackendInputError):
        return 422, "invalid_input", {}
    if isinstance(error, TokenCapacityError):
        return 422, error.reason, {}
    if isinstance(error, TokenizerUnavailable):
        return 503, "tokenizer_unavailable", {}
    return 503, "backend_error", {}


class ControlledStreamResponse(Response):
    """Deliver events with request, disconnect, and send-stall control.

    Flow: Upstream response open → Send guarded headers → Read and send one event at a time →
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
        """Send stream events under request and write limits. Stop writes after a delivery failure.

        Flow: Send headers → Read next event under request control → Send event → End response at
        final marker → Close generator → Finish session
        If generation fails: Send one bounded error event when the transport remains usable →
        Complete session cleanup
        """
        session = self.session
        outcome = "completed"
        events = None
        delivery_error: BaseException | None = None
        session.begin_delivery()
        try:
            await session.send_response(send, {"type": "http.response.start", "status": 200,
                                               "headers": self.raw_headers})
            events = session.events()
            while True:
                try:
                    event = await run_with_deadline(anext(events), session.request.deadline, session.disconnect)
                except StopAsyncIteration:
                    raise StreamError("engine ended without a final event") from None
                await session.send_response(send, {"type": "http.response.body",
                    "body": encode_event(event), "more_body": not event.done})
                if event.done:
                    break
        except (Exception, asyncio.CancelledError) as error:
            _, outcome, _ = _error(error)
            if isinstance(error, ExecutionTimeout):
                session.timeout_stage = "delivery" if session.delivery_failed else error.stage
            if session.delivery_failed:
                delivery_error = error
            if outcome != "cancelled" and not session.delivery_failed:
                try:
                    await session.send_response(send, {"type": "http.response.body",
                        "body": encode_event(StreamEvent({"reason": outcome}, "error")),
                        "more_body": False}, failure_write=True)
                except (Exception, asyncio.CancelledError) as send_error:
                    if session.delivery_failed:
                        delivery_error = send_error
        finally:
            try:
                if events is not None:
                    await finish_cleanup(events.aclose())
            finally:
                await session.finish(outcome)
        if delivery_error is not None:
            raise delivery_error


class ControlledJSONResponse(JSONResponse):
    """Keep a completed request session through collected response delivery.

    Flow: Response built → Session ownership transfers → Guard headers and body → Finish and
    record after delivery or failure
    """

    def __init__(self, content: dict, session: RequestSession):
        """Build the existing JSON response and retain its request session.

        Flow: JSON payload and session received → Build standard JSON response → Store session
        """
        super().__init__(content, status_code=session.status_code or 200)
        self.session = session

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        """Guard collected response writes and finish the request after delivery settles.

        Flow: Response starts → Claim delivery → Guard headers and body → Finish session →
        Propagate any delivery failure
        """
        session = self.session
        outcome = "completed"
        session.begin_delivery()
        try:
            async def guarded_send(message: dict) -> None:
                """Send one response message through the owning request session.

                Flow: Response message received → Apply session send limit → Return or raise failure
                """
                await session.send_response(send, message)

            await super().__call__(scope, receive, guarded_send)
        except (Exception, asyncio.CancelledError) as error:
            _, outcome, _ = _error(error)
            if isinstance(error, ExecutionTimeout):
                session.timeout_stage = "delivery"
            raise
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

    Flow: Settings received → Load or check configuration → Create service state → Register intake middleware, lifecycle, and handlers → Return application
    """
    cfg = load_service_config(cfg) if isinstance(cfg, str) else validate_service_config(cfg)
    state = ServiceState(cfg, client or EngineClient(cfg))

    @asynccontextmanager
    async def lifespan(server: FastAPI):
        """Start recovery after opening the client. Stop recovery before client closure.

        Flow: Application starts → Open shared client → Start recovery worker → Serve requests → Stop worker → Close shared client
        If the worker does not settle: Keep the client open and report shutdown failure
        """
        await state.client.open()
        state.recovery.start()
        try:
            yield
        finally:
            state.stopping = True
            if not await state.recovery.stop(cfg.cleanup_timeout_s):
                raise RuntimeError("cancellation recovery did not stop before client shutdown")
            await finish_cleanup(state.client.close())

    server = FastAPI(title="Single model inference service", lifespan=lifespan)
    server.state.service = state
    server.add_middleware(RequestIntakeMiddleware, cfg=cfg, controller=state.controller)

    @server.exception_handler(RequestValidationError)
    @server.exception_handler(HTTPException)
    async def invalid(request: Request, error: RequestValidationError | HTTPException) -> Response:
        """Record invalid input through cancellation. Preserve framework response errors.

        Flow: Schema or parsing error received → Read intake context → Finish one protected record → Return field or parsing error
        Other framework errors: Use the default handler
        """
        context: RequestContext | None = getattr(request.state, "intake_context", None)
        if isinstance(error, HTTPException) and (context is None or error.status_code != 400):
            return await http_exception_handler(request, error)
        status = error.status_code if isinstance(error, HTTPException) else 422
        request_id = context.request_id if context is not None else uuid.uuid4().hex
        finished = time.monotonic()
        await finish_cleanup(asyncio.to_thread(record_outcome, cfg.telemetry_path, {
            "request_id": request_id, "runtime": cfg.runtime, "model": cfg.model["logical_name"],
            "record_kind": "service", "endpoint": "gateway", "status_code": status,
            "run_id": None if context is None else context.run_id,
            "client_request_id": None if context is None else context.client_request_id,
            "warmup": False if context is None else context.warmup,
            "outcome": "invalid_input",
            "arrival_monotonic_s": context.arrival_time if context is not None else None,
            "finished_monotonic_s": finished,
            "total_ms": None if context is None else (finished - context.arrival_time) * 1000.0,
            "body_bytes": None if context is None else context.body_bytes,
            "upload_ms": None if context is None else context.upload_ms,
        }))
        if context is not None:
            context.recorded = True
        if isinstance(error, HTTPException):
            return await http_exception_handler(request, error)
        fields = [{"loc": list(e["loc"]), "msg": e["msg"], "type": e["type"]} for e in error.errors()]
        return JSONResponse({"detail": fields, "request_id": request_id}, status_code=422)

    @server.get("/health")
    async def health() -> dict:
        """Return process health, admission counts, and bounded recovery state.

        Flow: Health request received → Read process identity and admission counts → Copy recovery snapshot → Return process health
        """
        recovery = state.recovery.snapshot()
        return {"ok": True, "process_id": os.getpid(), "runtime": cfg.runtime, "model": cfg.model["logical_name"],
                "admission": state.controller.snapshot(), "abort_pending": recovery["pending"],
                "recovery": recovery}

    @server.get("/ready")
    async def readiness() -> JSONResponse:
        """Return readiness from model identity, engine health, and recovery state.

        Flow: Readiness request received → Observe local recovery state and backend → Return status 200 or 503
        """
        ready = await state.ready()
        return JSONResponse({"ready": ready, "recovery": state.recovery.snapshot()},
                            status_code=200 if ready else 503)

    @server.post("/generate")
    async def generate(req: GenRequest, request: Request) -> Response:
        """Check input, acquire admission, and execute within one deadline. Preserve ownership through cleanup.

        Flow: Intake context received → Reuse identity and arrival time → Check input and dispatch gate → Prepare token cost → Acquire capacity → Run request → Transfer successful response ownership
        At completion or failure: Finish the session unless a controlled response owns delivery
        If request fails: Map error → Return field, retry, or timeout response
        If caller disconnects: Return without transport writes
        """
        context: RequestContext | None = getattr(request.state, "intake_context", None)
        started = context.arrival_time if context is not None else time.monotonic()
        envelope = InferenceRequest(prompt=req.prompt, max_tokens=req.max_tokens,
            priority=req.priority, arrival_time=started,
            deadline=compute_deadline(cfg.timeouts, req.priority, req.timeout_s, now=started),
            request_id=context.request_id if context is not None else uuid.uuid4().hex)
        session = RequestSession(envelope, state, asyncio.create_task(watch_disconnect(request)),
            intake_context=context,
            run_id=None if context is None else context.run_id,
            client_request_id=None if context is None else context.client_request_id,
            warmup=False if context is None else context.warmup,
            requested_output_tokens=req.max_tokens,
            body_bytes=None if context is None else context.body_bytes,
            upload_ms=None if context is None else context.upload_ms)
        outcome = "completed"
        delivery_transferred = False
        try:
            check(envelope.deadline, "intake")
            if req.max_tokens > cfg.max_output_tokens:
                outcome = "invalid_input"
                session.status_code = 422
                return JSONResponse({"detail": [{"loc": ["body", "max_tokens"],
                    "msg": f"max_tokens must be <= {cfg.max_output_tokens}"}]}, status_code=422)
            if not state.can_dispatch():
                raise BackendError("engine cleanup is pending")

            token_cost = await session.prepare_tokens()
            envelope = session.request
            slot = state.controller.slot(req.priority,
                queue_budget_s(envelope.deadline, cfg.admission.max_queue_wait_s),
                token_cost=token_cost)

            async def acquire() -> None:
                """Acquire admission and store ownership before another task can cancel this operation.

                Flow: Slot context received → Await admission → Store slot ownership immediately → Record
                admission time
                """
                await slot.__aenter__()
                session.slot, session.admitted_at = slot, time.monotonic()
                session.reserved_tokens = session.token_cost

            try:
                await run_with_deadline(acquire(), envelope.deadline, session.disconnect)
            except ExecutionTimeout as error:
                raise QueueTimeout("total budget expired during admission") from error
            if not await run_with_deadline(state.ready(), envelope.deadline, session.disconnect):
                raise BackendError("backend is not ready")
            budget = check(envelope.deadline, "dispatch")
            session.handle = RequestHandle(envelope, state.client)
            session.dispatched_at = time.monotonic()
            async def dispatch() -> None:
                """Recheck recovery immediately before opening engine work.

                Flow: Dispatch task starts → Check local recovery gate → Open engine request → Return handle
                If cleanup becomes pending: Raise backend error before sending
                """
                if not state.can_dispatch():
                    raise BackendError("engine cleanup is pending")
                await state.client.open_request(envelope, budget, session.handle)

            await run_with_deadline(dispatch(),
                                    envelope.deadline, session.disconnect)
            session.status_code = 200
            if req.stream:
                response = ControlledStreamResponse(session)
                delivery_transferred = True
                return response
            result = await run_with_deadline(collect_text(session.events()),
                                            envelope.deadline, session.disconnect)
            response = ControlledJSONResponse({**result, "request_id": envelope.request_id,
                "prompt": req.prompt, "model": cfg.model["logical_name"], "runtime": cfg.runtime,
                "served_model_name": cfg.model["served_model_name"]}, session)
            delivery_transferred = True
            return response
        except (Exception, asyncio.CancelledError) as error:
            status, outcome, headers = _error(error)
            session.status_code = status
            if isinstance(error, ExecutionTimeout):
                session.timeout_stage = error.stage
            if outcome == "cancelled":
                return DisconnectedResponse(status_code=499)
            body = {"reason": outcome, "request_id": envelope.request_id}
            if isinstance(error, BackendInputError):
                body["detail"] = [{"loc": ["body"], "msg": str(error)}]
            elif isinstance(error, TokenCapacityError):
                body["detail"] = [{"loc": ["body", "prompt"], "msg": str(error)}]
            return JSONResponse(body,
                                status_code=status, headers=headers)
        finally:
            if not delivery_transferred:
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
