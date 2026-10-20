"""Confirm request cancellation inside the engine server.

HTTP means Hypertext Transfer Protocol. The adapter tracks complete HTTP request lifetimes.
Protocol 2 binds managed generation and abort requests to one adapter instance.
Cancellation blocks late arrivals before it checks engine state.
Bind these control endpoints to the local host. Use the pinned engine versions and one server process.

Flow: Attach local control → Assign adapter identity → Track managed generation → Receive matching abort →
Block late arrival → Confirm engine cleanup → Return structured confirmation
"""
from __future__ import annotations

import asyncio
import re
import time
import os
import uuid
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from inference.concurrency import finish_cleanup


class TrackedRequests:
    """Track complete generation calls and reject requests with cancelled identities.

    Flow: Attach request tracker → Track selected generation calls → Reject cancelled identities
    → Remove active count when route finishes
    """

    def __init__(self, app: Any, *, active: dict, cancelled: dict, endpoint: str,
                 instance_id: str):
        """Store shared request state and the engine generation endpoint.

        Flow: Application, shared state, and endpoint received → Store application and tracking
        references
        """
        self.app, self.active, self.cancelled, self.endpoint = app, active, cancelled, endpoint
        self.instance_id = instance_id

    async def __call__(self, scope: dict, receive: Any, send: Any) -> None:
        """Track a generation call through its final body. Reject late arrivals after cancellation.

        Flow: Check endpoint → Check adapter identity → Read request identity → Remove expired cancellation entries →
        Reject blocked identity or track active call → Await application → Remove active count
        If request is unrelated or has no identity: Forward request without tracking
        """
        if scope["type"] != "http" or scope["path"] != self.endpoint:
            await self.app(scope, receive, send)
            return
        headers = dict(scope["headers"])
        expected_instance = headers.get(b"x-control-instance-id")
        if expected_instance is not None and expected_instance.decode(errors="replace") != self.instance_id:
            await JSONResponse({"error": "control adapter instance changed"}, status_code=409)(scope, receive, send)
            return
        request_id = headers.get(b"x-request-id", b"").decode()
        now = time.monotonic()
        for key in list(self.cancelled):
            if self.cancelled[key] <= now:
                del self.cancelled[key]
        if request_id in self.cancelled:
            await JSONResponse({"error": "request cancelled"}, status_code=409)(scope, receive, send)
            return
        if not request_id:
            await self.app(scope, receive, send)
            return
        self.active[request_id] = self.active.get(request_id, 0) + 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.active[request_id] -= 1
            if not self.active[request_id]:
                del self.active[request_id]


def attach_control(app: Any, runtime: str) -> Any:
    """Attach local cancellation endpoints to the selected engine application.

    Flow: Application and runtime received → Create one adapter identity and tracking state → Attach middleware → Register control handlers → Return application
    """
    active: dict[str, int] = {}
    cancelled: dict[str, float] = {}
    guard = asyncio.Lock()
    instance_id = uuid.uuid4().hex
    endpoint = "/v1/completions" if runtime == "vllm" else "/generate"
    if app.middleware_stack is None:
        app.add_middleware(TrackedRequests, active=active, cancelled=cancelled,
                           endpoint=endpoint, instance_id=instance_id)
    else:
        app.middleware_stack = TrackedRequests(app.middleware_stack, active=active,
                                              cancelled=cancelled, endpoint=endpoint,
                                              instance_id=instance_id)

    @app.get("/_control/info")
    async def info() -> dict:
        """Return adapter identity and current tracked request counts.

        Flow: Information request received → Read runtime and adapter version → Copy active counts →
        Read process and engine version → Return control identity
        """
        try:
            engine_version = version(runtime)
        except PackageNotFoundError:
            engine_version = None
        return {"protocol": 2, "runtime": runtime, "instance_id": instance_id,
                "active": dict(active),
                "process_id": os.getpid(), "engine_version": engine_version}

    async def engine_abort(request_id: str) -> None:
        """Send a request-specific abort to the selected engine.

        Flow: Request identity received → Select engine → Send mapped completion identity or native
        identity → Return after abort submission
        """
        if runtime == "vllm":
            await app.state.engine_client.abort(f"cmpl-{request_id}-0")
        else:
            from sglang.srt.entrypoints.http_server import _global_state
            _global_state.tokenizer_manager.abort_request(rid=request_id)

    async def confirm(request_id: str) -> None:
        """Wait for the route to stop. Confirm scheduler cleanup before capacity returns to the service.

        Flow: Request identity received → Repeat abort while route remains active → Submit final
        abort → Select engine confirmation
        For vLLM: Await scheduler pause barrier → Resume scheduler
        For SGLang: Repeat abort until tokenizer request state disappears
        """
        while active.get(request_id, 0):
            await engine_abort(request_id)
            await asyncio.sleep(0.01)
        await engine_abort(request_id)
        if runtime == "vllm":
            core = app.state.engine_client.engine_core
            try:
                await core.pause_scheduler_async(mode="keep", clear_cache=False)
            finally:
                await finish_cleanup(core.resume_scheduler_async())
        else:
            from sglang.srt.entrypoints.http_server import _global_state
            manager = _global_state.tokenizer_manager
            while request_id in manager.rid_to_state:
                manager.abort_request(rid=request_id)
                await asyncio.sleep(0.01)

    @app.post("/_control/abort")
    async def abort(request: Request) -> JSONResponse:
        """Block late dispatch for one identity. Return confirmation after engine and route cleanup.

        Flow: Read body → Check both identity formats → Reject another adapter → Block late arrivals → Await bounded confirmation → Return result
        If identity is malformed: Return status 422
        If adapter identity differs: Return status 409
        If confirmation fails: Return status 503 with confirmed=False
        """
        try:
            data = await request.json()
        except ValueError:
            return JSONResponse({"error": "invalid abort body"}, status_code=422)
        if not isinstance(data, dict):
            return JSONResponse({"error": "abort body must contain an object"}, status_code=422)
        request_id = data.get("request_id", "")
        if not isinstance(request_id, str) or not re.fullmatch(r"[a-f0-9]{32}", request_id):
            return JSONResponse({"error": "invalid request_id"}, status_code=422)
        expected_instance = data.get("instance_id", "")
        if not isinstance(expected_instance, str) or not re.fullmatch(r"[a-f0-9]{32}", expected_instance):
            return JSONResponse({"error": "invalid instance_id"}, status_code=422)
        if expected_instance != instance_id:
            return JSONResponse({"error": "control adapter instance changed"}, status_code=409)
        cancelled[request_id] = time.monotonic() + 120.0
        try:
            async with asyncio.timeout(4.0):
                async with guard:
                    await confirm(request_id)
            return JSONResponse({"protocol": 2, "runtime": runtime,
                                 "instance_id": instance_id,
                                 "request_id": request_id, "confirmed": True})
        except Exception:
            return JSONResponse({"protocol": 2, "runtime": runtime,
                                 "instance_id": instance_id,
                                 "request_id": request_id, "confirmed": False}, status_code=503)

    return app
