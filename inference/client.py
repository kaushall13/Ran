"""Own asynchronous engine requests and their transport cleanup.

HTTP means Hypertext Transfer Protocol.
Use one HTTP client for the selected backend. Always request an upstream stream.
Keep request handles until completion or confirmed engine cancellation.
Use an explicit transport capacity for benchmark calls.

Flow: Service opens shared client → Checked request dispatched → Engine events converted →
Completion recorded → Transport closed
If work stops early: Abort requested → Adapter confirmation checked → Cleanup result
returned
"""
from __future__ import annotations

from dataclasses import dataclass
from collections.abc import AsyncIterator
from typing import Any
import time

import httpx

from .config import ServiceConfig
from .request import InferenceRequest
from .streaming import StreamEvent, StreamError, collect_text, decode_events


class BackendError(Exception):
    """Report an unavailable backend or a rejected engine request.

    Flow: Backend operation fails → Error created → Caller handles backend failure
    """


class BackendInputError(BackendError):
    """Report input that the engine rejects before generation.

    Flow: Engine rejects input → Error created → Caller handles input failure
    """


@dataclass
class RequestHandle:
    """Store transport ownership and the completion state for one request.

    Flow: Request and owner supplied → Transport state stored → Dispatch and completion update
    state → Cleanup checks state
    """

    request: InferenceRequest
    owner: Any
    response: httpx.Response | None = None
    sent: bool = False
    completed: bool = False


class EngineClient:
    """Use one selected engine and retain ownership of each active request.

    Flow: Settings supplied → Shared client opened → Backend readiness checked → Requests
    dispatched and read → Abort confirmation checked → Client closed
    """

    def __init__(self, cfg: ServiceConfig, *, transport: httpx.AsyncBaseTransport | None = None):
        """Store backend settings and an optional test transport.

        Flow: Settings and optional transport supplied → Root address built → Settings stored →
        Client starts closed
        """
        self.cfg = cfg
        self.root_url = cfg.base_url.rstrip("/").removesuffix("/v1")
        self._transport = transport
        self.http: httpx.AsyncClient | None = None

    async def open(self, *, max_connections: int | None = None) -> None:
        """Create the shared client with a checked connection limit and connection time.

        Flow: Stored settings read → Select and check connection limit → Shared asynchronous client created
        """
        limit = self.cfg.admission.max_in_flight + 4 if max_connections is None else max_connections
        if type(limit) is not int or limit < 1:
            raise ValueError("max_connections must be a positive integer")
        self.http = httpx.AsyncClient(
            transport=self._transport, timeout=httpx.Timeout(None, connect=5.0, pool=5.0),
            limits=httpx.Limits(max_connections=limit),
            trust_env=False,
        )

    async def ready(self) -> bool:
        """Check backend health, served model identity, and the control adapter version.

        Flow: Open client checked → Health requested → Model identity checked → Control protocol and
        runtime checked → Return readiness
        If client is closed or response checks fail: Return false
        """
        if self.http is None:
            return False
        try:
            health = await self.http.get(f"{self.root_url}/health", timeout=2.0)
            models = await self.http.get(f"{self.root_url}/v1/models", timeout=2.0)
            control = await self.http.get(f"{self.root_url}/_control/info", timeout=2.0)
            if not (health.is_success and models.is_success and control.is_success):
                return False
            model_data, control_data = models.json(), control.json()
            if not isinstance(model_data, dict) or not isinstance(control_data, dict):
                return False
            identities = model_data.get("data")
            if not isinstance(identities, list) or any(
                not isinstance(model, dict) or not isinstance(model.get("id"), str)
                for model in identities
            ):
                return False
            return (any(model["id"] == self.cfg.model["served_model_name"] for model in identities)
                    and control_data.get("protocol") == 1
                    and control_data.get("runtime") == self.cfg.runtime)
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False

    async def open_request(self, req: InferenceRequest, budget_s: float,
                           handle: RequestHandle | None = None) -> RequestHandle:
        """Send checked input to the engine. Open its response before the service sends stream headers.

        Flow: Client and input checked → Budget checked → Engine payload built → Handle marked sent
        → Stream response opened → Handle returned
        If engine rejects input: Response read and closed → Raise BackendInputError
        If other dispatch errors occur: Raise BackendError
        """
        if self.http is None:
            raise BackendError("backend client is closed")
        req.validate()
        if budget_s <= 0:
            raise BackendError("request budget expired before dispatch")
        handle = handle or RequestHandle(req, self)
        if self.cfg.runtime == "vllm":
            endpoint = "/v1/completions"
            payload = {"model": self.cfg.model["served_model_name"], "prompt": req.prompt,
                       "max_tokens": req.max_tokens, "temperature": 0.0,
                       "stream": True, "stream_options": {"include_usage": True}}
        else:
            endpoint = "/generate"
            payload = {"text": req.prompt, "rid": req.request_id, "stream": True,
                       "sampling_params": {"max_new_tokens": req.max_tokens, "temperature": 0.0}}
        request = self.http.build_request(
            "POST", f"{self.root_url}{endpoint}", json=payload,
            headers={"X-Request-Id": req.request_id}, timeout=budget_s,
        )
        handle.sent = True
        try:
            handle.response = await self.http.send(request, stream=True)
            if not handle.response.is_success:
                await handle.response.aread()
                await handle.response.aclose()
                if handle.response.status_code in (400, 413, 422):
                    raise BackendInputError(handle.response.text[:1000])
                raise BackendError(f"engine returned status {handle.response.status_code}")
            return handle
        except httpx.HTTPError as error:
            raise BackendError("engine transport failed") from error

    async def stream(self, handle: RequestHandle) -> AsyncIterator[StreamEvent]:
        """Convert engine events to text deltas and usage. Mark completion only after the end marker.

        Flow: Response checked → Events decoded → Engine output converted to text deltas and usage →
        Events yielded → End marker sets completion
        If engine reports failure or invalid output: Raise input, stream, or backend error
        On exit: Close response
        """
        if handle.response is None:
            raise BackendError("engine response is missing")
        previous = ""
        try:
            async for event in decode_events(handle.response.aiter_lines()):
                if event.done:
                    handle.completed = True
                    yield event
                    return
                data = event.data or {}
                if event.event == "error" or "error" in data:
                    error = data.get("error", {})
                    if isinstance(error, dict) and error.get("code") in (400, 413, 422):
                        raise BackendInputError(str(error.get("message", "engine rejected input")))
                    raise StreamError("engine reported a stream error")
                if self.cfg.runtime == "vllm":
                    choices = data.get("choices", [])
                    text = choices[0].get("text", "") if choices else ""
                    normalized = {"text": text}
                    if data.get("usage") is not None:
                        normalized["usage"] = data["usage"]
                else:
                    cumulative = data.get("text", "")
                    if not isinstance(cumulative, str) or not cumulative.startswith(previous):
                        raise StreamError("engine text prefix changed")
                    normalized = {"text": cumulative[len(previous):]}
                    previous = cumulative
                    meta = data.get("meta_info", {})
                    if meta.get("finish_reason") is not None:
                        normalized["usage"] = {k: meta.get(k) for k in ("prompt_tokens", "completion_tokens")}
                if not isinstance(normalized["text"], str):
                    raise StreamError("engine text must contain a string")
                yield StreamEvent(normalized)
        except (httpx.HTTPError, KeyError, TypeError, IndexError, AttributeError) as error:
            raise BackendError("engine stream failed") from error
        finally:
            await handle.response.aclose()

    async def generate(self, req: InferenceRequest, budget_s: float) -> dict[str, Any]:
        """Collect engine output for an offline asynchronous caller. Confirm cleanup after failure.

        Flow: Request handle created → Absolute deadline set → Response opened within deadline →
        Text collected within deadline → Output returned
        If completion is absent: Protected cancellation runs → Confirmation checked → Unconfirmed
        abort raises BackendError
        """
        handle = RequestHandle(req, self)
        from .cancellation import run_with_deadline
        from .concurrency import finish_cleanup
        deadline = time.monotonic() + budget_s
        try:
            await run_with_deadline(self.open_request(req, budget_s, handle), deadline)
            return await run_with_deadline(collect_text(self.stream(handle)), deadline)
        finally:
            if not handle.completed:
                if not await finish_cleanup(self.cancel(handle)):
                    raise BackendError("engine abort was not confirmed")

    async def cancel(self, handle: RequestHandle) -> bool:
        """Close the transport and request an engine abort. Return true only for adapter confirmation.

        Flow: Response closed → Completion and dispatch state checked → Abort requested for sent
        work → Adapter confirmation returned
        If request completed or was not sent: Return true
        If transport closure fails: Continue with the engine abort check
        If client is closed or abort response checks fail: Return false
        """
        if handle.response is not None:
            try:
                await handle.response.aclose()
            except Exception:
                # Engine cleanup must continue after a transport closure failure.
                pass
        if handle.completed or not handle.sent:
            return True
        if self.http is None:
            return False
        try:
            response = await self.http.post(
                f"{self.root_url}/_control/abort", json={"request_id": handle.request.request_id},
                timeout=self.cfg.cleanup_timeout_s,
            )
            if not response.is_success:
                return False
            confirmation = response.json()
            return isinstance(confirmation, dict) and confirmation.get("confirmed") is True
        except (httpx.HTTPError, ValueError):
            return False

    async def close(self) -> None:
        """Close all pooled connections when the service stops.

        Flow: Shared client checked → Open connections closed → Client reference cleared
        """
        if self.http is not None:
            await self.http.aclose()
            self.http = None
