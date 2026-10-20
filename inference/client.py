"""Own asynchronous engine requests and their transport cleanup.

HTTP means Hypertext Transfer Protocol.
Use one HTTP client for the selected backend. Always request an upstream stream.
Keep request handles until completion or confirmed engine cancellation.
Use an explicit transport capacity for benchmark calls.
Use a separate token connection pool for native prompt counts.

Flow: Service opens both clients → Backend identity is checked → Native count runs before admission →
Generation request carries adapter identity → Events converted → Completion recorded → Clients closed
If work stops early: Matching abort requested → Adapter confirmation checked → Cleanup result returned
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from collections.abc import AsyncIterator
from typing import Any
import json
import math
import re
import time

import httpx

from .config import ServiceConfig
from .request import InferenceRequest
from .streaming import StreamEvent, StreamError, collect_text, decode_events
from .timeout import ExecutionTimeout

_MAX_TOKEN_RESPONSE_BYTES = 2 * 1024 * 1024
_TOKEN_CONNECTIONS = 2


class BackendError(Exception):
    """Report an unavailable backend or a rejected engine request.

    Flow: Backend operation fails → Error created → Caller handles backend failure
    """


class BackendInputError(BackendError):
    """Report input that the engine rejects before generation.

    Flow: Engine rejects input → Error created → Caller handles input failure
    """


class TokenizerUnavailable(BackendError):
    """Report a failed or invalid native tokenizer response.

    Flow: Tokenizer request sent → Endpoint or response check fails → Raise tokenizer error →
    Service returns tokenizer_unavailable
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
    control_instance_id: str | None = None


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
        self.token_http: httpx.AsyncClient | None = None
        self._control_instance_id: str | None = None

    async def open(self, *, max_connections: int | None = None) -> None:
        """Create the shared client with a checked connection limit and connection time.

        Flow: Stored settings read → Select and check connection limits → Generation and token clients created
        """
        limit = self.cfg.admission.max_in_flight + 4 if max_connections is None else max_connections
        if type(limit) is not int or limit < 1:
            raise ValueError("max_connections must be a positive integer")
        try:
            self._control_instance_id = None
            self.http = httpx.AsyncClient(
                transport=self._transport, timeout=httpx.Timeout(None, connect=5.0, pool=5.0),
                limits=httpx.Limits(max_connections=limit),
                trust_env=False,
            )
            self.token_http = httpx.AsyncClient(
                transport=self._transport,
                timeout=httpx.Timeout(None, connect=5.0, pool=5.0),
                limits=httpx.Limits(max_connections=_TOKEN_CONNECTIONS,
                                    max_keepalive_connections=_TOKEN_CONNECTIONS),
                trust_env=False,
            )
        except BaseException:
            for client in (self.token_http, self.http):
                if client is not None:
                    try:
                        await client.aclose()
                    except BaseException:
                        pass
            self.token_http = self.http = None
            raise

    async def count_prompt_tokens(self, prompt: str, timeout_s: float) -> int:
        """Count prompt tokens through the selected engine's native endpoint.

        Flow: Prompt and timeout received → Select runtime endpoint and payload → Send with a
        separate bounded client → Read at most two mebibytes → Check count fields → Return count
        If the request times out: Raise ExecutionTimeout at tokenization
        If the endpoint or response is invalid: Raise TokenizerUnavailable
        """
        if self.token_http is None:
            raise TokenizerUnavailable("tokenizer client is closed")
        if not isinstance(prompt, str) or not prompt:
            raise ValueError("prompt must contain text")
        if (type(timeout_s) not in (int, float)
                or not math.isfinite(timeout_s) or timeout_s <= 0):
            raise ValueError("timeout_s must be positive")
        path = "/tokenize" if self.cfg.runtime == "vllm" else "/v1/tokenize"
        payload = {"model": self.cfg.model["served_model_name"], "prompt": prompt,
                   "add_special_tokens": True}
        request = self.token_http.build_request(
            "POST", f"{self.root_url}{path}", json=payload,
            headers={"Accept-Encoding": "identity"}, timeout=timeout_s,
        )
        response = None
        primary_error: BaseException | None = None
        try:
            response = await self.token_http.send(request, stream=True)
            if not response.is_success:
                raise TokenizerUnavailable(f"tokenizer endpoint returned {response.status_code}")
            encoding = response.headers.get("content-encoding", "identity").strip().lower()
            if encoding not in ("", "identity"):
                raise TokenizerUnavailable("tokenizer response must use identity encoding")
            body = bytearray()
            async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                if len(body) + len(chunk) > _MAX_TOKEN_RESPONSE_BYTES:
                    raise TokenizerUnavailable("tokenizer response exceeds two mebibytes")
                body.extend(chunk)
            try:
                data = json.loads(body)
            except (json.JSONDecodeError, UnicodeDecodeError) as error:
                raise TokenizerUnavailable("tokenizer response is not valid JSON") from error
            if not isinstance(data, dict):
                raise TokenizerUnavailable("tokenizer response must be an object")
            count, tokens = data.get("count"), data.get("tokens")
            if type(count) is not int or count < 0:
                raise TokenizerUnavailable("tokenizer count must be a nonnegative integer")
            if (not isinstance(tokens, list)
                    or any(type(token) is not int or token < 0 for token in tokens)
                    or len(tokens) != count):
                raise TokenizerUnavailable("tokenizer token list does not match its count")
            return count
        except httpx.TimeoutException as error:
            primary_error = ExecutionTimeout("tokenization exceeded its time limit", stage="tokenization")
            raise primary_error from error
        except httpx.HTTPError as error:
            primary_error = TokenizerUnavailable("tokenizer transport failed")
            raise primary_error from error
        except BaseException as error:
            primary_error = error
            raise
        finally:
            if response is not None:
                try:
                    await response.aclose()
                except Exception as error:
                    if primary_error is None:
                        raise TokenizerUnavailable("tokenizer response could not close") from error

    async def ready(self) -> bool:
        """Check backend identity and bind the current control adapter instance.

        Flow: Open client checked → Health and model requested → Protocol and instance checked → Bind or compare identity → Return readiness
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
            instance_id = control_data.get("instance_id")
            if (control_data.get("protocol") != 2 or control_data.get("runtime") != self.cfg.runtime
                    or not isinstance(instance_id, str) or re.fullmatch(r"[a-f0-9]{32}", instance_id) is None):
                return False
            identities = model_data.get("data")
            if not isinstance(identities, list) or any(
                not isinstance(model, dict) or not isinstance(model.get("id"), str)
                for model in identities
            ):
                return False
            if not any(model["id"] == self.cfg.model["served_model_name"] for model in identities):
                return False
            if self._control_instance_id is not None and self._control_instance_id != instance_id:
                return False
            self._control_instance_id = instance_id
            return True
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            return False

    async def open_request(self, req: InferenceRequest, budget_s: float,
                           handle: RequestHandle | None = None) -> RequestHandle:
        """Send checked input to the engine. Open its response before the service sends stream headers.

        Flow: Client and input checked → Budget starts → Optional readiness binds adapter identity → Engine payload built → Handle marked sent → Stream response opened → Handle returned
        If engine rejects input: Response read and closed → Raise BackendInputError
        If other dispatch errors occur: Raise BackendError
        """
        if self.http is None:
            raise BackendError("backend client is closed")
        req.validate()
        if budget_s <= 0:
            raise BackendError("request budget expired before dispatch")
        deadline = time.monotonic() + budget_s
        remaining = deadline - time.monotonic()
        if self._control_instance_id is None:
            try:
                async with asyncio.timeout(remaining):
                    ready = await self.ready()
            except TimeoutError as error:
                raise BackendError("request budget expired before dispatch") from error
            if not ready:
                raise BackendError("backend is not ready")
        remaining = deadline - time.monotonic()
        if remaining <= 0 or self._control_instance_id is None:
            raise BackendError("request budget expired before dispatch")
        handle = handle or RequestHandle(req, self)
        handle.control_instance_id = self._control_instance_id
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
            headers={"X-Request-Id": req.request_id,
                     "X-Control-Instance-Id": self._control_instance_id}, timeout=remaining,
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
        If the engine reports an abort or invalid output: Raise input, stream, or backend error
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
                    finish_reason = meta.get("finish_reason")
                    if (isinstance(finish_reason, dict)
                            and finish_reason.get("type") == "abort"):
                        status = finish_reason.get("status_code")
                        message = finish_reason.get("message")
                        if status in (400, 413, 422):
                            raise BackendInputError(str(message or "engine rejected input"))
                        raise StreamError(str(message or "engine aborted request"))
                    if finish_reason is not None:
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
        """Request abort and accept confirmation only for the same engine instance and request.

        Flow: Handle state checked → Set one cleanup deadline → Bound response closure → Request matching abort → Check structured confirmation → Return result
        If response closure fails: Continue within the remaining budget
        If identity, timing, transport, or response checks fail: Return false
        """
        if handle.completed or not handle.sent:
            return True
        if self.http is None or handle.control_instance_id is None:
            return False
        deadline = time.monotonic() + self.cfg.cleanup_timeout_s
        if handle.response is not None:
            try:
                remaining = deadline - time.monotonic()
                if remaining > 0:
                    async with asyncio.timeout(min(0.5, remaining / 2)):
                        await handle.response.aclose()
            except Exception:
                pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return False
        try:
            response = await self.http.post(
                f"{self.root_url}/_control/abort",
                json={"request_id": handle.request.request_id,
                      "instance_id": handle.control_instance_id},
                timeout=remaining,
            )
            if not response.is_success:
                return False
            confirmation = response.json()
            return (isinstance(confirmation, dict)
                    and confirmation.get("protocol") == 2
                    and confirmation.get("runtime") == self.cfg.runtime
                    and confirmation.get("request_id") == handle.request.request_id
                    and confirmation.get("instance_id") == handle.control_instance_id
                    and confirmation.get("confirmed") is True)
        except (httpx.HTTPError, ValueError, TimeoutError):
            return False

    async def close(self) -> None:
        """Close all pooled connections when the service stops.

        Flow: Both clients checked → Attempt token and generation closure → Clear both references → Raise first closure failure
        """
        failure = None
        for client_name in ("token_http", "http"):
            client = getattr(self, client_name)
            if client is not None:
                try:
                    await client.aclose()
                except BaseException as error:
                    if failure is None:
                        failure = error
                finally:
                    setattr(self, client_name, None)
        self._control_instance_id = None
        if failure is not None:
            raise failure
