"""Check backend readiness, input errors, and abort confirmation with a controlled transport.

HTTP means Hypertext Transfer Protocol. JSON means JavaScript Object Notation.
Keep transport closure separate from the engine confirmation response.

Flow: Controlled backend responses supplied → Readiness, input errors, and abort
confirmation checked → Common runtime applications checked
"""
import asyncio
import json

import httpx
import pytest

from inference.client import BackendError, BackendInputError, EngineClient, RequestHandle
from inference.request import InferenceRequest
from tests.test_api import settings


def test_ready_requires_model_and_control_identity(tmp_path):
    """Reject a wrong model or missing cancellation adapter even when backend health succeeds.

    Flow: Asynchronous client test runs → Wrong model and missing adapter rejected → Matching
    model and adapter accepted
    """
    async def run():
        """Change controlled model and adapter responses and inspect readiness.

        Flow: Controlled client opened → Wrong model checked → Matching model with missing adapter
        checked → Adapter enabled → Readiness checked → Client closed
        """
        cfg = settings(tmp_path)
        model, adapter = "wrong", False

        async def respond(request):
            """Return controlled health, model identity, and adapter availability.

            Flow: Request path checked → Health, model list, or control response selected → Controlled
            response returned
            """
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": model}]})
            return httpx.Response(200 if adapter else 404,
                                  json={"protocol": 2, "runtime": cfg.runtime,
                                        "instance_id": "a" * 32})

        client = EngineClient(cfg, transport=httpx.MockTransport(respond))
        await client.open()
        assert not await client.ready()
        model = cfg.model["served_model_name"]
        assert not await client.ready()
        adapter = True
        assert await client.ready()
        await client.close()
    asyncio.run(run())


def test_engine_input_error_and_unconfirmed_abort(tmp_path):
    """Expose engine input rejection and require an explicit abort confirmation.

    Flow: Asynchronous client test runs → Engine input rejection checked → Closed response
    checked → Unconfirmed abort checked
    """
    async def run():
        """Send invalid controlled input and check transport closure without abort confirmation.

        Flow: Controlled client opened → Generation requested → BackendInputError checked → Response
        closure checked → Abort confirmation checked → Client closed
        """
        cfg = settings(tmp_path)
        async def respond(request):
            """Reject generation input and decline abort confirmation.

            Flow: Request path checked → Input rejection or unconfirmed abort response returned
            """
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": cfg.model["served_model_name"]}]})
            if request.url.path == "/_control/info":
                return httpx.Response(200, json={"protocol": 2, "runtime": cfg.runtime,
                                                  "instance_id": "a" * 32})
            if request.url.path == "/v1/completions":
                return httpx.Response(400, json={"error": "prompt exceeds context"})
            return httpx.Response(200, json={"protocol": 2, "runtime": "vllm",
                                              "instance_id": "a" * 32,
                                              "request_id": "0" * 32, "confirmed": False})

        client = EngineClient(cfg, transport=httpx.MockTransport(respond))
        await client.open()
        handle = RequestHandle(InferenceRequest(prompt="x"), client)
        with pytest.raises(BackendInputError):
            await client.open_request(handle.request, 1, handle)
        assert handle.response.is_closed
        assert not await client.cancel(handle)
        await client.close()
    asyncio.run(run())


def test_runtime_wrappers_create_common_service():
    """Create both compatibility applications with engine capacity that matches their runtime settings.

    Flow: Runtime helpers imported → Each runtime configuration read → Common application
    created → Selected runtime and capacity checked
    """
    from runtimes.vllm.api import app as primary_app
    from runtimes.vllm.serve import load_config as primary_config
    from runtimes.sglang.api import app as compatibility_app
    from runtimes.sglang.serve import load_config as compatibility_config
    for make_app, read_config, runtime in ((primary_app, primary_config, "vllm"),
                                          (compatibility_app, compatibility_config, "sglang")):
        cfg = read_config(f"runtimes/{runtime}/configs/qwen3.5-0.8b.yaml")
        app = make_app(cfg)
        assert app.state.service.cfg.runtime == runtime
        assert app.state.service.controller.config.max_in_flight == 2


@pytest.mark.parametrize("endpoint,payload", [
    ("/v1/models", None),
    ("/v1/models", []),
    ("/v1/models", {"data": None}),
    ("/v1/models", {"data": [None]}),
    ("/v1/models", {"data": [{"id": 1}]}),
    ("/_control/info", None),
    ("/_control/info", []),
])
def test_ready_rejects_malformed_identity(tmp_path, endpoint, payload):
    """Return false when backend identity responses have an invalid data structure.

    Flow: Malformed response selected → Controlled readiness check runs → False result checked
    """
    async def run():
        """Check readiness with one malformed backend response.

        Flow: Client opened → Identity responses requested → Malformed identity rejected →
        Client closed
        """
        cfg = settings(tmp_path)

        async def respond(request):
            """Return valid control responses except at the selected malformed endpoint.

            Flow: Request path read → Malformed or valid response selected → Response returned
            """
            if request.url.path == endpoint:
                return httpx.Response(200, content=json.dumps(payload).encode(),
                                      headers={"Content-Type": "application/json"})
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": cfg.model["served_model_name"]}]})
            return httpx.Response(200, json={"protocol": 2, "runtime": cfg.runtime,
                                              "instance_id": "a" * 32})

        client = EngineClient(cfg, transport=httpx.MockTransport(respond))
        await client.open()
        try:
            assert await client.ready() is False
        finally:
            await client.close()
    asyncio.run(run())


def test_ready_rejects_control_adapter_replacement(tmp_path):
    """Keep the first adapter identity bound for the open client lifecycle.

    Flow: Client binds adapter A → Adapter B replaces it → Readiness rejects replacement → Old identity remains bound
    """
    async def run():
        """Change the controlled adapter identity after the first successful check.

        Flow: Client opens → Adapter A accepted → Adapter B returned → Readiness fails → Client closes
        """
        cfg = settings(tmp_path)
        instance = "a" * 32

        async def respond(request):
            """Return the selected adapter identity and valid model responses.

            Flow: Request path read → Health, model, or control data selected → Response returned
            """
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": cfg.model["served_model_name"]}]})
            return httpx.Response(200, json={"protocol": 2, "runtime": "vllm",
                                              "instance_id": instance})

        client = EngineClient(cfg, transport=httpx.MockTransport(respond))
        await client.open()
        try:
            assert await client.ready()
            instance = "b" * 32
            assert not await client.ready()
            assert client._control_instance_id == "a" * 32
        finally:
            await client.close()
    asyncio.run(run())


def test_cancel_uses_one_deadline_for_response_close_and_abort(tmp_path):
    """Continue abort confirmation after a bounded response close consumes its allowance.

    Flow: Hanging response close supplied → Cleanup deadline starts → Close allowance expires → Matching abort is confirmed within remaining time
    """
    async def run():
        """Bound transport closure and inspect the matching abort request.

        Flow: Client opens → Handle with hanging response created → Cancel runs → Abort body and total time checked → Client closes
        """
        cfg = settings(tmp_path)
        cfg.cleanup_timeout_s = 0.1
        calls = []

        class HangingClose(httpx.AsyncByteStream):
            """Hold response closure until its timeout cancels the operation.

            Flow: Close requested → Wait forever → Cleanup timeout cancels close
            """
            async def aclose(self):
                """Wait for cancellation from the bounded close operation.

                Flow: Close starts → Wait on unset event → Timeout cancels wait
                """
                await asyncio.Event().wait()

        async def respond(request):
            """Return matching protocol-2 confirmation for the request identity.

            Flow: Abort body read → Identity fields echoed → Confirmation returned
            """
            calls.append((request.url.path, json.loads(request.read())))
            data = calls[-1][1]
            return httpx.Response(200, json={"protocol": 2, "runtime": "vllm",
                                              "instance_id": data["instance_id"],
                                              "request_id": data["request_id"], "confirmed": True})

        client = EngineClient(cfg, transport=httpx.MockTransport(respond))
        await client.open()
        try:
            handle = RequestHandle(InferenceRequest(prompt="x"), client,
                                   response=httpx.Response(200, stream=HangingClose()),
                                   sent=True, control_instance_id="a" * 32)
            started = asyncio.get_running_loop().time()
            assert await client.cancel(handle)
            elapsed = asyncio.get_running_loop().time() - started
            assert elapsed < cfg.cleanup_timeout_s
            assert calls[0][0] == "/_control/abort"
            assert calls[0][1]["instance_id"] == "a" * 32
        finally:
            await client.close()
    asyncio.run(run())


def test_open_request_bounds_lazy_readiness_by_request_budget(tmp_path):
    """Apply the request budget to readiness when the client has no bound adapter.

    Flow: Client opens without adapter identity → Health response stalls → Request budget expires → Generation is not sent
    """
    async def run():
        """Delay readiness and check that generation does not start after the deadline.

        Flow: Controlled readiness delay configured → Request starts → Budget expires → Elapsed time and sent paths checked → Client closes
        """
        cfg = settings(tmp_path)
        paths = []

        async def respond(request):
            """Delay the first readiness response and record requested routes.

            Flow: Request path recorded → Health waits → Other route gets a valid response
            """
            paths.append(request.url.path)
            if request.url.path == "/health":
                await asyncio.sleep(0.2)
                return httpx.Response(200)
            return httpx.Response(200, json={"data": [{"id": cfg.model["served_model_name"]}]})

        client = EngineClient(cfg, transport=httpx.MockTransport(respond))
        await client.open()
        started = asyncio.get_running_loop().time()
        try:
            with pytest.raises(BackendError, match="budget expired"):
                await client.open_request(InferenceRequest(prompt="x"), 0.02)
            assert asyncio.get_running_loop().time() - started < 0.1
            assert "/v1/completions" not in paths
        finally:
            await client.close()
    asyncio.run(run())


@pytest.mark.parametrize("payload", [None, [], {}, {"confirmed": 1}, {"confirmed": "true"}])
def test_cancel_requires_structured_confirmation(tmp_path, payload):
    """Return false for malformed abort responses and nonboolean confirmation values.

    Flow: Abort response selected → Sent request handle created → Cancellation runs →
    False confirmation checked
    """
    async def run():
        """Check abort response structure for a request that reached dispatch.

        Flow: Client opened → Sent handle created → Abort requested → Confirmation rejected →
        Client closed
        """
        async def respond(request):
            """Return the selected cancellation response.

            Flow: Abort request received → Selected payload encoded → Response returned
            """
            return httpx.Response(200, content=json.dumps(payload).encode(),
                                  headers={"Content-Type": "application/json"})

        client = EngineClient(settings(tmp_path), transport=httpx.MockTransport(respond))
        await client.open()
        try:
            handle = RequestHandle(InferenceRequest(prompt="x"), client, sent=True,
                                   control_instance_id="a" * 32)
            assert await client.cancel(handle) is False
        finally:
            await client.close()
    asyncio.run(run())


def test_cancel_submits_abort_after_transport_close_error(tmp_path):
    """Request engine cleanup when response transport closure fails.

    Flow: Failing response supplied → Cancellation runs → Check abort submission and confirmation
    """
    async def run():
        """Close a failing transport and require a separate engine confirmation.

        Flow: Client opened → Sent handle created → Transport closure fails → Abort confirmed → Client closed
        """
        calls = []

        class BrokenClose(httpx.AsyncByteStream):
            """Report a controlled transport closure failure.

            Flow: Stream created → Closure requested → Raise transport error
            """
            async def aclose(self):
                """Raise the controlled closure error.

                Flow: Closure called → Raise runtime error
                """
                raise RuntimeError("controlled close failure")

        async def respond(request):
            """Confirm only the explicit engine abort request.

            Flow: Abort received → Store path → Return confirmation
            """
            calls.append(request.url.path)
            data = json.loads(request.read())
            return httpx.Response(200, json={"protocol": 2, "runtime": "vllm",
                                              "instance_id": "a" * 32,
                                              "request_id": data["request_id"], "confirmed": True})

        client = EngineClient(settings(tmp_path), transport=httpx.MockTransport(respond))
        await client.open()
        try:
            handle = RequestHandle(InferenceRequest(prompt="x"), client,
                                   response=httpx.Response(200, stream=BrokenClose()), sent=True,
                                   control_instance_id="a" * 32)
            assert await client.cancel(handle) is True
            assert calls == ["/_control/abort"]
        finally:
            await client.close()
    asyncio.run(run())
