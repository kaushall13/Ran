"""Check native token counting through a separate bounded engine client.

HTTP means Hypertext Transfer Protocol. JSON means JavaScript Object Notation.

Flow: Controlled tokenizer response supplied → Runtime path selected → Bounded body read →
Count checked or typed failure returned
"""
import asyncio
import json

import httpx
import pytest

from inference.client import EngineClient, TokenizerUnavailable
from inference.request import InferenceRequest
from inference.streaming import collect_text
from inference.timeout import ExecutionTimeout
from tests.test_api import settings


@pytest.mark.parametrize("runtime,path", [("vllm", "/tokenize"), ("sglang", "/v1/tokenize")])
def test_native_token_count_uses_runtime_route_and_separate_client(tmp_path, runtime, path):
    """Send the prompt to the selected native route and check its token count.

    Flow: Client opened → Native route and payload checked → Count returned → Clients closed
    """
    async def run():
        """Check endpoint, payload, client separation, and response closure.

        Flow: Controlled response installed → Count requested → Route and payload checked
        """
        seen = []

        async def respond(request):
            """Return one controlled count response and retain request evidence.

            Flow: Token request received → Path and body saved → Count response returned
            """
            seen.append((request.url.path, json.loads(request.read())))
            return httpx.Response(200, json={"count": 2, "tokens": [11, 12]})

        cfg = settings(tmp_path)
        cfg.runtime = runtime
        cfg.model["runtime"] = runtime
        client = EngineClient(cfg, transport=httpx.MockTransport(respond))
        await client.open()
        try:
            assert client.token_http is not client.http
            assert await client.count_prompt_tokens("alpha beta", 1.0) == 2
            assert seen[0][0] == path
            assert seen[0][1]["prompt"] == "alpha beta"
        finally:
            await client.close()

    asyncio.run(run())


@pytest.mark.parametrize("payload", [
    None,
    [],
    {"count": True, "tokens": [1]},
    {"count": 2, "tokens": [1]},
    {"count": 1, "tokens": "1"},
])
def test_native_token_count_rejects_malformed_response(tmp_path, payload):
    """Reject invalid JSON shapes, count types, and token list mismatches.

    Flow: Malformed response selected → Native count requested → Tokenizer error checked
    """
    async def run():
        """Return one malformed count response and check the typed failure.

        Flow: Client opened → Count requested → Invalid response rejected → Client closed
        """
        async def respond(request):
            """Encode the selected controlled payload.

            Flow: Request received → Payload encoded → Response returned
            """
            return httpx.Response(200, json=payload)

        client = EngineClient(settings(tmp_path), transport=httpx.MockTransport(respond))
        await client.open()
        try:
            with pytest.raises(TokenizerUnavailable):
                await client.count_prompt_tokens("alpha", 1.0)
        finally:
            await client.close()

    asyncio.run(run())


def test_native_token_count_bounds_response_bytes(tmp_path):
    """Stop reading when the tokenizer response exceeds two mebibytes.

    Flow: Oversized response selected → Bounded chunks read → Error and stream closure checked
    """
    async def run():
        """Return an oversized body and check response closure and error type.

        Flow: Client opened → Count requested → Error and closure checked → Client closed
        """
        class Body(httpx.AsyncByteStream):
            """Yield a controlled response larger than the client limit.

            Flow: Response iterator requested → Oversized chunk yielded → Close state recorded
            """
            def __init__(self):
                """Initialize the stream closure marker.

                Flow: Stream created → Closed state set to false
                """
                self.closed = False

            async def __aiter__(self):
                """Yield one body chunk above the response limit.

                Flow: Body read → Oversized chunk yielded
                """
                yield b" " * (2 * 1024 * 1024 + 1)

            async def aclose(self):
                """Record stream closure.

                Flow: Close called → Closed state set to true
                """
                self.closed = True

        body = Body()

        async def respond(request):
            """Return the tracked oversized stream.

            Flow: Token request received → Tracked stream returned
            """
            return httpx.Response(200, stream=body)

        client = EngineClient(settings(tmp_path), transport=httpx.MockTransport(respond))
        await client.open()
        try:
            with pytest.raises(TokenizerUnavailable, match="exceeds"):
                await client.count_prompt_tokens("alpha", 1.0)
            assert body.closed
        finally:
            await client.close()

    asyncio.run(run())


def test_native_token_count_maps_transport_timeout(tmp_path):
    """Report a transport timeout at the tokenization stage.

    Flow: Controlled timeout raised → Native client maps failure → Tokenization stage checked
    """
    async def run():
        """Raise a controlled read timeout and check the public timeout stage.

        Flow: Client opened → Count requested → Timeout stage checked → Client closed
        """
        async def respond(request):
            """Raise the selected transport timeout.

            Flow: Token request received → Read timeout raised
            """
            raise httpx.ReadTimeout("controlled timeout")

        client = EngineClient(settings(tmp_path), transport=httpx.MockTransport(respond))
        await client.open()
        try:
            with pytest.raises(ExecutionTimeout) as raised:
                await client.count_prompt_tokens("alpha", 1.0)
            assert raised.value.stage == "tokenization"
        finally:
            await client.close()

    asyncio.run(run())


def test_native_token_count_preserves_primary_error_when_close_fails(tmp_path):
    """Keep the tokenizer failure when response cleanup also fails.

    Flow: Error response returned → Typed tokenizer error raised → Response close fails → Original error returned
    """
    async def run():
        """Return an error response whose stream also fails during closure.

        Flow: Client opened → Error response received → Close failure injected → Typed failure checked → Client closed
        """
        class Body(httpx.AsyncByteStream):
            """Raise during response closure after the endpoint error.

            Flow: Response cleanup starts → Controlled close error raised
            """
            async def __aiter__(self):
                """Yield no response data.

                Flow: Body read → Empty stream returned
                """
                if False:
                    yield b""

            async def aclose(self):
                """Raise the selected cleanup error.

                Flow: Close requested → Runtime error raised
                """
                raise RuntimeError("controlled close failure")

        async def respond(request):
            """Return a failing HTTP response with the tracked stream.

            Flow: Token request received → Error status and body returned
            """
            return httpx.Response(503, stream=Body())

        client = EngineClient(settings(tmp_path), transport=httpx.MockTransport(respond))
        await client.open()
        try:
            with pytest.raises(TokenizerUnavailable, match="503"):
                await client.count_prompt_tokens("alpha", 1.0)
        finally:
            await client.close()

    asyncio.run(run())


def test_token_count_uses_connections_outside_generation_pool(tmp_path):
    """Complete native counting while the only generation connection stays occupied.

    Flow: Local server opened → Generation response holds its connection → Token count uses a second pool → Both operations close
    """
    async def run():
        """Hold generation open and prove that the token pool remains available.

        Flow: Generation connection held → Count request uses token pool → Generation completes → Both clients close
        """
        generation_release = asyncio.Event()

        async def serve(reader, writer):
            """Return one held generation stream or one native count response.

            Flow: HTTP request read → Route selected → Response written → Connection closed
            """
            try:
                request_line = await reader.readline()
                headers = {}
                while line := await reader.readline():
                    if line in (b"\r\n", b"\n"):
                        break
                    key, value = line.decode("latin1").split(":", 1)
                    headers[key.lower()] = value.strip()
                size = int(headers.get("content-length", "0"))
                if size:
                    await reader.readexactly(size)
                path = request_line.decode("latin1").split(" ")[1]
                if path == "/health":
                    body = b"{}"
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n")
                    writer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                elif path == "/v1/models":
                    body = json.dumps({"data": [{"id": cfg.model["served_model_name"]}]}).encode()
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n")
                    writer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                elif path == "/_control/info":
                    body = json.dumps({"protocol": 2, "runtime": "vllm",
                                       "instance_id": "a" * 32}).encode()
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n")
                    writer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                elif path == "/v1/completions":
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n")
                    await writer.drain()
                    first = b'data: {"choices":[{"text":"held"}]}\n\n'
                    writer.write(f"{len(first):X}\r\n".encode() + first + b"\r\n")
                    await writer.drain()
                    await generation_release.wait()
                    final = b"data: [DONE]\n\n"
                    writer.write(f"{len(final):X}\r\n".encode() + final + b"\r\n0\r\n\r\n")
                else:
                    body = b'{"count":1,"tokens":[7]}'
                    writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nConnection: close\r\n")
                    writer.write(f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()

        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        cfg = settings(tmp_path)
        cfg.base_url = f"http://127.0.0.1:{port}/v1"
        client = EngineClient(cfg)
        await client.open(max_connections=1)
        try:
            request = InferenceRequest(prompt="held generation")
            handle = await client.open_request(request, 5.0)
            assert await asyncio.wait_for(client.count_prompt_tokens("count me", 1.0), 0.5) == 1
            generation_release.set()
            result = await collect_text(client.stream(handle))
            assert result["text"] == "held"
        finally:
            generation_release.set()
            await client.close()
            server.close()
            await server.wait_closed()

    asyncio.run(run())
