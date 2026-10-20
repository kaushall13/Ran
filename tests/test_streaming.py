"""Check event parsing, transport fragments, and engine stream conversion.

SSE means server-sent events. Use a controlled HTTP transport for both engines.
HTTP means Hypertext Transfer Protocol.

Flow: Controlled event lines and transport fragments supplied → Events decoded → Output,
usage, completion, and parser errors checked
"""
import asyncio

import httpx
import pytest

from inference.client import BackendInputError, EngineClient, RequestHandle
from inference.request import InferenceRequest
from inference.streaming import StreamError, collect_text, decode_events
from tests.test_api import settings


async def lines(values):
    """Yield complete text lines from controlled event data.

    Flow: Line values supplied → Values yielded in order
    """
    for value in values:
        yield value


def test_multiline_events_comments_and_end_marker():
    """Parse joined data fields and ignore comments before a valid end marker.

    Flow: Asynchronous parser test runs → Comment and joined data fields supplied → Data and end
    marker checked
    """
    async def run():
        """Collect a multiline data object and its end marker.

        Flow: Comment and split data lines yielded → Events decoded → Joined text and completion
        checked
        """
        events = [e async for e in decode_events(lines([': comment', 'data: {"text":',
                   'data: "a"}', '', 'data: [DONE]', '']))]
        assert events[0].data == {"text": "a"} and events[1].done
    asyncio.run(run())


@pytest.mark.parametrize("data", [['data: invalid', ''], ['data: []', ''],
                                 ['data: {"text": "x"}', '']])
def test_invalid_or_truncated_stream(data):
    """Reject malformed objects and streams without an end marker.

    Flow: Invalid event data supplied → Asynchronous parser test runs → StreamError checked
    """
    async def run():
        """Consume controlled invalid event lines and inspect the parser error.

        Flow: Invalid lines yielded → Parser consumes events → StreamError checked
        """
        with pytest.raises(StreamError):
            _ = [e async for e in decode_events(lines(data))]
    asyncio.run(run())


class Fragments(httpx.AsyncByteStream):
    """Split byte data inside event fields and text characters.

    Flow: Controlled byte fragments prepared → Iterator yields partial event fields → Client
    reconstructs complete lines
    """

    async def __aiter__(self):
        """Yield partial transport data for line decoder tests.

        Flow: Partial byte segments selected → Segments yielded in transport order
        """
        for part in [b'da', b'ta: {"choices":[{"text":"h', b'i"}]}\r\n\r',
                     b'\ndata: {"choices":[],"usage":{"completion_tokens":1}}\n\n',
                     b'data: [DO', b'NE]\n\n']:
            yield part


def test_split_transport_and_usage_only_events(tmp_path):
    """Join fragmented transport bytes and preserve a separate usage event.

    Flow: Asynchronous transport test runs → Split events reconstructed → Text, usage, and
    completion checked
    """
    async def run():
        """Dispatch through a controlled transport and inspect normalized output.

        Flow: Controlled client opened → Response requested → Fragmented events collected → Text,
        usage, and completion checked → Client closed
        """
        cfg = settings(tmp_path)

        async def response(request):
            """Return the fragmented engine stream.

            Flow: Readiness request received → Return protocol-2 identity or fragmented generation stream
            """
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": cfg.model["served_model_name"]}]})
            if request.url.path == "/_control/info":
                return httpx.Response(200, json={"protocol": 2, "runtime": "vllm",
                                                  "instance_id": "a" * 32})
            return httpx.Response(200, stream=Fragments())
        client = EngineClient(cfg, transport=httpx.MockTransport(response))
        await client.open()
        handle = RequestHandle(InferenceRequest(prompt="x"), client)
        await client.open_request(handle.request, 1, handle)
        result = await collect_text(client.stream(handle))
        assert result == {"text": "hi", "usage": {"completion_tokens": 1}}
        assert handle.completed
        await client.close()
    asyncio.run(run())


def test_sglang_abort_event_is_not_reported_as_completion(tmp_path):
    """Raise a typed input error when SGLang aborts a request inside a stream.

    Flow: SGLang abort event received → Placeholder usage ignored → Input error raised →
    Request stays incomplete
    """
    async def run():
        """Send a controlled SGLang abort event and inspect its result.

        Flow: SGLang settings selected → Abort stream returned → Typed failure checked → Client closed
        """
        cfg = settings(tmp_path)
        cfg.runtime = "sglang"
        cfg.model["runtime"] = "sglang"
        cfg.model["served_model_name"] = "qwen3.5-0.8b-sglang"

        async def response(request):
            """Return an aborted generation with placeholder token usage.

            Flow: Generation path received → Abort metadata encoded → Stream response returned
            """
            if request.url.path == "/health":
                return httpx.Response(200)
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={"data": [{"id": cfg.model["served_model_name"]}]})
            if request.url.path == "/_control/info":
                return httpx.Response(200, json={"protocol": 2, "runtime": "sglang",
                                                  "instance_id": "b" * 32})
            if request.url.path == "/generate":
                body = ('data: {"text":"","meta_info":{"prompt_tokens":1,"completion_tokens":1,'
                        '"finish_reason":{"type":"abort","status_code":400,"message":"input too long"}}}\n\n'
                        'data: [DONE]\n\n')
                return httpx.Response(200, text=body)
            return httpx.Response(200, json={"protocol": 2, "runtime": "sglang",
                                              "instance_id": "b" * 32})

        client = EngineClient(cfg, transport=httpx.MockTransport(response))
        await client.open()
        handle = RequestHandle(InferenceRequest(prompt="x", max_tokens=1), client)
        await client.open_request(handle.request, 1, handle)
        with pytest.raises(BackendInputError, match="input too long"):
            await collect_text(client.stream(handle))
        assert not handle.completed
        await client.close()

    asyncio.run(run())
