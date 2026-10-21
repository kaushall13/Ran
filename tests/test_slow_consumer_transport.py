"""Check send-stall cleanup through a real Uvicorn socket.

ASGI means Asynchronous Server Gateway Interface. TCP means Transmission Control Protocol.
The fake backend creates output. The socket and Uvicorn transport are real.

Flow: Start local service → Stop client reads after headers → Observe Uvicorn drain wait →
Check cleanup → Send a replacement request
"""
import asyncio
from contextlib import asynccontextmanager
import json
import socket
import time

import httpx
import uvicorn

from inference.api import create_app
from inference.streaming import StreamEvent
from tests.test_api import rows, settings


class LargeOutputEngine:
    """Produce bounded synthetic output for a real transport backpressure check.

    Flow: Service opens backend → Request opens → Selected stream yields output → Completion or confirmed cancellation updates identity
    """

    def __init__(self, chunk_count: int = 512):
        """Set one bounded output count and create engine request state.

        Flow: Chunk count received → Set output limit → Initialize request, activity, and cancellation state
        """
        self.chunk_count = chunk_count
        self.active = set()
        self.cancelled = []
        self.requests = []
        self.instance_id = "transport-test-engine"
        self.available = True

    async def open(self) -> None:
        """Mark the controlled backend ready for service requests.

        Flow: Backend open called → Mark backend available
        """
        self.available = True

    async def close(self) -> None:
        """Mark the controlled backend closed after server shutdown.

        Flow: Backend close called → Mark backend unavailable
        """
        self.available = False

    async def ready(self) -> bool:
        """Return the controlled backend availability.

        Flow: Readiness requested → Return current availability
        """
        return self.available

    async def count_prompt_tokens(self, prompt: str, timeout_s: float) -> int:
        """Return a local count for the test prompt.

        Flow: Prompt received → Count whitespace-separated parts → Return at least one token
        """
        return max(1, len(prompt.split()))

    async def open_request(self, request, budget_s: float, handle) -> None:
        """Register one active request before the service starts reading output.

        Flow: Request and handle received → Store request → Mark handle sent and active
        """
        handle.sent = True
        handle.control_instance_id = self.instance_id
        self.requests.append(request)
        self.active.add(request.request_id)

    async def stream(self, handle):
        """Yield large pieces for the stalled request and small output for its replacement.

        Flow: Request identity checked → Yield bounded output pieces → Mark normal completion and yield terminal event
        """
        if handle.request.prompt == "backpressure":
            piece = "x" * 65536
            for _ in range(self.chunk_count):
                yield StreamEvent({"text": piece})
            handle.completed = True
            self.active.discard(handle.request.request_id)
            yield StreamEvent(done=True)
            return
        yield StreamEvent({"text": "replacement"})
        handle.completed = True
        self.active.discard(handle.request.request_id)
        yield StreamEvent(done=True)

    async def cancel(self, handle) -> bool:
        """Confirm cancellation and remove only the matching active request.

        Flow: Handle received → Record request identity → Remove active identity → Return confirmation
        """
        self.cancelled.append(handle.request.request_id)
        self.active.discard(handle.request.request_id)
        return True


@asynccontextmanager
async def running_server(app):
    """Serve the test application on an ephemeral local TCP socket.

    Flow: Bind local socket → Start Uvicorn → Yield address → Request shutdown → Await server exit → Close socket
    """
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    listener.setblocking(False)
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port,
        http="h11", log_level="critical", lifespan="on"))
    task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        async with asyncio.timeout(5):
            while not server.started:
                if task.done():
                    await task
                await asyncio.sleep(0.01)
        yield port
    finally:
        server.should_exit = True
        try:
            await asyncio.wait_for(task, 5)
        finally:
            listener.close()


async def wait_for_record(path, outcome: str, timeout_s: float = 5.0) -> dict:
    """Wait for one service record with the selected outcome.

    Flow: Record path and outcome received → Read records until match or timeout → Return matching record
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                record = json.loads(line)
                if record.get("outcome") == outcome:
                    return record
        await asyncio.sleep(0.01)
    raise TimeoutError(f"service did not record outcome {outcome}")


def test_real_socket_backpressure_triggers_cleanup(tmp_path, monkeypatch):
    """Require a real Uvicorn drain wait before accepting slow-consumer evidence.

    Flow: Small receive buffer prepared → Headers read → Client stops reading → Drain wait observed → Cleanup and replacement request checked
    """
    from uvicorn.protocols.http.flow_control import FlowControl

    async def run():
        cfg, engine = settings(tmp_path), LargeOutputEngine()
        cfg.send_stall_s = 0.25
        app = create_app(cfg, client=engine)
        drain_wait = asyncio.Event()
        original_drain = FlowControl.drain

        async def observe_drain(flow):
            """Record a drain call only when Uvicorn has paused writes.

            Flow: Drain called → Check write-paused state → Mark actual backpressure → Await original drain
            """
            if flow.write_paused:
                drain_wait.set()
            await original_drain(flow)

        monkeypatch.setattr(FlowControl, "drain", observe_drain)
        async with running_server(app) as port:
            client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
            client_socket.setblocking(False)
            await asyncio.get_running_loop().sock_connect(client_socket, ("127.0.0.1", port))
            reader, writer = await asyncio.open_connection(sock=client_socket)
            body = json.dumps({"prompt": "backpressure", "max_tokens": 8, "stream": True}).encode()
            writer.write(b"POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                         + f"Content-Length: {len(body)}\r\n\r\n".encode() + body)
            await writer.drain()
            headers = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), 5)
            assert b"200" in headers.split(b"\r\n", 1)[0]
            await asyncio.wait_for(drain_wait.wait(), 5)
            record = await wait_for_record(cfg.telemetry_path, "slow_consumer")
            assert record["timeout_stage"] == "delivery"
            assert record["abort_confirmed"] is True
            assert not engine.active
            assert app.state.service.controller.snapshot()["in_flight"] == 0
            writer.close()
            await writer.wait_closed()
            async with httpx.AsyncClient(timeout=5, trust_env=False) as client:
                response = await client.post(f"http://127.0.0.1:{port}/generate",
                    json={"prompt": "replacement", "max_tokens": 8})
            assert response.status_code == 200
            assert response.json()["text"] == "replacement"

    asyncio.run(run())
