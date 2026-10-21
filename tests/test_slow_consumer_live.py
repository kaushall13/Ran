"""Check send-stall cleanup with one real model engine.

HTTP means Hypertext Transfer Protocol. Run one selected engine at a time.
These checks prove engine cleanup. They do not measure performance.

Flow: Opt-in enabled → Real engine selected → Controlled response write stalls → Adapter confirmation and capacity checked
"""
import asyncio
import json
import os
import time

import httpx
import pytest

from inference.api import create_app
from inference.cancellation import SendStallTimeout
from inference.client import EngineClient
from inference.config import load_service_config
from inference.recovery import RecoveryPolicy
from tests.test_cancellation import call

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE_SERVICE") != "1",
                                reason="live service is opt-in")


class RecordingAbortClient(EngineClient):
    """Record cancellation requests and optionally decline the first confirmation.

    Flow: Service requests cancellation → Record identity → Optionally decline once → Use real adapter for confirmation
    """

    def __init__(self, config, *, fail_first: bool = False):
        """Create the real engine client and store the test failure control.

        Flow: Service configuration and failure control received → Create engine adapter → Initialize cancellation history
        """
        super().__init__(config)
        self.fail_first = fail_first
        self.cancel_calls = []

    async def cancel(self, handle) -> bool:
        """Decline one selected abort or request real engine confirmation.

        Flow: Request handle received → Record identity → Apply first-call control → Return real confirmation
        """
        self.cancel_calls.append(handle.request.request_id)
        if self.fail_first:
            self.fail_first = False
            return False
        return await super().cancel(handle)


def live_config(tmp_path):
    """Load the selected live service settings and isolate request records.

    Flow: Config path selected → Service settings loaded → Record path isolated → Short send limit set → Return configuration
    """
    path = os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml")
    cfg = load_service_config(path)
    cfg.telemetry_path = tmp_path / "requests.jsonl"
    cfg.send_stall_s = 0.1
    return cfg


def read_records(path):
    """Read request records written by one live test application.

    Flow: JSONL path received → Decode each line → Return request records
    """
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


async def wait_for_recovery(state, timeout_s: float = 10.0) -> dict:
    """Wait for automatic cancellation recovery without probing service readiness.

    Flow: Recovery state read → Wait while one abort is pending → Return the recovered snapshot or fail
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        snapshot = state.recovery.snapshot()
        if snapshot["recovered"] == 1 and snapshot["pending"] == 0:
            return snapshot
        await asyncio.sleep(0.02)
    raise TimeoutError("live engine cleanup did not recover")


def test_live_stream_stall_confirms_engine_cleanup(tmp_path):
    """Confirm a real adapter abort after a controlled stream write stalls.

    Flow: Real engine dispatches → Test write blocks → Stall limit expires → Adapter confirms abort → Replacement request completes
    """
    async def run():
        cfg = live_config(tmp_path)
        client = RecordingAbortClient(cfg)
        app = create_app(cfg, client=client)
        sent = []

        async def block_body(message, messages):
            """Block one nonterminal stream body until the service cancels the write.

            Flow: Response body received → Record message → Wait for send cancellation
            """
            sent.append(message)
            if message["type"] == "http.response.body" and message.get("more_body", False):
                await asyncio.Event().wait()

        async with app.router.lifespan_context(app):
            with pytest.raises(SendStallTimeout):
                await call(app, {"prompt": "Write a long numbered list of facts.",
                    "max_tokens": 512, "stream": True}, on_send=block_body)
            assert len(sent) == 2
            record = read_records(cfg.telemetry_path)[0]
            assert record["outcome"] == "slow_consumer"
            assert record["abort_confirmed"] is True
            assert client.cancel_calls == [record["request_id"]]
            async with httpx.AsyncClient(timeout=10, trust_env=False) as engine:
                active = (await engine.get(cfg.base_url.removesuffix("/v1") + "/_control/info")).json()["active"]
            assert active == {}
            replacement = await call(app, {"prompt": "2 + 2 =", "max_tokens": 8})
            body = b"".join(message.get("body", b"") for message in replacement
                             if message["type"] == "http.response.body")
            assert json.loads(body)["text"].strip()

    asyncio.run(run())


def test_live_stall_recovers_after_initial_uncertainty(tmp_path):
    """Retain service ownership until the recovery worker receives real confirmation.

    Flow: First abort is declined → Slot and tokens remain → Recovery retries without readiness probes → Replacement request completes
    """
    async def run():
        cfg = live_config(tmp_path)
        cfg.recovery = RecoveryPolicy(max_retries=3, initial_delay_s=0.1, max_delay_s=0.2)
        client = RecordingAbortClient(cfg, fail_first=True)
        app = create_app(cfg, client=client)

        async def block_body(message, messages):
            """Hold one stream write until the stall limit expires.

            Flow: Response body received → Wait for cancellation
            """
            if message["type"] == "http.response.body" and message.get("more_body", False):
                await asyncio.Event().wait()

        async with app.router.lifespan_context(app):
            with pytest.raises(SendStallTimeout):
                await call(app, {"prompt": "Write a long numbered list of facts.",
                    "max_tokens": 512, "stream": True}, on_send=block_body)
            assert app.state.service.controller.snapshot()["in_flight"] == 1
            assert app.state.service.controller.snapshot()["reserved_tokens_in_flight"] > 0
            recovery = await wait_for_recovery(app.state.service)
            assert recovery["retained_tokens"] == 0
            assert app.state.service.controller.snapshot()["in_flight"] == 0
            assert len(client.cancel_calls) >= 2
            record = read_records(cfg.telemetry_path)[0]
            assert record["outcome"] == "abort_unconfirmed"
            assert record["requested_outcome"] == "slow_consumer"
            replacement = await call(app, {"prompt": "2 + 2 =", "max_tokens": 8})
            body = b"".join(message.get("body", b"") for message in replacement
                             if message["type"] == "http.response.body")
            assert json.loads(body)["text"].strip()

    asyncio.run(run())


def test_live_json_stall_does_not_abort_completed_generation(tmp_path):
    """Keep collected JSON delivery ownership without aborting completed engine work.

    Flow: Real generation completes → JSON body write blocks → Stall is recorded → Completed engine remains un-aborted
    """
    async def run():
        cfg = live_config(tmp_path)
        client = RecordingAbortClient(cfg)
        app = create_app(cfg, client=client)

        async def block_body(message, messages):
            """Hold the collected body until the stall limit cancels its write.

            Flow: JSON body received → Wait for cancellation
            """
            if message["type"] == "http.response.body":
                await asyncio.Event().wait()

        async with app.router.lifespan_context(app):
            with pytest.raises(SendStallTimeout):
                await call(app, {"prompt": "Return the word ready.",
                    "max_tokens": 8}, on_send=block_body)
            record = read_records(cfg.telemetry_path)[0]
            assert record["outcome"] == "slow_consumer"
            assert record["response_started"] is True
            assert record["response_completed"] is False
            assert client.cancel_calls == []

    asyncio.run(run())
