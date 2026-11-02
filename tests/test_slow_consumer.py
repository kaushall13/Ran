"""Check bounded response writes and request ownership during slow delivery.

ASGI means Asynchronous Server Gateway Interface.
Use blocked send callbacks for deterministic write-stall checks.

Flow: Controlled write or service response supplied → Apply stall limit → Check failure, cleanup, and ownership
"""
import asyncio
import time

import pytest

from inference.cancellation import (ClientDisconnected, SendStallTimeout,
                                    send_with_limit)
from inference.recovery import RecoveryPolicy
from inference.timeout import ExecutionTimeout
from tests.fakes import FakeEngine
from tests.test_api import rows, settings
from tests.test_cancellation import call
from inference.api import create_app


def test_send_with_limit_selects_disconnect_deadline_and_stall():
    """Select the configured cause and settle a blocked send task.

    Flow: Send and failure signals prepared → Trigger each cause → Check selected exception and task cleanup
    """
    async def run():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def blocked_send(message):
            """Wait until the send limit cancels the transport operation.

            Flow: Response message received → Mark send active → Wait for cancellation → Mark send settled
            """
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                await asyncio.sleep(0.03)
                raise

        loop = asyncio.get_running_loop()
        disconnect = loop.create_future()
        with pytest.raises(SendStallTimeout):
            await send_with_limit(blocked_send, {}, deadline=time.monotonic() + 0.02,
                                  send_stall_s=0.005)
        assert cancelled.is_set()

        with pytest.raises(ExecutionTimeout):
            await send_with_limit(blocked_send, {}, deadline=time.monotonic() + 0.005,
                                  send_stall_s=1.0)

        async def signal_disconnect():
            """Complete the disconnect watcher after the send starts.

            Flow: Send starts → Disconnect signal completes → Send race selects disconnect
            """
            await started.wait()
            disconnect.set_result(None)

        signal = asyncio.create_task(signal_disconnect())
        with pytest.raises(ClientDisconnected):
            await send_with_limit(blocked_send, {}, deadline=time.monotonic() + 1.0,
                                  send_stall_s=1.0, disconnect=disconnect)
        await signal

        sends = 0

        async def count_send(message):
            """Count calls made after the caller deadline.

            Flow: Send requested → Increment counter → Return
            """
            nonlocal sends
            sends += 1

        with pytest.raises(ExecutionTimeout):
            await send_with_limit(count_send, {}, deadline=time.monotonic() - 1,
                                  send_stall_s=1.0)
        assert sends == 0

    asyncio.run(run())


def test_send_completed_before_limit_survives_late_event_loop_wakeup():
    """Keep a completed write when the event loop resumes after its limit.

    Flow: Write completes in time → Event loop pauses → Deadline passes → Completed write returns successfully
    """
    async def run():
        loop = asyncio.get_running_loop()

        def pause_loop():
            """Pause the loop after the write task completes.

            Flow: Callback starts → Block the event loop briefly → Return
            """
            time.sleep(0.08)

        async def fast_send(message):
            """Schedule a loop pause and complete the write.

            Flow: Response message received → Queue loop pause → Return successfully
            """
            loop.call_soon(pause_loop)

        await send_with_limit(fast_send, {}, deadline=time.monotonic() + 1.0,
                              send_stall_s=0.04)

    asyncio.run(run())


def test_stalled_stream_stops_writes_and_confirms_cleanup(tmp_path):
    """Stop stream writes after a stall and return confirmed request capacity.

    Flow: Stream admitted → Text delivery blocks → Stall selected → Engine cleanup confirmed → One record checked
    """
    async def run():
        cfg, engine = settings(tmp_path), FakeEngine()
        cfg.send_stall_s = 0.02
        app = create_app(cfg, client=engine)
        sent = []

        async def block_text(message, messages):
            """Hold the first text event until the send limit cancels it.

            Flow: Response body received → Check event type → Wait until cancellation
            """
            sent.append(message)
            assert app.state.service.controller.snapshot()["in_flight"] == 1
            if (message["type"] == "http.response.body"
                    and message.get("more_body", False)):
                await asyncio.Event().wait()

        async with app.router.lifespan_context(app):
            with pytest.raises(SendStallTimeout):
                await call(app, {"prompt": "x", "stream": True}, on_send=block_text)
            assert len(sent) == 2
            assert app.state.service.controller.snapshot()["in_flight"] == 0
            assert not engine.active
        record = rows(cfg)[0]
        assert record["outcome"] == "slow_consumer"
        assert record["timeout_stage"] == "delivery"
        assert record["response_started"] is True
        assert record["response_completed"] is False
        assert record["abort_confirmed"] is True
        assert engine.cancelled

    asyncio.run(run())


def test_collected_json_keeps_completed_session_until_delivery(tmp_path):
    """Keep completed engine state through a stalled collected response write.

    Flow: JSON generation completes → Body write blocks → Stall recorded → Completed engine avoids abort → Capacity released
    """
    async def run():
        cfg, engine = settings(tmp_path), FakeEngine()
        cfg.send_stall_s = 0.02
        app = create_app(cfg, client=engine)

        async def block_body(message, messages):
            """Hold the collected JSON body until the send limit cancels it.

            Flow: Response body received → Wait until cancellation → Return
            """
            if message["type"] == "http.response.body":
                assert app.state.service.controller.snapshot()["in_flight"] == 1
                assert app.state.service.controller.snapshot()["intake_in_flight"] == 1
                assert app.state.service.controller.snapshot()["reserved_tokens_in_flight"] > 0
                await asyncio.Event().wait()

        async with app.router.lifespan_context(app):
            with pytest.raises(SendStallTimeout):
                await call(app, {"prompt": "x"}, on_send=block_body)
            assert app.state.service.controller.snapshot()["in_flight"] == 0
            assert not engine.active
        record = rows(cfg)[0]
        assert record["outcome"] == "slow_consumer"
        assert record["timeout_stage"] == "delivery"
        assert record["response_started"] is True
        assert record["response_completed"] is False
        assert record["abort_confirmed"] is None
        assert engine.cancelled == []

    asyncio.run(run())


def test_upstream_error_uses_one_terminal_error_event(tmp_path):
    """Send one bounded error event when the engine fails before delivery fails.

    Flow: Stream text sent → Engine raises → Error event sent once → Response completes → Primary outcome recorded
    """
    async def run():
        cfg, engine = settings(tmp_path), FakeEngine(fail=True)
        cfg.send_stall_s = 0.1
        app = create_app(cfg, client=engine)
        sent = []

        async def collect(message, messages):
            """Store each response message for the assertion.

            Flow: ASGI message received → Append message → Return
            """
            sent.append(message)

        async with app.router.lifespan_context(app):
            output = await call(app, {"prompt": "x", "stream": True}, on_send=collect)
        bodies = [message["body"] for message in sent if message["type"] == "http.response.body"]
        assert b"event: error" in b"".join(bodies)
        assert bodies[-1].endswith(b"\n\n")
        assert len(output) == 3
        record = rows(cfg)[0]
        assert record["outcome"] == "backend_error"
        assert record["response_completed"] is True

    asyncio.run(run())


def test_stalled_error_event_keeps_primary_failure_and_stops_writes(tmp_path):
    """Preserve the engine failure when its one error event cannot be delivered.

    Flow: Engine failure selected → Error event write stalls → No later write occurs → Primary outcome recorded
    """
    async def run():
        cfg, engine = settings(tmp_path), FakeEngine(fail=True)
        cfg.send_stall_s = 0.02
        app = create_app(cfg, client=engine)
        sent = []

        async def block_error(message, messages):
            """Block only the error event and record every attempted message.

            Flow: Response message received → Store message → Hold error event until cancellation
            """
            sent.append(message)
            if (message["type"] == "http.response.body"
                    and b"event: error" in message.get("body", b"")):
                await asyncio.Event().wait()

        async with app.router.lifespan_context(app):
            with pytest.raises(SendStallTimeout):
                await call(app, {"prompt": "x", "stream": True}, on_send=block_error)
        assert len(sent) == 3
        record = rows(cfg)[0]
        assert record["outcome"] == "backend_error"
        assert record["requested_outcome"] == "backend_error"
        assert record["timeout_stage"] == "delivery"
        assert record["response_completed"] is False

    asyncio.run(run())


def test_uncertain_stall_retains_capacity_until_recovery(tmp_path):
    """Retain slot and token ownership until automatic engine confirmation.

    Flow: First abort is declined → Recovery owns the reservation → Matching retry confirms cleanup → Capacity returns once
    """
    async def run():
        class DeclineFirstEngine(FakeEngine):
            """Decline one cleanup result and confirm the next request.

            Flow: First cancel call → Return false → Later cancel call → Remove active identity and confirm
            """
            def __init__(self):
                """Create normal fake engine state and arm one declined result.

                Flow: Fake engine initialized → First cancellation decline enabled
                """
                super().__init__()
                self.decline_first = True

            async def cancel(self, handle):
                """Return false once, then use fake engine confirmation.

                Flow: Handle received → Check first-call state → Decline once or confirm cleanup
                """
                if self.decline_first:
                    self.decline_first = False
                    self.cancelled.append(handle.request.request_id)
                    return False
                return await super().cancel(handle)

        cfg, engine = settings(tmp_path), DeclineFirstEngine()
        cfg.send_stall_s = 0.02
        cfg.recovery = RecoveryPolicy(max_retries=2, initial_delay_s=0.15,
                                      max_delay_s=0.15)
        app = create_app(cfg, client=engine)

        async def block_text(message, messages):
            """Hold the first text write until the configured stall limit.

            Flow: Nonterminal body received → Wait for send cancellation
            """
            if message["type"] == "http.response.body" and message.get("more_body", False):
                await asyncio.Event().wait()

        async with app.router.lifespan_context(app):
            with pytest.raises(SendStallTimeout):
                await call(app, {"prompt": "x", "stream": True}, on_send=block_text)
            before = app.state.service.controller.snapshot()
            assert before["in_flight"] == 1
            assert before["reserved_tokens_in_flight"] > 0
            deadline = time.monotonic() + 2
            while time.monotonic() < deadline:
                recovery = app.state.service.recovery.snapshot()
                if recovery["recovered"] == 1 and recovery["pending"] == 0:
                    break
                await asyncio.sleep(0.01)
            assert recovery["recovered"] == 1
            after = app.state.service.controller.snapshot()
            assert after["in_flight"] == after["reserved_tokens_in_flight"] == 0
            assert engine.active == set()
        record = rows(cfg)[0]
        assert record["outcome"] == "abort_unconfirmed"
        assert record["requested_outcome"] == "slow_consumer"
        assert engine.cancelled.count(record["request_id"]) == 2

    asyncio.run(run())
