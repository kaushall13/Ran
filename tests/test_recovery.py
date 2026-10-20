"""Check automatic cleanup retries and exact admission ownership.

Use controlled engine results and short retry delays.
Do not infer engine performance from these tests.

Flow: Acquire a weighted slot → Register uncertain cleanup → Retry by policy → Confirm or retain ownership → Stop worker
"""
import asyncio
import json

import pytest

from inference.client import RequestHandle
from inference.concurrency import AdmissionController, ConcurrencyConfig
from inference.recovery import CancellationRecovery, RecoveryPolicy
from inference.request import InferenceRequest
from tests.fakes import FakeEngine


def controller():
    """Create two request slots and a small token budget for recovery checks.

    Flow: Test limits selected → Admission controller created → Controller returned
    """
    return AdmissionController(ConcurrencyConfig(max_in_flight=2, max_queued=2,
                                                  max_queue_wait_s=0.2,
                                                  max_tokens_in_flight=10))


def pending_handle(engine, text):
    """Create one sent request handle for the controlled backend.

    Flow: Backend and prompt received → Request created → Handle bound to adapter identity → Return handle
    """
    handle = RequestHandle(InferenceRequest(prompt=text), engine, sent=True)
    handle.control_instance_id = engine.instance_id
    return handle


async def wait_for(predicate, timeout=1.0):
    """Wait for one recovery state change within a bounded test interval.

    Flow: Predicate supplied → Check state → Yield briefly → Return on match or raise TimeoutError
    """
    async with asyncio.timeout(timeout):
        while not predicate():
            await asyncio.sleep(0.001)


def test_worker_retries_serially_and_releases_confirmed_slots(tmp_path):
    """Run due aborts one at a time and return both confirmed reservations.

    Flow: Two slots acquired → Two aborts registered → Worker retries each entry → Capacity returns once per request
    """
    async def run():
        """Measure concurrent cancel calls and inspect both releases.

        Flow: Controlled delayed cancel set → Worker started → Two entries added → Retries settle → Concurrency and capacity checked → Worker stopped
        """
        class SerialEngine(FakeEngine):
            """Track the number of simultaneous cleanup calls.

            Flow: Retry begins → Active cleanup count increases → Delay completes → Confirmation returned → Count decreases
            """
            def __init__(self):
                """Create serial cleanup counters and confirmed state.

                Flow: Engine created → Counters set to zero → Confirmation enabled
                """
                super().__init__(confirmed=True)
                self.cleanups = 0
                self.max_cleanups = 0

            async def cancel(self, handle):
                """Delay and confirm cleanup while tracking concurrent calls.

                Flow: Handle received → Increment active count → Wait briefly → Decrement count → Confirm
                """
                self.cleanups += 1
                self.max_cleanups = max(self.max_cleanups, self.cleanups)
                await asyncio.sleep(0.01)
                self.cleanups -= 1
                return True

        engine, ctrl = SerialEngine(), controller()
        manager = CancellationRecovery(RecoveryPolicy(initial_delay_s=0.001),
                                      max_pending=2, telemetry_path=str(tmp_path / "requests.jsonl"))
        manager.start()
        slots = [ctrl.slot(token_cost=3) for _ in range(2)]
        for slot in slots:
            await slot.__aenter__()
        for index, slot in enumerate(slots):
            manager.add(pending_handle(engine, str(index)), slot, reserved_tokens=3)
        try:
            await wait_for(lambda: manager.snapshot()["pending"] == 0)
            assert engine.max_cleanups == 1
            assert ctrl.snapshot()["in_flight"] == 0
            assert ctrl.snapshot()["reserved_tokens_in_flight"] == 0
        finally:
            assert await manager.stop(1)

    asyncio.run(run())


def test_exhaustion_retains_capacity_without_busy_retry(tmp_path):
    """Stop retries at the configured count and retain the exact token reservation.

    Flow: Two abort attempts decline confirmation → Entry exhausts → Capacity remains held → No extra attempt runs
    """
    async def run():
        """Check exhaustion state, event records, and idle worker behavior.

        Flow: Slot and handle created → Worker started → Entry registered → Retry limit reached → Delay observed → Worker stopped
        """
        engine, ctrl = FakeEngine(confirmed=False), controller()
        manager = CancellationRecovery(
            RecoveryPolicy(max_retries=2, initial_delay_s=0.002, max_delay_s=0.004),
            max_pending=2, telemetry_path=str(tmp_path / "requests.jsonl"),
        )
        slot = ctrl.slot(token_cost=7)
        await slot.__aenter__()
        manager.start()
        manager.add(pending_handle(engine, "keep capacity"), slot, reserved_tokens=7)
        try:
            await wait_for(lambda: manager.snapshot()["exhausted"] == 1)
            before = manager.snapshot()
            assert before["total_attempts"] == 2
            assert before["retained_tokens"] == 7
            assert ctrl.snapshot()["in_flight"] == 1
            assert ctrl.snapshot()["reserved_tokens_in_flight"] == 7
            await asyncio.sleep(0.02)
            assert manager.snapshot()["total_attempts"] == 2
            event_path = tmp_path / "requests.recovery.jsonl"
            events = [json.loads(line) for line in event_path.read_text().splitlines()]
            assert [event["event"] for event in events] == ["retry_failed", "exhausted"]
            assert events[-1]["retained_tokens"] == 7
        finally:
            assert await manager.stop(1)
        assert ctrl.snapshot()["in_flight"] == 1

    asyncio.run(run())


def test_stop_keeps_unconfirmed_ownership(tmp_path):
    """Stop retry scheduling and keep capacity when an abort remains uncertain.

    Flow: Uncertain entry registered → Worker stops → Shutdown event written → Slot and token ownership remain
    """
    async def run():
        """Stop before the first retry and inspect retained ownership.

        Flow: Slot acquired → Entry registered for a later retry → Stop requested → Shutdown event and retained slot checked
        """
        engine, ctrl = FakeEngine(confirmed=False), controller()
        manager = CancellationRecovery(RecoveryPolicy(initial_delay_s=1.0),
                                      max_pending=2, telemetry_path=str(tmp_path / "requests.jsonl"))
        slot = ctrl.slot(token_cost=4)
        await slot.__aenter__()
        manager.start()
        manager.add(pending_handle(engine, "shutdown"), slot, reserved_tokens=4)
        assert await manager.stop(1)
        snapshot = manager.snapshot()
        assert snapshot["worker_state"] == "stopped"
        assert snapshot["pending"] == 1 and snapshot["retained_tokens"] == 4
        assert ctrl.snapshot()["in_flight"] == 1
        event = json.loads((tmp_path / "requests.recovery.jsonl").read_text().splitlines()[0])
        assert event["event"] == "shutdown_unresolved"
        assert event["confirmed"] is False

    asyncio.run(run())


def test_worker_timeout_does_not_close_over_live_cleanup(tmp_path):
    """Report a stuck cleanup without releasing its slot or forgetting the worker task.

    Flow: Cleanup blocks → Shutdown wait expires → Worker remains referenced → Cleanup is released → Ownership remains retained
    """
    async def run():
        """Release the controlled cleanup after the manager reports timeout.

        Flow: Blocking cancel configured → Entry becomes due → Stop times out → Test releases cancel → Worker settles
        """
        entered, release = asyncio.Event(), asyncio.Event()

        class StuckEngine(FakeEngine):
            """Hold cleanup until the test releases its barrier.

            Flow: Cancel received → Signal entry → Wait for release → Decline confirmation
            """
            async def cancel(self, handle):
                """Wait for the test barrier and return uncertainty.

                Flow: Cleanup starts → Test is signaled → Barrier released → False confirmation returned
                """
                entered.set()
                await release.wait()
                return False

        engine, ctrl = StuckEngine(), controller()
        manager = CancellationRecovery(RecoveryPolicy(initial_delay_s=0.001),
                                      max_pending=2, telemetry_path=str(tmp_path / "requests.jsonl"))
        slot = ctrl.slot(token_cost=2)
        await slot.__aenter__()
        manager.start()
        manager.add(pending_handle(engine, "stuck"), slot, reserved_tokens=2)
        await entered.wait()
        assert await manager.stop(0.01) is False
        assert manager._task is not None
        assert not manager._task.done()
        release.set()
        await asyncio.wait_for(manager._task, 1)
        assert ctrl.snapshot()["in_flight"] == 1
        assert manager.snapshot()["worker_state"] == "failed"

    asyncio.run(run())


def test_worker_failure_retains_pending_capacity(tmp_path):
    """Keep the slot and token reservation when a confirmed release fails.

    Flow: Engine confirms abort → Slot release raises → Worker fails → Pending ownership and dispatch gate remain
    """
    async def run():
        """Raise during release and inspect the failed worker state.

        Flow: Slot acquired → Failing release proxy registered → Abort confirmed → Release raises → Pending capacity checked → Worker stop reports failure
        """
        class FailingRelease:
            """Keep the acquired slot when its release operation fails.

            Flow: Recovery requests release → Raise controlled error → Keep original slot acquired
            """
            async def __aexit__(self, *args):
                """Raise before the underlying slot can return capacity.

                Flow: Release requested → Raise RuntimeError → Original capacity remains held
                """
                raise RuntimeError("controlled release failure")

        engine, ctrl = FakeEngine(confirmed=True), controller()
        manager = CancellationRecovery(RecoveryPolicy(initial_delay_s=0.001),
                                      max_pending=2, telemetry_path=str(tmp_path / "requests.jsonl"))
        slot = ctrl.slot(token_cost=5)
        await slot.__aenter__()
        manager.start()
        manager.add(pending_handle(engine, "release failure"), FailingRelease(), reserved_tokens=5)
        await wait_for(lambda: manager.snapshot()["worker_state"] == "failed")
        snapshot = manager.snapshot()
        assert snapshot["pending"] == 1 and snapshot["retained_tokens"] == 5
        assert not manager.can_dispatch()
        assert ctrl.snapshot()["in_flight"] == 1
        assert ctrl.snapshot()["reserved_tokens_in_flight"] == 5
        assert await manager.stop(1) is False
        assert manager.snapshot()["worker_state"] == "failed"

    asyncio.run(run())
