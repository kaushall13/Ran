"""Check admission cleanup at timeout and slot transfer boundaries.

Control task order to reproduce cancellation races without device work.

Flow: Controlled task order established → Admission boundary reached → Timeout or
cancellation triggered → Queue and capacity checked
"""
import asyncio

import pytest

from inference.concurrency import AdmissionController, ConcurrencyConfig, QueueTimeout
from inference.timeout import queue_budget_s


def test_timeout_withdraws_before_holder_release():
    """Remove an expired waiter while the holder remains active. Admit a replacement into the queue.

    Flow: Asynchronous test runs → Expired waiter removed → Replacement queued and cancelled →
    Queue and released capacity checked
    """
    async def run():
        """Hold capacity and inspect immediate waiter withdrawal.

        Flow: Only slot held → Waiter expires → Empty queue checked → Replacement queued →
        Replacement cancelled → Queue checked → Holder releases → Capacity checked
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 1))
        async with ctrl.slot():
            with pytest.raises(QueueTimeout):
                await ctrl.slot(timeout_s=0.001).__aenter__()
            assert ctrl.snapshot()["queued"] == 0
            pending = asyncio.create_task(ctrl._admit(1, 1))
            await asyncio.sleep(0)
            assert ctrl.snapshot()["queued"] == 1
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert ctrl.snapshot()["queued"] == 0
        assert ctrl.snapshot()["in_flight"] == 0
    asyncio.run(run())


def test_cancel_after_slot_transfer_returns_capacity():
    """Cancel a waiter after transfer but before task resumption. Check that capacity returns.

    Flow: Asynchronous test runs → Slot transferred → Receiver cancelled → Returned capacity
    checked
    """
    async def run():
        """Transfer the held slot and cancel its receiver before it resumes.

        Flow: Slot acquired → Receiver queued → Holder releases → Receiver cancelled before
        resumption → Cancellation checked → Capacity checked
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 1))
        await ctrl._admit(1, 1)
        pending = asyncio.create_task(ctrl._admit(1, 1))
        await asyncio.sleep(0)
        await ctrl._release()
        pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert ctrl.snapshot()["in_flight"] == 0
    asyncio.run(run())


def test_weighted_head_withdrawal_dispatches_fitting_successor():
    """Dispatch a fitting successor after cancellation removes a blocked head.

    Flow: Hold six tokens → Queue blocked head and fitting successor → Cancel head → Check successor owns capacity → Release all
    """
    async def run():
        """Keep the holder active while the ordered head is withdrawn.

        Flow: Reserve six tokens → Queue costs five and one → Cancel five-token head → Check one-token successor transfer → Release
        """
        ctrl = AdmissionController(ConcurrencyConfig(max_in_flight=3, max_queued=2,
                                                      max_tokens_in_flight=10))
        async with ctrl.slot(token_cost=6):
            head = ctrl.slot(priority=0, token_cost=5)
            successor = ctrl.slot(priority=1, token_cost=1)
            head_task = asyncio.create_task(head.__aenter__())
            successor_task = asyncio.create_task(successor.__aenter__())
            async with asyncio.timeout(1):
                while ctrl.snapshot()["queued"] != 2:
                    await asyncio.sleep(0)
            head_task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await head_task
            await asyncio.wait_for(successor_task, 1)
            snap = ctrl.snapshot()
            assert snap["in_flight"] == 2
            assert snap["reserved_tokens_in_flight"] == 7
            assert snap["queued"] == 0
            await successor.__aexit__(None, None, None)
        snap = ctrl.snapshot()
        assert snap["in_flight"] == snap["reserved_tokens_in_flight"] == 0

    asyncio.run(run())


def test_weighted_cancel_after_transfer_returns_exact_cost_once():
    """Return a transferred token cost once when its waiter is cancelled before resuming.

    Flow: Reserve three tokens → Queue four-token waiter → Transfer cost → Cancel waiter → Check zero ownership
    """
    async def run():
        """Cancel a weighted waiter immediately after the controller transfers ownership.

        Flow: Acquire three-token slot → Queue four-token slot → Release holder → Cancel waiter → Check both counters
        """
        ctrl = AdmissionController(ConcurrencyConfig(max_in_flight=1, max_queued=1,
                                                      max_tokens_in_flight=10))
        holder = ctrl.slot(token_cost=3)
        await holder.__aenter__()
        waiter = ctrl.slot(token_cost=4)
        waiting = asyncio.create_task(waiter.__aenter__())
        async with asyncio.timeout(1):
            while ctrl.snapshot()["queued"] != 1:
                await asyncio.sleep(0)
        transferred = ctrl._waiters[0][2].future
        transfer_snapshot = []

        def cancel_after_transfer(_):
            transfer_snapshot.append(ctrl.snapshot())
            waiting.cancel()

        transferred.add_done_callback(cancel_after_transfer)
        await holder.__aexit__(None, None, None)
        with pytest.raises(asyncio.CancelledError):
            await waiting
        assert transfer_snapshot[0]["in_flight"] == 1
        assert transfer_snapshot[0]["reserved_tokens_in_flight"] == 4
        assert transferred.done()
        assert not transferred.cancelled()
        assert transferred.exception() is None
        snap = ctrl.snapshot()
        assert snap["in_flight"] == 0
        assert snap["reserved_tokens_in_flight"] == 0
        assert snap["queued"] == 0

    asyncio.run(run())


def test_repeated_cancellation_during_waiter_cleanup():
    """Complete waiter removal despite a second cancellation while the admission lock is held.

    Flow: Asynchronous test runs → Waiter cleanup blocked → Cancellation repeated → Queue
    removal checked
    """
    async def run():
        """Block cleanup with the lock, cancel twice, and check the final queue state.

        Flow: Slot held → Waiter queued → Admission lock held → Waiter cancelled twice → Lock
        released → Cancellation and empty queue checked → Holder released
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 1))
        await ctrl._admit(1, 1)
        pending = asyncio.create_task(ctrl._admit(1, 1))
        await asyncio.sleep(0)
        await ctrl._lock.acquire()
        pending.cancel()
        await asyncio.sleep(0)
        pending.cancel()
        ctrl._lock.release()
        with pytest.raises(asyncio.CancelledError):
            await pending
        assert ctrl.snapshot()["queued"] == 0
        await ctrl._release()
    asyncio.run(run())


def test_expired_fast_path_and_queue_budget():
    """Reject an expired request even with free capacity. Cap queue time without resetting the total deadline.

    Flow: Asynchronous input checks run → Free-capacity expiry checked → Remaining deadline and
    queue cap compared
    """
    async def run():
        """Check free-capacity expiry and invalid priority rejection.

        Flow: Free controller created → Expired budget rejected → Invalid priority rejected → Unused
        capacity checked
        """
        ctrl = AdmissionController()
        with pytest.raises(QueueTimeout):
            await ctrl._admit(1, 0)
        with pytest.raises(ValueError):
            await ctrl._admit(True, 1)
        assert ctrl.snapshot()["in_flight"] == 0
    asyncio.run(run())
    assert queue_budget_s(10, 2, now=5) == 2
    assert queue_budget_s(10, 2, now=9) == 1


def test_equal_priority_keeps_arrival_order():
    """Preserve arrival order when several waiters have the same priority and clock value.

    Flow: Asynchronous test runs → Equal-priority waiters queued → Recorded arrival order
    checked
    """
    async def run():
        """Queue equal-priority workers behind one holder and inspect dispatch order.

        Flow: Fixed clock selected → Slot held → Equal-priority workers queued → Holder releases →
        Workers finish → Arrival order checked
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 3), clock=lambda: 10)
        order = []

        async def worker(identity):
            """Record the worker identity after it obtains admission.

            Flow: Worker waits for slot → Worker identity recorded → Slot released
            """
            async with ctrl.slot(priority=1):
                order.append(identity)

        async with ctrl.slot():
            tasks = [asyncio.create_task(worker(i)) for i in (7, 8, 9)]
            await asyncio.sleep(0)
        await asyncio.gather(*tasks)
        assert order == [7, 8, 9]
    asyncio.run(run())


def test_repeated_cancellation_during_slot_release():
    """Finish slot release through repeated cancellation while the admission lock blocks cleanup.

    Flow: Asynchronous test runs → Release blocked → Cancellation repeated → Returned capacity
    checked
    """
    async def run():
        """Block release, cancel its task twice, and inspect returned capacity.

        Flow: Slot acquired → Admission lock held → Release task started → Release cancelled twice →
        Lock released → Cancellation and returned capacity checked
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 1))
        slot = ctrl.slot()
        await slot.__aenter__()
        await ctrl._lock.acquire()
        release = asyncio.create_task(slot.__aexit__(None, None, None))
        await asyncio.sleep(0)
        release.cancel()
        await asyncio.sleep(0)
        release.cancel()
        ctrl._lock.release()
        with pytest.raises(asyncio.CancelledError):
            await release
        assert ctrl.snapshot()["in_flight"] == 0
    asyncio.run(run())


def test_queue_override_does_not_extend_wait_cap():
    """Limit a caller wait override to the configured queue budget.

    Flow: Asynchronous test runs → Long caller override supplied → Configured queue cap checked
    """
    async def run():
        """Hold the only slot and require queue expiry within the service cap.

        Flow: Short queue cap configured → Slot held → Longer wait requested → QueueTimeout checked
        → Empty queue checked → Holder releases
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 1, max_queue_wait_s=0.001))
        async with ctrl.slot():
            with pytest.raises(QueueTimeout):
                await asyncio.wait_for(ctrl._admit(1, 10), timeout=0.1)
            assert ctrl.snapshot()["queued"] == 0
    asyncio.run(run())
