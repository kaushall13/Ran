"""Check request capacity, token capacity, ordering, and capacity ownership.

Equal-priority requests use first in, first out order.
Controlled tasks retain capacity until each test permits release.

Flow: Set limits → Hold capacity → Submit waiters → Check ordering and bounds → Release → Check idle state
"""
import asyncio
import threading
import time

import pytest

from inference.concurrency import (
    AdmissionController,
    AdmissionOutcome,
    AdmissionRejected,
    ConcurrencyConfig,
    QueueTimeout,
    SyncAdmissionController,
)


def test_config_validation() -> None:
    """Reject invalid limits and read valid limits from a mapping.

    Flow: Invalid values supplied → Errors checked → Valid mapping converted → Limits checked
    """
    with pytest.raises(ValueError):
        ConcurrencyConfig(max_in_flight=0)
    with pytest.raises(ValueError):
        ConcurrencyConfig(max_queued=-1)
    with pytest.raises(ValueError):
        ConcurrencyConfig(retry_after_s=-1)
    cfg = ConcurrencyConfig.from_dict(
        {"max_in_flight": 2, "max_queued": 3, "retry_after_s": 2.5}
    )
    assert (cfg.max_in_flight, cfg.max_queued, cfg.retry_after_s) == (2, 3, 2.5)


def test_async_admit_and_release() -> None:
    """Check immediate asynchronous admission and release.

    Flow: Controller created → Slot acquired → Counters checked → Slot released
    """
    async def go() -> None:
        """Acquire one slot and check its counters.

        Flow: Slot entered → Active count checked → Slot exited → Final count checked
        """
        ctrl = AdmissionController(ConcurrencyConfig(2, 4))
        async with ctrl.slot():
            assert ctrl.snapshot()["in_flight"] == 1
        assert ctrl.snapshot()["in_flight"] == 0
        assert ctrl.snapshot()["admitted_total"] == 1

    asyncio.run(go())


def test_async_queue_full_rejects_fast() -> None:
    """Reject work when the asynchronous waiter queue is full.

    Flow: Queue capacity set to zero → Holder acquired → Second request rejected → Counter checked
    """
    async def go() -> None:
        """Hold one slot while checking the rejection result.

        Flow: Slot held → New slot requested → Queue-full error checked → Holder released
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 0, retry_after_s=2.5))
        async with ctrl.slot():
            with pytest.raises(AdmissionRejected) as ei:
                async with ctrl.slot():
                    pass
            assert ei.value.reason == AdmissionOutcome.REJECTED_QUEUE_FULL
            assert ei.value.reason == "queue_full"  # str-enum: log directly
            assert ei.value.retry_after_s == 2.5
        snap = ctrl.snapshot()
        assert snap["rejected_total"] == 1 and snap["retry_after_s"] == 2.5

    asyncio.run(go())


def test_async_queue_wait_and_timeout_reasons() -> None:
    """Record a queued wait and report an expired queue budget.

    Flow: Request queued → Slot released → Wait recorded → Short wait expires → Timeout checked
    """
    async def go() -> None:
        """Exercise wait recording and timeout handling.

        Flow: Queue one request → Release holder → Read wait data → Expire another waiter
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        async with ctrl.slot() as fast:
            assert fast.queue_wait_ms == 0.0

            async def queued() -> float:
                """Wait for admission and return the measured wait.

                Flow: Queue for a slot → Acquire slot → Hold briefly → Return wait duration
                """
                async with ctrl.slot(timeout_s=5) as s:
                    await asyncio.sleep(0.05)  # hold slot briefly once admitted
                    return s.queue_wait_ms

            t = asyncio.create_task(queued())
            await asyncio.sleep(0.05)  # let it queue
            # queued waiter is now waiting; release happens at block exit
        wait_ms = await t
        assert wait_ms > 0.0
        snap = ctrl.snapshot()
        assert snap["queue_wait_ms"]["count"] == 2  # fast path + queued
        assert snap["queue_wait_ms"]["max_ms"] >= wait_ms
        assert snap["queue_wait_ms"]["mean_ms"] > 0.0

        async with ctrl.slot():  # hold the only slot
            with pytest.raises(QueueTimeout) as ei:
                async with ctrl.slot(timeout_s=0.01):
                    pass
            assert ei.value.reason == AdmissionOutcome.TIMED_OUT
            assert ei.value.reason == "queue_timeout"

    asyncio.run(go())


def test_async_priority_order() -> None:
    """Admit asynchronous waiters by priority.

    Flow: Hold slot → Queue priorities → Release slot → Check admission order
    """
    async def go() -> list[int]:
        """Queue three priorities and collect their admission order.

        Flow: Create holder → Queue three workers → Release holder → Return order
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        order: list[int] = []

        async def worker(prio: int) -> None:
            """Acquire one slot and record its priority.

            Flow: Wait for slot → Acquire → Append priority → Release
            """
            async with ctrl.slot(priority=prio):
                order.append(prio)

        async with ctrl.slot():  # hold the only slot
            tasks = [asyncio.create_task(worker(p)) for p in (2, 0, 1)]
            await asyncio.sleep(0.1)  # all three queued
            assert ctrl.snapshot()["queued"] == 3
        await asyncio.gather(*tasks)
        return order

    assert asyncio.run(go()) == [0, 1, 2]


def test_async_queue_timeout_and_drop_expired() -> None:
    """Remove an expired waiter before admitting its successor.

    Flow: Hold slot → Expire first waiter → Queue second waiter → Release → Check outcomes
    """
    async def go() -> None:
        """Queue one expiring waiter and one valid waiter.

        Flow: Start holder → Queue requests → Release holder → Check wait results and counters
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        seen: list[str] = []

        async def waiter(name: str, timeout: float | None) -> None:
            """Record admission or timeout for one named waiter.

            Flow: Request slot → Record admission or timeout → Return
            """
            try:
                async with ctrl.slot(timeout_s=timeout):
                    seen.append(name)
            except QueueTimeout:
                seen.append(name + ":timeout")

        async with ctrl.slot():  # hold the only slot
            t1 = asyncio.create_task(waiter("slow", 0.05))
            await asyncio.sleep(0.15)  # slow expires while queued
            t2 = asyncio.create_task(waiter("fast", None))
            await asyncio.sleep(0.05)
        await asyncio.gather(t1, t2)
        assert seen == ["slow:timeout", "fast"]
        snap = ctrl.snapshot()
        assert snap["timed_out_total"] == 1 and snap["queued"] == 0

    asyncio.run(go())


def test_async_cancelled_waiter_leaks_nothing() -> None:
    """Remove a cancelled asynchronous waiter without leaking capacity.

    Flow: Hold slot → Queue and cancel waiter → Release holder → Reuse slot → Check idle state
    """
    async def _hold(ctrl: AdmissionController) -> None:
        """Hold one slot until the test cancels the task.

        Flow: Acquire slot → Wait for cancellation → Release slot
        """
        async with ctrl.slot():
            await asyncio.sleep(60)

    async def go() -> None:
        """Cancel a queued task and prove another request can acquire capacity.

        Flow: Start holder → Queue task → Cancel task → Release holder → Check capacity reuse
        """
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        release_holder = asyncio.Event()

        async def holder() -> None:
            """Hold the only slot until the event is set.

            Flow: Acquire slot → Wait for release event → Return slot
            """
            async with ctrl.slot():
                await release_holder.wait()

        h = asyncio.create_task(holder())
        await asyncio.sleep(0.05)
        t1 = asyncio.create_task(_hold(ctrl))  # queues behind holder
        await asyncio.sleep(0.05)
        assert ctrl.snapshot()["queued"] == 1
        t1.cancel()  # client disconnect while queued
        try:
            await t1
        except asyncio.CancelledError:
            pass
        release_holder.set()  # free the only slot
        await h
        async with ctrl.slot():  # slot must be acquirable, nothing leaked
            pass
        snap = ctrl.snapshot()
        assert snap["in_flight"] == 0 and snap["queued"] == 0
        assert snap["cancelled_total"] == 1

    asyncio.run(go())


def test_async_never_exceeds_max_in_flight() -> None:
    """Keep asynchronous active work within the configured request limit.

    Flow: Start many workers → Measure active count → Compare peak with limit
    """
    async def go() -> int:
        """Run workers and return their maximum simultaneous count.

        Flow: Create workers → Update active and peak counts → Return peak
        """
        ctrl = AdmissionController(ConcurrencyConfig(4, 64))
        peak = 0
        current = 0

        async def worker() -> None:
            """Hold a slot briefly and update active-count evidence.

            Flow: Acquire slot → Increase active count → Wait → Decrease active count
            """
            nonlocal peak, current
            async with ctrl.slot():
                current += 1
                peak = max(peak, current)
                await asyncio.sleep(0.01)
                current -= 1

        await asyncio.gather(*[worker() for _ in range(50)])
        return peak

    assert asyncio.run(go()) == 4


def test_sync_admit_queue_reject_timeout() -> None:
    """Check synchronous admission, one waiter, and queue-full rejection.

    Flow: Hold slot → Start waiter → Reject excess waiter → Release → Check counters
    """
    ctrl = SyncAdmissionController(ConcurrencyConfig(1, 1))
    with ctrl.slot():
        done: list[str] = []

        def queued() -> None:
            """Wait for a slot and record successful admission.

            Flow: Enter slot context → Append completion marker → Release
            """
            with ctrl.slot(timeout_s=5):
                done.append("q")

        t = threading.Thread(target=queued)
        t.start()
        time.sleep(0.1)
        with pytest.raises(AdmissionRejected):  # queue full (max_queued=1)
            with ctrl.slot(timeout_s=0.01):
                pass
    t.join(timeout=5)
    assert done == ["q"]
    snap = ctrl.snapshot()
    assert snap["rejected_total"] == 1 and snap["queued"] == 0


def test_sync_timeout_releases_nothing() -> None:
    """Check synchronous timeout accounting and slot cleanup.

    Flow: Acquire slot → Expire another request → Check wait data → Release holder
    """
    ctrl = SyncAdmissionController(ConcurrencyConfig(1, 4))
    with ctrl.slot() as fast:
        assert fast.queue_wait_ms == 0.0
        with pytest.raises(QueueTimeout) as ei:
            with ctrl.slot(timeout_s=0.05):
                pass
        assert ei.value.reason == "queue_timeout"
        assert ctrl.snapshot()["timed_out_total"] == 1
        snap = ctrl.snapshot()
        assert snap["queue_wait_ms"]["count"] == 1  # fast path only
    assert ctrl.snapshot()["in_flight"] == 0


def test_sync_queued_wait_is_recorded() -> None:
    """Record the wait time for one synchronous waiter.

    Flow: Hold slot → Start waiter → Release slot → Check measured wait
    """
    ctrl = SyncAdmissionController(ConcurrencyConfig(1, 4))
    got: list[float] = []

    def queued() -> None:
        """Acquire the released slot and store its wait duration.

        Flow: Wait for slot → Hold briefly → Append wait duration → Release
        """
        with ctrl.slot(timeout_s=5) as s:
            time.sleep(0.05)
            got.append(s.queue_wait_ms)

    with ctrl.slot():
        t = threading.Thread(target=queued)
        t.start()
        time.sleep(0.05)
    t.join(timeout=5)
    assert len(got) == 1 and got[0] > 0.0
    snap = ctrl.snapshot()
    assert snap["queue_wait_ms"]["count"] == 2
    assert snap["queue_wait_ms"]["max_ms"] >= got[0]


def test_sync_priority_order() -> None:
    """Admit synchronous waiters by priority.

    Flow: Hold slot → Start prioritized threads → Release slot → Check admission order
    """
    ctrl = SyncAdmissionController(ConcurrencyConfig(1, 8))
    order: list[int] = []

    def worker(prio: int) -> None:
        """Acquire one slot and record its priority.

        Flow: Wait for slot → Acquire → Append priority → Release
        """
        with ctrl.slot(priority=prio):
            order.append(prio)

    with ctrl.slot():
        threads = [threading.Thread(target=worker, args=(p,)) for p in (2, 0, 1)]
        for t in threads:
            t.start()
        time.sleep(0.2)
    for t in threads:
        t.join(timeout=5)
    assert order == [0, 1, 2]


def test_sync_never_exceeds_max_in_flight() -> None:
    """Keep synchronous active work within the configured request limit.

    Flow: Start worker threads → Measure active count → Compare peak with limit
    """
    ctrl = SyncAdmissionController(ConcurrencyConfig(4, 64))
    peak = 0
    current = 0
    guard = threading.Lock()

    def worker() -> None:
        """Hold one slot and update the guarded active count.

        Flow: Acquire slot → Increase active count → Wait → Decrease active count → Release
        """
        nonlocal peak, current
        with ctrl.slot():
            with guard:
                current += 1
                peak = max(peak, current)
            time.sleep(0.01)
            with guard:
                current -= 1

    threads = [threading.Thread(target=worker) for _ in range(40)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=30)
    assert peak == 4
    assert ctrl.snapshot()["in_flight"] == 0


async def _wait_for_queue(ctrl: AdmissionController, count: int) -> None:
    """Wait for the specified queue depth within one second.

    Flow: Read queue depth → Yield until depth matches → Return or report expiry
    """
    async with asyncio.timeout(1):
        while ctrl.snapshot()["queued"] != count:
            await asyncio.sleep(0)


def test_weighted_capacity_limits() -> None:
    """Check exact token fit and independent request or token pressure.

    Flow: Reserve capacity → Submit one waiter → Check both limits → Release → Check idle counters
    """
    async def go() -> None:
        """Exercise each capacity limit through public slot contexts.

        Flow: Select limits → Acquire holder → Queue successor → Return holder → Check final state
        """
        for maximum, budget, held_cost, next_cost in ((2, 10, 6, 4), (1, 10, 2, 2), (2, 10, 7, 4)):
            ctrl = AdmissionController(
                ConcurrencyConfig(max_in_flight=maximum, max_tokens_in_flight=budget)
            )
            fits = held_cost + next_cost <= budget and maximum > 1
            async with ctrl.slot(token_cost=held_cost):
                successor = asyncio.create_task(ctrl.slot(token_cost=next_cost).__aenter__())
                if fits:
                    admitted = await asyncio.wait_for(asyncio.shield(successor), 1)
                    snap = ctrl.snapshot()
                    assert snap["in_flight"] == 2
                    assert snap["reserved_tokens_in_flight"] == budget
                    assert snap["peak_reserved_tokens"] == budget
                    await admitted.__aexit__(None, None, None)
                else:
                    await _wait_for_queue(ctrl, 1)
                    snap = ctrl.snapshot()
                    assert snap["in_flight"] == 1
                    assert snap["reserved_tokens_in_flight"] == held_cost
                    assert snap["token_head_blocked"] is (maximum > 1)
            if not fits:
                admitted = await asyncio.wait_for(asyncio.shield(successor), 1)
                await admitted.__aexit__(None, None, None)
            snap = ctrl.snapshot()
            assert snap["in_flight"] == snap["queued"] == snap["reserved_tokens_in_flight"] == 0
            assert snap["token_head_blocked"] is False

    asyncio.run(go())


@pytest.mark.parametrize("cost", [None, True, 0, -1, 1.5, 11])
def test_weighted_cost_rejects_invalid_values(cost: object) -> None:
    """Reject invalid or individually excessive reservations before queue insertion.

    Flow: Set token limit → Submit invalid cost → Check error → Check empty ownership
    """
    async def go() -> None:
        """Submit one invalid cost without acquiring active capacity.

        Flow: Create controller → Enter invalid context → Read unchanged counters
        """
        ctrl = AdmissionController(ConcurrencyConfig(max_tokens_in_flight=10))
        with pytest.raises(ValueError):
            async with ctrl.slot(token_cost=cost):
                pytest.fail("invalid token cost acquired capacity")
        snap = ctrl.snapshot()
        assert snap["in_flight"] == snap["queued"] == snap["reserved_tokens_in_flight"] == 0

    asyncio.run(go())


@pytest.mark.parametrize("budget", [True, False, 0, -1, 1.5])
def test_weighted_config_rejects_invalid_budget(budget: object) -> None:
    """Reject token budgets that are not positive integers.

    Flow: Supply invalid budget → Construct configuration → Check ValueError
    """
    with pytest.raises(ValueError):
        ConcurrencyConfig(max_tokens_in_flight=budget)


def test_weighted_queue_order() -> None:
    """Preserve priority and equal-priority order during token head blocking.

    Flow: Hold tokens → Queue ordered requests → Check blocked head → Release → Check dispatch order
    """
    async def go() -> None:
        """Keep smaller successors queued behind the first higher-priority waiter.

        Flow: Reserve six tokens → Queue costs five and one → Return reservation → Collect dispatch order
        """
        ctrl = AdmissionController(ConcurrencyConfig(max_in_flight=4, max_tokens_in_flight=10))
        order: list[str] = []

        async def worker(name: str, priority: int, cost: int) -> None:
            """Record admission order for one weighted request.

            Flow: Queue weighted request → Acquire capacity → Record name → Release capacity
            """
            async with ctrl.slot(priority=priority, token_cost=cost):
                order.append(name)

        async with ctrl.slot(token_cost=6):
            tasks = [asyncio.create_task(worker("low", 2, 5))]
            await _wait_for_queue(ctrl, 1)
            tasks.append(asyncio.create_task(worker("head", 0, 5)))
            await _wait_for_queue(ctrl, 2)
            tasks.append(asyncio.create_task(worker("first", 1, 1)))
            await _wait_for_queue(ctrl, 3)
            tasks.append(asyncio.create_task(worker("second", 1, 1)))
            await _wait_for_queue(ctrl, 4)
            assert order == []
            assert ctrl.snapshot()["token_head_blocked"] is True
            assert ctrl.snapshot()["reserved_tokens_in_flight"] == 6
        await asyncio.wait_for(asyncio.gather(*tasks), 1)
        assert order == ["head", "first", "second", "low"]
        assert ctrl.snapshot()["reserved_tokens_in_flight"] == 0

    asyncio.run(go())


def test_higher_priority_arrival_dispatches_when_it_fits() -> None:
    """Admit a fitting higher-priority arrival before an existing holder releases.

    Flow: Hold tokens → Queue blocked low priority → Submit fitting high priority → Check immediate admission
    """
    async def go() -> None:
        """Use admission events to distinguish immediate dispatch from holder release.

        Flow: Acquire six tokens → Queue five-token request → Admit four-token request → Release all capacity
        """
        ctrl = AdmissionController(ConcurrencyConfig(max_in_flight=3, max_tokens_in_flight=10))
        low = ctrl.slot(priority=2, token_cost=5)
        async with ctrl.slot(token_cost=6):
            low_task = asyncio.create_task(low.__aenter__())
            await _wait_for_queue(ctrl, 1)
            async with asyncio.timeout(1):
                async with ctrl.slot(priority=0, token_cost=4):
                    snap = ctrl.snapshot()
                    assert snap["in_flight"] == 2
                    assert snap["reserved_tokens_in_flight"] == 10
                    assert snap["queued"] == 1
                    assert not low_task.done()
        await asyncio.wait_for(low_task, 1)
        await low.__aexit__(None, None, None)
        assert ctrl.snapshot()["reserved_tokens_in_flight"] == 0

    asyncio.run(go())


def test_weighted_release_dispatches_multiple_waiters() -> None:
    """Transfer released tokens to several fitting waiters before they release again.

    Flow: Reserve full budget → Queue three waiters → Release once → Check three active owners → Finish
    """
    async def go() -> None:
        """Retain admitted waiters with one event to expose simultaneous ownership.

        Flow: Hold ten tokens → Queue three two-token requests → Release holder → Check peak → Return tokens
        """
        ctrl = AdmissionController(ConcurrencyConfig(max_in_flight=4, max_tokens_in_flight=10))
        release = asyncio.Event()

        async def worker() -> None:
            """Retain a two-token reservation until the test permits completion.

            Flow: Acquire two tokens → Wait for completion signal → Return reservation
            """
            async with ctrl.slot(token_cost=2):
                await release.wait()

        async with ctrl.slot(token_cost=10):
            tasks = [asyncio.create_task(worker()) for _ in range(3)]
            await _wait_for_queue(ctrl, 3)
        try:
            await _wait_for_queue(ctrl, 0)
            snap = ctrl.snapshot()
            assert snap["in_flight"] == 3
            assert snap["reserved_tokens_in_flight"] == 6
            assert snap["peak_reserved_tokens"] == 10
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(*tasks), 1)
        assert ctrl.snapshot()["reserved_tokens_in_flight"] == 0

    asyncio.run(go())


def test_count_only_compatibility() -> None:
    """Preserve positional limits and direct count-only slot calls.

    Flow: Construct old configuration → Enter asynchronous and synchronous slots → Check normal release
    """
    cfg = ConcurrencyConfig(2, 3, 4.0, 5.0, 6)
    assert cfg.max_tokens_in_flight is None
    assert (cfg.max_in_flight, cfg.max_queued, cfg.max_intake) == (2, 3, 6)
    weighted = ConcurrencyConfig.from_dict({"max_tokens_in_flight": 10})
    assert weighted.max_tokens_in_flight == 10

    async def go() -> None:
        """Acquire a legacy asynchronous slot without a token cost.

        Flow: Create count-only controller → Acquire slot → Check zero token reservation → Release
        """
        ctrl = AdmissionController(cfg)
        async with ctrl.slot():
            assert ctrl.snapshot()["in_flight"] == 1
            assert ctrl.snapshot()["reserved_tokens_in_flight"] == 0
        assert ctrl.snapshot()["in_flight"] == 0

    asyncio.run(go())
    ctrl = SyncAdmissionController(cfg)
    with ctrl.slot():
        assert ctrl.snapshot()["in_flight"] == 1
    assert ctrl.snapshot()["in_flight"] == 0


def test_sync_rejects_token_budget() -> None:
    """Reject an enabled token budget on the synchronous controller.

    Flow: Set token budget → Construct synchronous controller → Check explicit rejection
    """
    with pytest.raises(ValueError):
        SyncAdmissionController(ConcurrencyConfig(max_tokens_in_flight=10))


def test_weighted_slot_rejects_duplicate_ownership() -> None:
    """Reject repeated context entry and exit without changing another owner's reservation.

    Flow: Enter context → Reject nested entry → Release once → Reject duplicate exit → Check other owner
    """
    async def go() -> None:
        """Use two owners to detect accidental release of another reservation.

        Flow: Reserve three and four tokens → Check duplicate operations → Return each original reservation once
        """
        ctrl = AdmissionController(ConcurrencyConfig(max_in_flight=3, max_tokens_in_flight=10))
        slot = ctrl.slot(token_cost=3)
        await slot.__aenter__()
        async with ctrl.slot(token_cost=4):
            with pytest.raises(RuntimeError):
                await slot.__aenter__()
            assert ctrl.snapshot()["reserved_tokens_in_flight"] == 7
            assert ctrl.snapshot()["in_flight"] == 2
            await slot.__aexit__(None, None, None)
            with pytest.raises(RuntimeError):
                await slot.__aexit__(None, None, None)
            assert ctrl.snapshot()["reserved_tokens_in_flight"] == 4
            assert ctrl.snapshot()["in_flight"] == 1
        assert ctrl.snapshot()["reserved_tokens_in_flight"] == 0

    asyncio.run(go())
