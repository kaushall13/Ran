"""Admission control: bounds, priority, timeouts, rejection, no leaks."""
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
    async def go() -> None:
        ctrl = AdmissionController(ConcurrencyConfig(2, 4))
        async with ctrl.slot():
            assert ctrl.snapshot()["in_flight"] == 1
        assert ctrl.snapshot()["in_flight"] == 0
        assert ctrl.snapshot()["admitted_total"] == 1

    asyncio.run(go())


def test_async_queue_full_rejects_fast() -> None:
    async def go() -> None:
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
    async def go() -> None:
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        async with ctrl.slot() as fast:
            assert fast.queue_wait_ms == 0.0

            async def queued() -> float:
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
    async def go() -> list[int]:
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        order: list[int] = []

        async def worker(prio: int) -> None:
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
    async def go() -> None:
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        seen: list[str] = []

        async def waiter(name: str, timeout: float | None) -> None:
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
    async def _hold(ctrl: AdmissionController) -> None:
        async with ctrl.slot():
            await asyncio.sleep(60)

    async def go() -> None:
        ctrl = AdmissionController(ConcurrencyConfig(1, 8))
        release_holder = asyncio.Event()

        async def holder() -> None:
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
    async def go() -> int:
        ctrl = AdmissionController(ConcurrencyConfig(4, 64))
        peak = 0
        current = 0

        async def worker() -> None:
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
    ctrl = SyncAdmissionController(ConcurrencyConfig(1, 1))
    with ctrl.slot():
        done: list[str] = []

        def queued() -> None:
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
    ctrl = SyncAdmissionController(ConcurrencyConfig(1, 4))
    got: list[float] = []

    def queued() -> None:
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
    ctrl = SyncAdmissionController(ConcurrencyConfig(1, 8))
    order: list[int] = []

    def worker(prio: int) -> None:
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
    ctrl = SyncAdmissionController(ConcurrencyConfig(4, 64))
    peak = 0
    current = 0
    guard = threading.Lock()

    def worker() -> None:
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
