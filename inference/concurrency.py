"""Limit active engine calls, queued waiters, and request intake.

Equal-priority waiters keep arrival order.
The asynchronous controller uses tasks and futures.
The synchronous controller uses threads and a condition.
The service holds a slot until engine work or confirmed cleanup finishes.
GPU means graphics processing unit.

Flow: Request arrives → Check intake capacity → Read and validate body → Check priority and wait budget →
Admit or queue → Caller completes work or cleanup → Release intake and engine capacity
If admission fails: Reject, expire, or cancel waiter → Remove waiter → Report outcome
"""
from __future__ import annotations

import asyncio
import heapq
import itertools
import math
import threading
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any


class AdmissionOutcome(str, Enum):
    """Define the outcomes used in admission records.

    Flow: Admission or execution ends → Select defined outcome value → Caller reads value for an
    error or record
    """

    ADMITTED = "admitted"
    REJECTED_QUEUE_FULL = "queue_full"
    TIMED_OUT = "queue_timeout"
    EXECUTION_TIMEOUT = "execution_timeout"
    CANCELLED = "cancelled"


class AdmissionRejected(Exception):
    """Report a full admission queue with a retry delay.

    Flow: Queue reaches capacity → Caller creates exception with retry delay → Caller raises
    exception → Service reports rejection
    """

    def __init__(
        self,
        message: str = "server busy",
        retry_after_s: float = 1.0,
        reason: AdmissionOutcome = AdmissionOutcome.REJECTED_QUEUE_FULL,
    ):
        """Store the rejection reason and permitted retry delay.

        Flow: Message and retry data received → Initialize exception message → Store retry delay →
        Store rejection reason
        """
        super().__init__(message)
        self.retry_after_s = retry_after_s
        self.reason = reason


class QueueTimeout(Exception):
    """Report an expired admission wait budget.

    Flow: Queue budget expires → Caller creates exception → Caller raises exception → Service
    reports queue expiry
    """

    def __init__(
        self,
        message: str = "queue wait exceeded deadline",
        reason: AdmissionOutcome = AdmissionOutcome.TIMED_OUT,
    ):
        """Store the queue expiry reason.

        Flow: Message and reason received → Initialize exception message → Store queue expiry reason
        """
        super().__init__(message)
        self.reason = reason


@dataclass
class ConcurrencyConfig:
    """Store intake and admission limits for one backend.

    Flow: Limits supplied or defaulted → Store fields → __post_init__ checks values →
    Configuration available
    """

    max_in_flight: int = 8
    max_queued: int = 64
    max_queue_wait_s: float = 30.0
    retry_after_s: float = 1.0
    max_intake: int = 16

    def __post_init__(self) -> None:
        """Reject invalid capacity values and nonfinite wait limits.

        Flow: Limits received → Check integer capacities → Check intake against active limit → Check finite wait limit → Check retry delay → Accept limits
        If a limit fails: Limit check → Raise ValueError
        """
        if type(self.max_in_flight) is not int or self.max_in_flight < 1:
            raise ValueError("max_in_flight must be >= 1")
        if type(self.max_queued) is not int or self.max_queued < 0:
            raise ValueError("max_queued must be >= 0")
        if type(self.max_intake) is not int or self.max_intake < self.max_in_flight:
            raise ValueError("max_intake must be an integer at least max_in_flight")
        if not math.isfinite(self.max_queue_wait_s) or self.max_queue_wait_s <= 0:
            raise ValueError("max_queue_wait_s must be > 0")
        if not math.isfinite(self.retry_after_s) or self.retry_after_s < 0:
            raise ValueError("retry_after_s must be >= 0")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConcurrencyConfig":
        """Read admission limits from a mapping. Reject fractional capacity values.

        Flow: Mapping received → Read capacities and intake limit → Convert durations → Create configuration → Run field checks → Return configuration
        """
        return cls(
            max_in_flight=d.get("max_in_flight", 8),
            max_queued=d.get("max_queued", 64),
            max_queue_wait_s=float(d.get("max_queue_wait_s", 30.0)),
            retry_after_s=float(d.get("retry_after_s", 1.0)),
            max_intake=d.get("max_intake", 16),
        )


class _Stats:
    """Store admission counters and measured wait statistics.

    Flow: Controller created → Initialize counters → Record admission outcomes and waits →
    Return wait summary
    """
    __slots__ = (
        "admitted",
        "rejected",
        "timed_out",
        "cancelled",
        "max_queue_depth",
        "wait_count",
        "wait_sum_ms",
        "wait_max_ms",
    )

    def __init__(self) -> None:
        """Set all admission counters to zero.

        Flow: Statistics object created → Set outcome counters to zero → Set queue and wait counters
        to zero
        """
        self.admitted = 0
        self.rejected = 0
        self.timed_out = 0
        self.cancelled = 0
        self.max_queue_depth = 0
        self.wait_count = 0
        self.wait_sum_ms = 0.0
        self.wait_max_ms = 0.0

    def record_wait(self, wait_ms: float) -> None:
        """Add a measured wait to the count, sum, and maximum.

        Flow: Wait duration received → Increase sample count → Add duration to sum → Update maximum
        when larger
        """
        self.wait_count += 1
        self.wait_sum_ms += wait_ms
        if wait_ms > self.wait_max_ms:
            self.wait_max_ms = wait_ms

    def wait_summary(self) -> dict[str, Any]:
        """Return the wait count, mean, and maximum.

        Flow: Counters read → Calculate mean when samples exist → Return count, mean, and maximum
        """
        mean_ms = self.wait_sum_ms / self.wait_count if self.wait_count else 0.0
        return {"count": self.wait_count, "mean_ms": mean_ms, "max_ms": self.wait_max_ms}


class AdmissionController:
    """Control admission within one asynchronous event loop.

    Flow: Initialize event loop and intake state → Bound request intake → Caller enters slot → Admit or queue → Release or transfer slot
    If caller cancels while waiting: Remove waiter → Return transferred capacity when necessary
    """

    def __init__(
        self,
        config: ConcurrencyConfig | None = None,
        *,
        clock: Any = time.monotonic,
    ) -> None:
        """Create bounded admission state for the selected event loop.

        Flow: Configuration and clock received → Create lock → Set active count → Create priority
        queue and arrival counter → Initialize statistics
        """
        self.config = config or ConcurrencyConfig()
        self._clock = clock
        self._lock = asyncio.Lock()
        self._intake_in_flight = 0
        self._intake_rejected = 0
        self._in_flight = 0
        self._waiters: list = []  # Store priority, arrival order, deadline, signal, and arrival time.
        self._seq = itertools.count()
        self._stats = _Stats()

    def try_intake(self) -> bool:
        """Acquire one intake permit without waiting.

        Run this method on the service event loop. It does not yield control.

        Flow: Intake requested → Check current count → Increment or reject → Return result
        """

        if self._intake_in_flight >= self.config.max_intake:
            self._intake_rejected += 1
            return False
        self._intake_in_flight += 1
        return True

    def release_intake(self) -> None:
        """Release one owned intake permit.

        Run this method on the service event loop. It does not yield control.

        Flow: Intake owner finishes → Check ownership → Decrement intake count
        If no intake permit exists: Raise RuntimeError
        """

        if self._intake_in_flight <= 0:
            raise RuntimeError("intake permit released without ownership")
        self._intake_in_flight -= 1

    def slot(self, priority: int = 1, timeout_s: float | None = None):
        """Return an asynchronous slot context for one engine call.

        Flow: Priority and wait budget received → Create _AsyncSlot → Return context without
        acquiring capacity
        """
        return _AsyncSlot(self, priority, timeout_s)

    async def _admit(self, priority: int, timeout_s: float | None) -> float:
        """Acquire a slot or wait in the bounded priority queue.

        Flow: Check wait budget → Acquire lock → Admit immediately or check queue capacity → Queue
        future → Wait for transfer → Return wait duration
        If budget has expired: Count timeout → Raise QueueTimeout
        If queue is full: Count rejection → Raise AdmissionRejected
        If wait expires or caller cancels: Withdraw waiter through protected cleanup → Raise
        applicable error
        """
        wait_s = _wait_budget(self.config, priority, timeout_s)
        async with self._lock:
            if wait_s <= 0:
                self._stats.timed_out += 1
                raise QueueTimeout("deadline passed before admission")
            if self._in_flight < self.config.max_in_flight and not self._waiters:
                self._in_flight += 1
                self._stats.admitted += 1
                self._stats.record_wait(0.0)
                return 0.0
            if len(self._waiters) >= self.config.max_queued:
                self._stats.rejected += 1
                raise AdmissionRejected(
                    f"queue full ({self.config.max_queued})",
                    retry_after_s=self.config.retry_after_s,
                )
            loop = asyncio.get_running_loop()
            fut: asyncio.Future = loop.create_future()
            enqueued_at = self._clock()
            deadline = enqueued_at + wait_s
            heapq.heappush(self._waiters, (priority, next(self._seq), deadline, fut, enqueued_at))
            depth = len(self._waiters)
            if depth > self._stats.max_queue_depth:
                self._stats.max_queue_depth = depth
        try:
            return await asyncio.wait_for(asyncio.shield(fut), wait_s)
        except TimeoutError:
            await finish_cleanup(self._withdraw(fut, "timeout"))
            raise QueueTimeout(f"waited {wait_s:.1f}s for a GPU slot") from None
        except asyncio.CancelledError:
            await finish_cleanup(self._withdraw(fut, "cancelled"))
            raise

    async def _withdraw(self, fut: asyncio.Future, outcome: str) -> None:
        """Remove a failed waiter under the lock. Return a slot transferred before cancellation.

        Flow: Failed future received → Acquire lock → Remove queue entry → Check transferred
        ownership → Cancel pending future → Count outcome
        If ownership transferred: _release_locked() → Return capacity to the controller
        """
        async with self._lock:
            self._waiters = [item for item in self._waiters if item[3] is not fut]
            heapq.heapify(self._waiters)
            transferred = fut.done() and not fut.cancelled() and fut.exception() is None
            if not fut.done():
                fut.cancel()
            if outcome == "cancelled":
                self._stats.cancelled += 1
            elif not (fut.done() and not fut.cancelled() and fut.exception() is not None):
                self._stats.timed_out += 1
            if transferred:
                self._release_locked()

    async def _release(self) -> None:
        """Release one slot. Assign it to the next valid waiter.

        Flow: Release requested → Acquire admission lock → Call _release_locked() → Leave lock
        """
        async with self._lock:
            self._release_locked()

    def _release_locked(self) -> None:
        """Transfer one slot to a live waiter. The caller must hold the admission lock.

        Flow: Caller holds lock → Check active ownership → Decrease active count → Skip completed or
        expired waiters → Assign next live waiter → Signal wait duration
        If no active slot exists: Ownership check → Raise RuntimeError
        If no live waiter remains: Queue scan → Keep returned capacity free
        """
        if self._in_flight <= 0:
            raise RuntimeError("slot released without admission")
        self._in_flight -= 1
        now = self._clock()
        while self._waiters:
            _, _, deadline, fut, enqueued_at = heapq.heappop(self._waiters)
            if fut.done():
                continue
            if deadline <= now:
                fut.set_exception(QueueTimeout("deadline passed before dispatch"))
                self._stats.timed_out += 1
                continue
            wait_ms = max(0.0, now - enqueued_at) * 1000.0
            self._in_flight += 1
            self._stats.admitted += 1
            self._stats.record_wait(wait_ms)
            fut.set_result(wait_ms)
            return

    def snapshot(self) -> dict[str, Any]:
        """Return capacity counts and admission statistics.

        Flow: Controller state read → Read capacity and outcome counters → Build wait summary →
        Return state mapping
        """
        return {
            "intake_in_flight": self._intake_in_flight,
            "intake_rejected_total": self._intake_rejected,
            "max_intake": self.config.max_intake,
            "in_flight": self._in_flight,
            "queued": len(self._waiters),
            "admitted_total": self._stats.admitted,
            "rejected_total": self._stats.rejected,
            "timed_out_total": self._stats.timed_out,
            "cancelled_total": self._stats.cancelled,
            "queue_wait_ms": self._stats.wait_summary(),
            "max_queue_depth": self._stats.max_queue_depth,
            "max_in_flight": self.config.max_in_flight,
            "max_queued": self.config.max_queued,
            "retry_after_s": self.config.retry_after_s,
        }


class _AsyncSlot:
    """Acquire and release a slot through an asynchronous context.

    Flow: Store admission inputs → __aenter__ acquires slot → Caller uses slot → __aexit__
    completes protected release
    """
    def __init__(self, ctrl: AdmissionController, priority: int, timeout_s: float | None):
        """Store admission inputs for one slot context.

        Flow: Controller and request limits received → Store controller, priority, and budget → Set
        initial wait duration
        """
        self._ctrl = ctrl
        self._priority = priority
        self._timeout_s = timeout_s
        self.queue_wait_ms: float = 0.0

    async def __aenter__(self) -> "_AsyncSlot":
        """Acquire a slot and store its measured queue wait.

        Flow: Context entered → Await controller admission → Store measured wait → Return owned
        context
        """
        self.queue_wait_ms = await self._ctrl._admit(self._priority, self._timeout_s)
        return self

    async def __aexit__(self, *args: Any) -> None:
        """Release the slot. Complete the release if the task receives another cancellation.

        Flow: Context exits → Start slot release → Await protected cleanup → Restore new
        cancellation after release
        """
        await finish_cleanup(self._ctrl._release(), propagate=True)


class _SyncWaiter:
    """Store the signal and failure state for one thread waiter.

    Flow: Waiter created → Store thread signal and failure state → Controller records transfer
    or expiry → Waiting thread reads state
    """
    __slots__ = ("event", "failed")

    def __init__(self) -> None:
        """Create the thread signal and empty failure state.

        Flow: Waiter created → Create unset thread event → Set failure state to None
        """
        self.event = threading.Event()
        self.failed: BaseException | None = None


class SyncAdmissionController:
    """Control admission for synchronous threads.

    Flow: Create thread control state → Caller enters slot → Admit or wait under condition →
    Transfer ownership → Caller exits slot → Release capacity
    """

    def __init__(
        self,
        config: ConcurrencyConfig | None = None,
        *,
        clock: Any = time.monotonic,
    ) -> None:
        """Create bounded admission state for synchronous threads.

        Flow: Configuration and clock received → Create condition lock → Set active count → Create
        priority queue and arrival counter → Initialize statistics
        """
        self.config = config or ConcurrencyConfig()
        self._clock = clock
        self._cond = threading.Condition()
        self._in_flight = 0
        self._waiters: list = []  # Store priority, arrival order, deadline, and thread signal.
        self._seq = itertools.count()
        self._stats = _Stats()

    def slot(self, priority: int = 1, timeout_s: float | None = None):
        """Return a synchronous slot context for one engine call.

        Flow: Priority and wait budget received → Create _SyncSlot → Return context without
        acquiring capacity
        """
        return _SyncSlot(self, priority, timeout_s)

    def _admit(self, priority: int, timeout_s: float | None) -> float:
        """Acquire a slot. Return the measured wait duration in milliseconds.

        Flow: Check budget → Create waiter and deadline → Acquire condition → Admit or queue → Wait
        for transfer → Record wait → Return duration
        If queue is full: Count rejection → Raise AdmissionRejected
        If budget expires: Remove waiter under condition → Count timeout → Raise QueueTimeout
        """
        wait_s = _wait_budget(self.config, priority, timeout_s)
        enqueued_at = self._clock()
        deadline = enqueued_at + wait_s
        waiter = _SyncWaiter()
        with self._cond:
            if wait_s <= 0:
                self._stats.timed_out += 1
                raise QueueTimeout("deadline passed before admission")
            if self._in_flight < self.config.max_in_flight and not self._waiters:
                self._in_flight += 1
                self._stats.admitted += 1
                self._stats.record_wait(0.0)
                return 0.0
            if len(self._waiters) >= self.config.max_queued:
                self._stats.rejected += 1
                raise AdmissionRejected(
                    f"queue full ({self.config.max_queued})",
                    retry_after_s=self.config.retry_after_s,
                )
            heapq.heappush(self._waiters, (priority, next(self._seq), deadline, waiter))
            depth = len(self._waiters)
            if depth > self._stats.max_queue_depth:
                self._stats.max_queue_depth = depth
            while True:
                if waiter.event.is_set():
                    if waiter.failed is not None:
                        raise waiter.failed
                    wait_ms = (self._clock() - enqueued_at) * 1000.0
                    self._stats.record_wait(wait_ms)
                    return wait_ms
                remaining = deadline - self._clock()
                if remaining <= 0:
                    # The condition lock prevents a concurrent slot transfer.
                    assert self._withdraw(waiter), "waiter vanished without release"
                    self._stats.timed_out += 1
                    raise QueueTimeout(f"waited {wait_s:.1f}s for a GPU slot")
                self._cond.wait(timeout=remaining)

    def _withdraw(self, waiter: _SyncWaiter) -> bool:
        """Remove the specified waiter. The caller must hold the condition lock.

        Flow: Caller holds condition lock → Find waiter identity → Remove entry → Restore priority
        heap → Return True
        If waiter is absent: Search completes → Return False
        """
        for i, item in enumerate(self._waiters):
            if item[3] is waiter:
                del self._waiters[i]
                heapq.heapify(self._waiters)
                return True
        return False

    def _release(self) -> None:
        """Release one thread slot. Notify the next live waiter under the condition lock.

        Flow: Acquire condition → Decrease active count → Skip signalled or expired waiters → Assign
        next live waiter → Signal transfer → Notify waiting threads
        """
        with self._cond:
            self._in_flight -= 1
            now = self._clock()
            while self._waiters:
                _, _, deadline, waiter = heapq.heappop(self._waiters)
                if waiter.event.is_set():
                    continue  # timed out or withdrawn while queued
                if deadline <= now:
                    waiter.failed = QueueTimeout("deadline passed before dispatch")
                    waiter.event.set()
                    self._stats.timed_out += 1
                    continue
                # Transfer slot ownership before the waiter resumes.
                self._in_flight += 1
                self._stats.admitted += 1
                waiter.event.set()
                break
            self._cond.notify_all()

    def snapshot(self) -> dict[str, Any]:
        """Return thread capacity counts and admission statistics under the lock.

        Flow: Acquire condition lock → Read capacity and outcome counters → Build wait summary →
        Return state mapping
        """
        with self._cond:
            return {
                "in_flight": self._in_flight,
                "queued": len(self._waiters),
                "admitted_total": self._stats.admitted,
                "rejected_total": self._stats.rejected,
                "timed_out_total": self._stats.timed_out,
                "cancelled_total": self._stats.cancelled,
                "queue_wait_ms": self._stats.wait_summary(),
                "max_queue_depth": self._stats.max_queue_depth,
                "max_in_flight": self.config.max_in_flight,
                "max_queued": self.config.max_queued,
                "retry_after_s": self.config.retry_after_s,
            }


class _SyncSlot:
    """Own one slot for the duration of a synchronous context.

    Flow: Store admission inputs → __enter__ acquires thread slot → Caller uses slot → __exit__
    returns slot
    """
    def __init__(self, ctrl: SyncAdmissionController, priority: int, timeout_s: float | None):
        """Store the controller, priority, and wait limit.

        Flow: Controller and wait inputs received → Store controller, priority, and duration → Set
        initial wait duration
        """
        self._ctrl = ctrl
        self._priority = priority
        self._timeout_s = timeout_s
        self.queue_wait_ms: float = 0.0

    def __enter__(self) -> "_SyncSlot":
        """Acquire the thread slot and store its measured wait.

        Flow: Context entered → Acquire admission → Store measured wait → Return owned context
        """
        self.queue_wait_ms = self._ctrl._admit(self._priority, self._timeout_s)
        return self

    def __exit__(self, *args: Any) -> None:
        """Return the thread slot to the controller.

        Flow: Context exits → Call synchronous release → Return capacity to the controller
        """
        self._ctrl._release()


def _wait_budget(config: ConcurrencyConfig, priority: int, timeout_s: float | None) -> float:
    """Check priority and duration. Cap the requested wait at the configured queue limit.

    Flow: Priority and duration received → Check priority → Check finite duration → Cap duration
    at queue limit → Return budget
    If input fails: Input check → Raise ValueError
    """
    if type(priority) is not int or priority not in (0, 1, 2):
        raise ValueError("priority must be 0, 1, or 2")
    if timeout_s is not None and not math.isfinite(timeout_s):
        raise ValueError("timeout_s must be finite")
    return min(config.max_queue_wait_s, timeout_s) if timeout_s is not None else config.max_queue_wait_s


async def finish_cleanup(operation: Any, *, propagate: bool = False) -> Any:
    """Await cleanup through repeated cancellation. Optionally restore cancellation after cleanup finishes.

    Flow: Cleanup operation received → Create or reuse task → Await task through cancellation →
    Read result → Return result
    If cancellation restoration is enabled: Cleanup finishes → Raise CancelledError
    If cleanup fails: Read task result → Propagate cleanup error
    """
    task = asyncio.ensure_future(operation)
    cancelled = False
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            cancelled = True
    result = task.result()
    if cancelled and propagate:
        raise asyncio.CancelledError
    return result
