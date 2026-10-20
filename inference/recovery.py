"""Retry uncertain engine cleanup and retain request capacity until confirmation.

Recovery owns one bounded pending-abort mapping and one sequential worker.
The admission controller owns slot and token arithmetic.
The worker does not need readiness traffic to retry engine cleanup.

Flow: Initial abort is uncertain → Store the original handle and slot → Retry cleanup on a bounded schedule →
Confirm the same engine instance → Release capacity once → Append a separate recovery event
"""
from __future__ import annotations

import asyncio
import logging
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from telemetry.metrics import record_recovery

from .cancellation import cancel_and_wait
from .concurrency import finish_cleanup

if TYPE_CHECKING:
    from .client import RequestHandle

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RecoveryPolicy:
    """Set the retry count and capped delay for background cleanup attempts.

    Flow: Policy values supplied → Check strict retry count and finite delays → Store immutable limits
    """

    max_retries: int = 5
    initial_delay_s: float = 0.25
    max_delay_s: float = 4.0

    def __post_init__(self) -> None:
        """Reject retry limits that can cause immediate loops or invalid waits.

        Flow: Retry values read → Check count and delay types → Check finite positive bounds → Return or raise ValueError
        """
        if type(self.max_retries) is not int or self.max_retries < 1:
            raise ValueError("recovery.max_retries must be a positive integer")
        for name in ("initial_delay_s", "max_delay_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"recovery.{name} must be finite and positive")
        if self.max_delay_s < self.initial_delay_s:
            raise ValueError("recovery.max_delay_s must be at least initial_delay_s")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "RecoveryPolicy":
        """Create a checked policy from one service configuration mapping.

        Flow: Recovery mapping received → Check mapping and keys → Apply defaults → Create checked policy
        If the mapping is invalid: Raise ValueError
        """
        if data is None:
            return cls()
        if not isinstance(data, dict):
            raise ValueError("recovery settings must contain a mapping")
        unknown = set(data) - {"max_retries", "initial_delay_s", "max_delay_s"}
        if unknown:
            raise ValueError(f"unknown recovery settings: {', '.join(sorted(unknown))}")
        return cls(**data)


@dataclass
class PendingAbort:
    """Store the exact resources and identity for one uncertain engine abort.

    Flow: Abort confirmation fails → Store handle, slot, reservation, and correlation fields → Worker reads retry state
    """

    handle: "RequestHandle"
    slot: Any
    reserved_tokens: int
    pending_since: float
    run_id: str | None = None
    client_request_id: str | None = None
    warmup: bool = False
    attempts: int = 0
    next_retry_at: float = 0.0
    exhausted: bool = False
    last_failure: str | None = None


class CancellationRecovery:
    """Retry uncertain aborts and release each confirmed slot exactly once.

    The manager uses one event-loop-owned mapping. The worker processes one abort at a time.
    It retains every reservation when confirmation fails or the worker stops.

    Flow: Service starts → Worker waits for pending aborts → Retry one due abort → Release confirmed ownership or retain it → Service stops worker before client close
    """

    def __init__(self, policy: RecoveryPolicy, *, max_pending: int, telemetry_path: str):
        """Store the checked policy, pending bound, and recovery event path.

        Flow: Policy, capacity bound, and request log path received → Check positive capacity → Create empty worker state
        """
        if type(max_pending) is not int or max_pending < 1:
            raise ValueError("max_pending must be a positive integer")
        self.policy = policy
        self.max_pending = max_pending
        self.telemetry_path = telemetry_path
        self._pending: dict[str, PendingAbort] = {}
        self._changed = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._stop_requested = False
        self._shutdown_timed_out = False
        self._worker_state = "not_started"
        self._total_attempts = 0
        self._recovered = 0
        self._event_write_failures = 0
        self._registration_failures = 0
        self._registration_failure_tokens = 0

    def start(self) -> None:
        """Start the one recovery worker for the service lifecycle.

        Flow: Start requested → Reject duplicate or stopped lifecycle → Create worker task → Mark worker running
        """
        if self._task is not None or self._worker_state != "not_started":
            raise RuntimeError("recovery worker cannot be started more than once")
        self._worker_state = "running"
        self._task = asyncio.create_task(self._run(), name="inference-cancellation-recovery")

    def add(self, handle: "RequestHandle", slot: Any, *, reserved_tokens: int,
            run_id: str | None = None, client_request_id: str | None = None,
            warmup: bool = False) -> None:
        """Register the original request resources after immediate cleanup fails.

        Flow: Handle and acquired slot received → Check reservation and request identity → Keep an identical registration or store one pending abort → Wake worker
        If ownership conflicts or the bound is full: Raise RuntimeError
        """
        request_id = handle.request.request_id
        if type(reserved_tokens) is not int or reserved_tokens < 1:
            raise ValueError("reserved_tokens must be a positive integer")
        current = self._pending.get(request_id)
        if current is not None:
            if current.handle is handle and current.slot is slot:
                return
            raise RuntimeError("request already has different recovery ownership")
        if len(self._pending) >= self.max_pending:
            raise RuntimeError("pending abort limit reached")
        now = time.monotonic()
        self._pending[request_id] = PendingAbort(
            handle=handle, slot=slot, reserved_tokens=reserved_tokens,
            pending_since=now, run_id=run_id,
            client_request_id=client_request_id, warmup=warmup,
            next_retry_at=now + self.policy.initial_delay_s,
        )
        self._changed.set()

    def registration_failed(self, reserved_tokens: int | None) -> None:
        """Block dispatch after ownership could not enter the pending map.

        Flow: Recovery registration raises → Keep admission ownership held → Count the failed registration → Block new dispatch
        """
        self._registration_failures += 1
        if type(reserved_tokens) is int and reserved_tokens > 0:
            self._registration_failure_tokens += reserved_tokens
        self._changed.set()

    async def _run(self) -> None:
        """Retry due aborts in order and sleep when no retry can run.

        Flow: Worker wakes → Select earliest due nonexhausted entry → Wait until due or changed → Retry one entry → Repeat
        If the worker fails unexpectedly: Keep ownership and mark the worker failed
        """
        try:
            while not self._stop_requested:
                due = [entry for entry in self._pending.values() if not entry.exhausted]
                if not due:
                    self._changed.clear()
                    if self._stop_requested:
                        break
                    await self._changed.wait()
                    continue
                entry = min(due, key=lambda item: (item.next_retry_at, item.pending_since))
                delay = entry.next_retry_at - time.monotonic()
                if delay > 0:
                    self._changed.clear()
                    try:
                        await asyncio.wait_for(self._changed.wait(), timeout=delay)
                    except TimeoutError:
                        pass
                    continue
                await self._retry_one(entry)
        except asyncio.CancelledError:
            if not self._stop_requested:
                self._worker_state = "failed"
                for entry in self._pending.values():
                    entry.last_failure = "worker_error"
                await self._emit_all("worker_failed", confirmed=False)
                return
            raise
        except Exception:
            self._worker_state = "failed"
            logger.exception("Cancellation recovery worker failed")
            for entry in self._pending.values():
                if entry.last_failure is None:
                    entry.last_failure = "worker_error"
            await self._emit_all("worker_failed", confirmed=False)
            return
        if not self._shutdown_timed_out:
            self._worker_state = "stopped" if self._stop_requested else "running"

    async def _retry_one(self, entry: PendingAbort) -> None:
        """Run one bounded abort attempt and update the owned entry.

        Flow: Due entry selected → Increment attempt → Request matching abort confirmation → Release once or retain reservation → Write recovery event
        """
        entry.attempts += 1
        self._total_attempts += 1
        try:
            confirmed = await cancel_and_wait(entry.handle)
        except Exception:
            confirmed = False
            entry.last_failure = "cancel_error"
        if confirmed:
            try:
                await finish_cleanup(entry.slot.__aexit__(None, None, None))
            except BaseException:
                entry.last_failure = "release_error"
                raise
            request_id = entry.handle.request.request_id
            self._pending.pop(request_id, None)
            self._recovered += 1
            await self._emit(entry, "recovered", confirmed=True, retained_tokens=0)
            return
        if entry.last_failure is None:
            entry.last_failure = "unconfirmed"
        if entry.attempts >= self.policy.max_retries:
            entry.exhausted = True
            await self._emit(entry, "exhausted", confirmed=False,
                             retained_tokens=entry.reserved_tokens)
            return
        delay = min(self.policy.max_delay_s,
                    self.policy.initial_delay_s * (2 ** min(entry.attempts, 30)))
        entry.next_retry_at = time.monotonic() + delay
        await self._emit(entry, "retry_failed", confirmed=False,
                         retained_tokens=entry.reserved_tokens)

    async def _emit(self, entry: PendingAbort, event: str, *, confirmed: bool,
                    retained_tokens: int) -> None:
        """Append one recovery event without changing request ownership.

        Flow: Entry transition supplied → Build checked event fields → Append sibling recovery log → Count or log write failure
        """
        request = entry.handle.request
        handle_identity = getattr(entry.handle, "control_instance_id", None)
        data = {
            "event": event,
            "runtime": getattr(getattr(entry.handle.owner, "cfg", None), "runtime", None),
            "request_id": request.request_id,
            "instance_id": handle_identity,
            "run_id": entry.run_id,
            "client_request_id": entry.client_request_id,
            "warmup": entry.warmup,
            "attempt": entry.attempts,
            "elapsed_pending_ms": max(0.0, (time.monotonic() - entry.pending_since) * 1000.0),
            "confirmed": confirmed,
            "reserved_tokens": entry.reserved_tokens,
            "retained_tokens": retained_tokens,
            "exhausted": entry.exhausted,
            "failure_reason": None if confirmed else entry.last_failure,
        }
        try:
            await asyncio.to_thread(record_recovery, self.telemetry_path, data)
        except Exception:
            self._event_write_failures += 1
            logger.exception("Cancellation recovery event write failed")

    async def _emit_all(self, event: str, *, confirmed: bool) -> None:
        """Write one event for each entry after a worker-level failure.

        Flow: Worker-level failure received → Copy pending entries → Write a separate event for each retained reservation
        """
        for entry in list(self._pending.values()):
            await self._emit(entry, event, confirmed=confirmed,
                             retained_tokens=0 if confirmed else entry.reserved_tokens)

    def snapshot(self) -> dict[str, Any]:
        """Return bounded retry state without calling the engine.

        Flow: Snapshot requested → Copy worker counters and pending entries → Return diagnostic mapping
        """
        now = time.monotonic()
        entries = []
        for request_id, entry in self._pending.items():
            entries.append({
                "request_id": request_id,
                "instance_id": getattr(entry.handle, "control_instance_id", None),
                "run_id": entry.run_id,
                "client_request_id": entry.client_request_id,
                "warmup": entry.warmup,
                "attempts": entry.attempts,
                "next_retry_ms": (None if entry.exhausted else max(0.0, (entry.next_retry_at - now) * 1000.0)),
                "pending_ms": max(0.0, (now - entry.pending_since) * 1000.0),
                "reserved_tokens": entry.reserved_tokens,
                "exhausted": entry.exhausted,
                "last_failure": entry.last_failure,
            })
        return {
            "worker_state": self._worker_state,
            "pending": len(entries),
            "exhausted": sum(entry["exhausted"] for entry in entries),
            "retained_tokens": sum(entry["reserved_tokens"] for entry in entries),
            "oldest_pending_ms": max((entry["pending_ms"] for entry in entries), default=None),
            "total_attempts": self._total_attempts,
            "recovered": self._recovered,
            "event_write_failures": self._event_write_failures,
            "registration_failures": self._registration_failures,
            "registration_failure_tokens": self._registration_failure_tokens,
            "entries": entries,
        }

    def can_dispatch(self) -> bool:
        """Return true only when no uncertain abort can overlap new engine work.

        Flow: Worker and pending state read → Require healthy worker lifecycle and no retained entry → Return dispatch gate result
        """
        return (self._worker_state == "running" and not self._stop_requested
                and not self._pending and self._registration_failures == 0)

    async def stop(self, timeout_s: float) -> bool:
        """Stop retries and wait for the current attempt before client closure.

        Flow: Shutdown requested → Wake worker → Await within the cleanup limit → Report settled or unresolved ownership
        If the worker does not settle: Keep its task reference and return false
        """
        if self._task is None:
            self._worker_state = "stopped"
            return True
        if self._worker_state == "stopped":
            return True
        worker_failed = self._worker_state == "failed"
        self._stop_requested = True
        if not worker_failed:
            self._worker_state = "stopping"
        self._changed.set()
        try:
            await asyncio.wait_for(asyncio.shield(self._task), timeout=timeout_s)
        except TimeoutError:
            self._shutdown_timed_out = True
            self._worker_state = "failed"
            logger.error("Cancellation recovery did not stop before the cleanup deadline")
            for entry in self._pending.values():
                entry.last_failure = "shutdown"
            await self._emit_all("shutdown_unresolved", confirmed=False)
            return False
        except asyncio.CancelledError:
            self._worker_state = "failed"
            for entry in self._pending.values():
                entry.last_failure = "shutdown"
            await self._emit_all("shutdown_unresolved", confirmed=False)
            return False
        except Exception:
            self._worker_state = "failed"
            for entry in self._pending.values():
                entry.last_failure = "shutdown"
            await self._emit_all("shutdown_unresolved", confirmed=False)
            return False
        if self._pending:
            for entry in self._pending.values():
                entry.last_failure = "shutdown"
            await self._emit_all("shutdown_unresolved", confirmed=False)
        return self._worker_state == "stopped"
