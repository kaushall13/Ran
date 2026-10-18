"""Generate sequential, closed-loop, and open-loop request load.

Closed-loop completion controls the next send. Open-loop arrivals follow a fixed schedule.
The generator drops arrivals when client capacity is full.
The caller must bound each request duration. The generator drains active requests after arrivals stop.

Flow: Check cases and limits → Schedule arrivals or start fixed workers → Send bounded work
→ Record results and client drops → Drain active work → Return run times
"""
from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import math
import random
import time
from typing import Any
import uuid

from telemetry.metrics import RequestRecord

_MAX_ARRIVALS = 100_000
Sender = Callable[[dict, float], Awaitable[RequestRecord]]


def run_sequential(
    prompts: list[str],
    fn: Callable[[str], Any],
    repeat: int = 1,
) -> list[Any]:
    """Call the selected function for each prompt in sequence.

    Flow: Prompts and repeat count supplied → Check inputs → Call function in prompt order
    → Return results
    """
    if not isinstance(prompts, list) or any(not isinstance(p, str) for p in prompts):
        raise ValueError("prompts must be a text list")
    if not callable(fn) or type(repeat) is not int:
        raise ValueError("fn must be callable and repeat must be an integer")
    results: list[Any] = []
    for _ in range(max(1, repeat)):
        for p in prompts:
            results.append(fn(p))
    return results


def _positive(value: float, name: str) -> None:
    """Reject nonfinite, nonpositive, or boolean numeric inputs.

    Flow: Value supplied → Check type and finite positive range → Return or raise ValueError
    """
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def _validate(cases: list[dict], send: Sender, duration_s: float, limit: int,
              max_requests: int | None, stop: asyncio.Event | None) -> None:
    """Check cases, callback, duration, capacity, and stop control.

    Flow: Inputs supplied → Check cases and fields → Check callback and limits →
    Return or raise ValueError
    """
    _positive(duration_s, "duration_s")
    if type(limit) is not int or not 1 <= limit <= 10_000:
        raise ValueError("client capacity must be an integer from 1 to 10000")
    if max_requests is not None and (type(max_requests) is not int or not 1 <= max_requests <= _MAX_ARRIVALS):
        raise ValueError("max_requests must be an integer from 1 to 100000")
    if not callable(send) or (stop is not None and not isinstance(stop, asyncio.Event)):
        raise ValueError("send must be callable and stop must be an asyncio.Event")
    if not isinstance(cases, list) or not cases or len(cases) > _MAX_ARRIVALS:
        raise ValueError("cases must contain 1 to 100000 entries")
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("case_id"), str) or not case["case_id"]:
            raise ValueError("each case must have a text case_id")
        if not isinstance(case.get("prompt"), str) or not case["prompt"].strip():
            raise ValueError("each case must have a nonempty prompt")
        if type(case.get("max_tokens")) is not int or case["max_tokens"] < 1:
            raise ValueError("max_tokens must be a positive integer")
        if type(case.get("priority", 1)) is not int or case.get("priority", 1) not in (0, 1, 2):
            raise ValueError("priority must be 0, 1, or 2")
        if case.get("prefix_group") is not None and not isinstance(case["prefix_group"], str):
            raise ValueError("prefix_group must be text or null")


def arrival_schedule(rate_rps: float, duration_s: float, seed: int,
                     arrival: str = "constant") -> list[float]:
    """Return arrival offsets for constant or seeded Poisson load.

    Poisson load uses random exponential gaps. Constant load starts at offset zero.

    Flow: Rate, duration, and seed supplied → Check inputs → Build arrival offsets →
    Reject excessive arrivals or return schedule
    """
    _positive(rate_rps, "rate_rps")
    _positive(duration_s, "duration_s")
    if type(seed) is not int or arrival not in ("constant", "poisson"):
        raise ValueError("seed must be an integer and arrival must be constant or poisson")
    if rate_rps * duration_s > _MAX_ARRIVALS:
        raise ValueError("arrival plan exceeds 100000 expected requests")
    rng = random.Random(seed)
    offsets = []
    at = 0.0 if arrival == "constant" else rng.expovariate(rate_rps)
    while at < duration_s:
        if len(offsets) >= _MAX_ARRIVALS:
            raise ValueError("arrival plan exceeds 100000 requests")
        offsets.append(at)
        at = len(offsets) / rate_rps if arrival == "constant" else at + rng.expovariate(rate_rps)
    return offsets


def _failure(case: dict, scheduled: float, outcome: str, error: str,
             sent: float | None = None) -> RequestRecord:
    """Create a record for a client drop or callback failure.

    Flow: Case and failure supplied → Assign identity and timestamps → Return failure record
    """
    return RequestRecord(request_id=uuid.uuid4().hex, case_id=case["case_id"], outcome=outcome,
                         scheduled_monotonic_s=scheduled, sent_monotonic_s=sent,
                         finished_monotonic_s=time.monotonic(), error=error)


async def _invoke(case: dict, scheduled: float, send: Sender) -> RequestRecord:
    """Call the sender and convert ordinary callback errors to records.

    Flow: Case and scheduled time supplied → Record actual invocation → Await callback →
    Complete scheduling fields → Return record
    If callback fails: Record client_error
    If caller cancels: Propagate cancellation
    """
    actual = time.monotonic()
    try:
        record = await send(dict(case), scheduled)
        if not isinstance(record, RequestRecord):
            raise TypeError("send must return RequestRecord")
        record.scheduled_monotonic_s = scheduled
        record.case_id = case["case_id"]
        if record.sent_monotonic_s is None:
            record.sent_monotonic_s = actual
        record.late_send_ms = max(0.0, (record.sent_monotonic_s - scheduled) * 1000)
        return record
    except Exception as error:
        record = _failure(case, scheduled, "client_error", str(error), actual)
        record.late_send_ms = max(0.0, (actual - scheduled) * 1000)
        return record


async def run_closed_loop(cases: list[dict], send: Sender, concurrency: int,
                          duration_s: float, max_requests: int | None = None,
                          stop: asyncio.Event | None = None) -> dict:
    """Run fixed workers until duration, request count, or stop control ends arrivals.

    Flow: Check inputs → Start fixed workers → Send next case after completion →
    Stop new sends → Drain workers → Return records and run times
    """
    _validate(cases, send, duration_s, concurrency, max_requests, stop)
    started = time.monotonic()
    deadline = started + duration_s
    records = []
    count = 0
    cap = _MAX_ARRIVALS if max_requests is None else max_requests

    async def worker() -> None:
        """Send one request at a time until a run limit is reached.

        Flow: Check run limits → Claim next case → Await sender → Store record → Repeat
        """
        nonlocal count
        while count < cap and time.monotonic() < deadline and not (stop and stop.is_set()):
            case = cases[count % len(cases)]
            count += 1
            records.append(await _invoke(case, time.monotonic(), send))
            await asyncio.sleep(0)

    tasks = [asyncio.create_task(worker()) for _ in range(min(concurrency, cap))]
    try:
        await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    return {"records": records, "started_monotonic_s": started,
            "finished_monotonic_s": time.monotonic(), "scheduled_count": count}


async def run_open_loop(cases: list[dict], send: Sender, rate_rps: float,
                        duration_s: float, max_outstanding: int, seed: int,
                        arrival: str = "constant", max_requests: int | None = None,
                        stop: asyncio.Event | None = None) -> dict:
    """Send scheduled arrivals without waiting for capacity or request completion.

    Flow: Check inputs → Build arrival schedule → Wait for each scheduled time →
    Send request or record client_drop → Drain active requests → Return results
    """
    _validate(cases, send, duration_s, max_outstanding, max_requests, stop)
    offsets = arrival_schedule(rate_rps, duration_s, seed, arrival)
    if max_requests is not None:
        offsets = offsets[:max_requests]
    started = time.monotonic()
    records = []
    active: set[asyncio.Task] = set()
    count = 0

    async def complete(case: dict, scheduled: float) -> None:
        """Append one callback result after its request finishes.

        Flow: Scheduled case supplied → Await sender → Append result
        """
        if time.monotonic() >= started + duration_s or (stop and stop.is_set()):
            records.append(_failure(case, scheduled, "client_drop", "arrival_window_closed"))
        else:
            records.append(await _invoke(case, scheduled, send))

    try:
        for index, offset in enumerate(offsets):
            scheduled = started + offset
            delay = scheduled - time.monotonic()
            if delay > 0:
                if stop is None:
                    await asyncio.sleep(delay)
                else:
                    try:
                        await asyncio.wait_for(stop.wait(), timeout=delay)
                    except asyncio.TimeoutError:
                        pass
            if stop and stop.is_set():
                break
            done = {task for task in active if task.done()}
            if done:
                await asyncio.gather(*done)
                active.difference_update(done)
            case = cases[index % len(cases)]
            count += 1
            if time.monotonic() >= started + duration_s:
                records.append(_failure(case, scheduled, "client_drop", "arrival_window_closed"))
            elif len(active) >= max_outstanding:
                records.append(_failure(case, scheduled, "client_drop", "max_outstanding"))
            else:
                active.add(asyncio.create_task(complete(case, scheduled)))
            await asyncio.sleep(0)
        await asyncio.gather(*active)
    finally:
        for task in active:
            if not task.done():
                task.cancel()
        await asyncio.gather(*active, return_exceptions=True)
    return {"records": records, "started_monotonic_s": started,
            "finished_monotonic_s": time.monotonic(), "scheduled_count": count}
