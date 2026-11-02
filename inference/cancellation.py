"""Control request deadlines, client disconnects, and bounded response writes.

Cancel and await losing tasks. Keep engine cleanup separate from transport closure.
An engine response must confirm cancellation before the service releases capacity.

Flow: Operation or response write received → Watch deadline, stall limit, and disconnect →
Select result or failure → Cancel and await owned tasks → Caller confirms engine cleanup
"""
from __future__ import annotations

import asyncio
import math
import time
import inspect
from collections.abc import Awaitable
from typing import Any

from .concurrency import finish_cleanup
from .timeout import ExecutionTimeout


class SendStallTimeout(TimeoutError):
    """Report that one response write exceeded its stall limit.

    Flow: Response write starts → Stall limit expires before completion → Raise SendStallTimeout
    """


class ClientDisconnected(Exception):
    """Report that the caller closed the response connection.

    Flow: Caller closes connection → Disconnect watcher signals completion → Request control
    raises ClientDisconnected → Service records cancellation
    """


async def watch_disconnect(request: Any) -> None:
    """Wait for the disconnect message after the request body has been read.

    Flow: Request body already read → Receive connection messages → Repeat until disconnect
    message → Return disconnect signal
    """
    while True:
        message = await request.receive()
        if message["type"] == "http.disconnect":
            return


async def _stop(tasks: list[asyncio.Future]) -> None:
    """Cancel unfinished tasks and collect all task results.

    Flow: Task list received → Cancel unfinished tasks → Await all tasks → Collect results and
    errors
    """
    for task in tasks:
        if not task.done():
            task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


async def run_with_deadline(operation: Awaitable, deadline: float,
                            disconnect: asyncio.Future | None = None) -> Any:
    """Race an operation against its original deadline and disconnect signal. Await task cleanup before returning.

    Flow: Check existing disconnect and deadline → Start operation and timer → Wait for first
    signal → Return result or raise request error → Cancel and await work and timer
    If input already expired or disconnected: Close unstarted coroutine → Raise applicable error
    If caller cancels: Await protected task cleanup → Propagate cancellation
    """
    if disconnect is not None and disconnect.done():
        if inspect.iscoroutine(operation):
            operation.close()
        raise ClientDisconnected
    if time.monotonic() >= deadline:
        if inspect.iscoroutine(operation):
            operation.close()
        raise ExecutionTimeout
    work = asyncio.ensure_future(operation)
    timer = asyncio.create_task(asyncio.sleep(max(0.0, deadline - time.monotonic())))
    tasks = [work, timer] + ([disconnect] if disconnect is not None else [])
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if disconnect is not None and disconnect in done:
            raise ClientDisconnected
        if timer in done or time.monotonic() >= deadline:
            raise ExecutionTimeout
        return work.result()
    finally:
        await finish_cleanup(_stop([work, timer]))


async def send_with_limit(send: Any, message: dict, *, deadline: float,
                          send_stall_s: float,
                          disconnect: asyncio.Future | None = None) -> None:
    """Send one ASGI message under the request deadline and the write-stall limit.

    Select an unfinished write's disconnect first, then deadline expiry, then stall expiry.
    Treat a write that already returned as complete.

    Flow: Check disconnect and deadlines → Start one send and timer → Select the first cause →
    Cancel and settle owned tasks → Return or raise the selected failure
    """
    started = time.monotonic()
    if disconnect is not None and disconnect.done():
        raise ClientDisconnected
    if started >= deadline:
        raise ExecutionTimeout
    if not math.isfinite(send_stall_s) or send_stall_s <= 0:
        raise ValueError("send_stall_s must be finite and positive")

    stall_deadline = started + send_stall_s
    write_deadline = min(deadline, stall_deadline)
    completed_at: float | None = None

    async def tracked_send() -> None:
        """Store when the transport write returns.

        Flow: Send starts → Await transport write → Record completion time
        """
        nonlocal completed_at
        try:
            await send(message)
        finally:
            completed_at = time.monotonic()

    work = asyncio.create_task(tracked_send())
    timer = asyncio.create_task(asyncio.sleep(max(0.0, write_deadline - time.monotonic())))
    tasks = [work, timer] + ([disconnect] if disconnect is not None else [])
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        if disconnect is not None and disconnect in done and work not in done:
            raise ClientDisconnected
        observed_at = (
            completed_at
            if work in done and completed_at is not None
            else time.monotonic()
        )
        if observed_at >= deadline:
            raise ExecutionTimeout
        if observed_at >= stall_deadline:
            raise SendStallTimeout
        if work in done:
            work.result()
            return
        raise ExecutionTimeout
    finally:
        await finish_cleanup(_stop([work, timer]))


async def cancel_and_wait(handle: Any) -> bool:
    """Close the request transport and await the engine abort confirmation.

    Flow: Request handle received → Ask its owner to cancel → Await protected transport and
    engine cleanup → Return confirmation state
    """
    return await finish_cleanup(handle.owner.cancel(handle))
