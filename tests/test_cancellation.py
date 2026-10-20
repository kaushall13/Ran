"""Check disconnects and overload through the complete service request path.

ASGI means Asynchronous Server Gateway Interface.
Supply controlled ASGI messages to test closed connections without a network server.

Flow: Controlled request and disconnect messages supplied → Service executes bounded work →
Disconnect and overload behavior checked → Final resources checked
"""
import asyncio
import json

import pytest

from inference.api import create_app
from inference.concurrency import ConcurrencyConfig
from inference.recovery import RecoveryPolicy
from tests.fakes import FakeEngine
from tests.test_api import rows, settings


async def call(app, body, *, on_send=None, messages=None):
    """Call the service with a complete body. Return response messages and permit controlled disconnect signals.

    Run this helper inside the application lifespan.

    Flow: Complete body queued → Response collector prepared → Service scope built → Application
    called → Response messages returned
    """
    messages = messages or asyncio.Queue()
    await messages.put({"type": "http.request", "body": json.dumps(body).encode(), "more_body": False})
    output = []

    async def send(message):
        """Collect response messages and apply the optional disconnect trigger.

        Flow: Response message received → Message stored → Optional disconnect hook awaited
        """
        output.append(message)
        if on_send is not None:
            await on_send(message, messages)

    scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1", "method": "POST", "scheme": "http", "path": "/generate",
        "raw_path": b"/generate", "query_string": b"", "root_path": "",
        "headers": [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 8000)}
    await app(scope, messages.get, send)
    return output


async def wait_for_count(controller, key, count):
    """Wait for a known admission count within a short test deadline.

    Flow: Expected count supplied → Admission count read repeatedly → Return when count matches
    If test deadline expires: Raise TimeoutError
    """
    async with asyncio.timeout(1):
        while controller.snapshot()[key] != count:
            await asyncio.sleep(0.001)


def test_disconnect_during_generation(tmp_path):
    """Disconnect after the first output event. Confirm engine cancellation, final recording, and slot release.

    Flow: Asynchronous service test runs → Disconnect triggered after first body → Cleanup and
    cancelled record checked
    """
    async def run():
        """Close the response after its first body message and inspect final service state.

        Flow: Delayed backend configured → Stream requested → First body triggers disconnect →
        Response length checked → Engine state, capacity, and record checked
        """
        cfg, engine = settings(tmp_path), FakeEngine(delay=10)
        app = create_app(cfg, client=engine)

        async def disconnect(message, messages):
            """Close the caller connection after one output body message.

            Flow: Response message checked → Body message causes disconnect signal
            """
            if message["type"] == "http.response.body":
                await messages.put({"type": "http.disconnect"})

        async with app.router.lifespan_context(app):
            output = await call(app, {"prompt": "x", "stream": True}, on_send=disconnect)
            assert len(output) == 2
            assert not engine.active
            assert app.state.service.controller.snapshot()["in_flight"] == 0
            assert [r["outcome"] for r in rows(cfg)] == ["cancelled"]
    asyncio.run(run())


def test_disconnect_while_queued_and_overload_header(tmp_path):
    """Remove a disconnected waiter immediately and check overload retry headers before the holder releases.

    Flow: Asynchronous service test runs → Active slot and queue filled → Excess request
    rejected → Waiter and holder disconnected → Resources checked
    """
    async def run():
        """Hold one slot, fill one queue entry, reject another request, and disconnect the waiter.

        Flow: Holder started → Waiter queued → Excess request rejected → Retry header checked →
        Waiter disconnected → Holder disconnected → Dispatch, resources, and records checked
        """
        cfg, engine = settings(tmp_path), FakeEngine(delay=10)
        cfg.admission = ConcurrencyConfig(1, 1)
        app = create_app(cfg, client=engine)
        async with app.router.lifespan_context(app):
            state = app.state.service
            holder_messages, waiter_messages = asyncio.Queue(), asyncio.Queue()
            holder = asyncio.create_task(call(app, {"prompt": "holder"}, messages=holder_messages))
            await wait_for_count(state.controller, "in_flight", 1)
            waiter = asyncio.create_task(call(app, {"prompt": "waiter"}, messages=waiter_messages))
            await wait_for_count(state.controller, "queued", 1)
            rejected = await call(app, {"prompt": "rejected"})
            assert rejected[0]["status"] == 429
            assert dict(rejected[0]["headers"])[b"retry-after"] == b"1"
            await waiter_messages.put({"type": "http.disconnect"})
            assert await waiter == []
            assert state.controller.snapshot()["queued"] == 0
            await holder_messages.put({"type": "http.disconnect"})
            await holder
            assert len(engine.requests) == 1 and not engine.active
            assert state.controller.snapshot()["in_flight"] == 0
            assert sorted(r["outcome"] for r in rows(cfg)) == ["cancelled", "cancelled", "queue_full"]
    asyncio.run(run())


def test_slow_readiness_keeps_all_generation_waiters_bounded(tmp_path):
    """Apply admission before a slow backend readiness check. Reject excess requests without an external wait queue.

    Flow: Asynchronous service test runs → Readiness blocked → Admission limits filled → Excess
    request rejected → Callers disconnected → Resources checked
    """
    async def run():
        """Block readiness, fill active and queue capacity, and disconnect all admitted callers.

        Flow: Readiness gate created → Two slots and one waiter filled → Excess request rejected →
        Active limit checked → All callers disconnected → No dispatch and returned capacity checked
        """
        gate = asyncio.Event()

        class SlowBackend(FakeEngine):
            """Delay readiness until the test permits progress.

            Flow: Controlled backend created → Readiness waits for test gate → Admission remains bounded
            """

            async def ready(self):
                """Wait for the test gate before returning backend availability.

                Flow: Test gate awaited → Gate opens → Readiness returns true
                """
                await gate.wait()
                return True

        cfg = settings(tmp_path)
        cfg.admission = ConcurrencyConfig(2, 1)
        engine = SlowBackend()
        app = create_app(cfg, client=engine)
        async with app.router.lifespan_context(app):
            messages = [asyncio.Queue() for _ in range(3)]
            tasks = [asyncio.create_task(call(app, {"prompt": str(i)}, messages=message))
                     for i, message in enumerate(messages)]
            await wait_for_count(app.state.service.controller, "queued", 1)
            response = await call(app, {"prompt": "excess"})
            assert response[0]["status"] == 429
            assert app.state.service.controller.snapshot()["in_flight"] == 2
            for message in messages:
                await message.put({"type": "http.disconnect"})
            await asyncio.gather(*tasks)
            assert not engine.requests
            assert app.state.service.controller.snapshot()["in_flight"] == 0
    asyncio.run(run())


@pytest.mark.parametrize("stream", [False, True])
def test_upstream_iterator_closes_before_slot_release(tmp_path, stream):
    """Close the upstream iterator before returning service capacity.

    Flow: Iterator with cleanup supplied → Request completes → Check cleanup before slot release
    """
    async def run():
        """Hold an iterator reference and check cleanup without garbage collection.

        Flow: Backend prepared → Response collected → Check cleanup ownership → Close retained iterator
        """
        from inference.streaming import StreamEvent
        closed_counts = []

        class ClosingEngine(FakeEngine):
            """Retain the upstream iterator so garbage collection cannot hide missing cleanup.

            Flow: Stream requested → Retain iterator → Record admission ownership during cleanup
            """
            def stream(self, handle):
                """Return a retained iterator with observable cleanup.

                Flow: Iterator created → Reference stored → Iterator returned
                """
                async def events():
                    """Produce a completed response and record cleanup ownership.

                    Flow: Text yielded → Mark completion → End marker yielded → Record active slot count
                    """
                    try:
                        yield StreamEvent({"text": "hello"})
                        handle.completed = True
                        self.active.discard(handle.request.request_id)
                        yield StreamEvent(done=True)
                    finally:
                        closed_counts.append(app.state.service.controller.snapshot()["in_flight"])
                self.iterator = events()
                return self.iterator

        engine = ClosingEngine()
        app = create_app(settings(tmp_path), client=engine)
        try:
            async with app.router.lifespan_context(app):
                await call(app, {"prompt": "x", "stream": stream})
                assert closed_counts == [1]
                assert app.state.service.controller.snapshot()["in_flight"] == 0
        finally:
            await engine.iterator.aclose()
    asyncio.run(run())



def test_recovery_cancellation_does_not_release_a_slot_twice(tmp_path):
    """Complete confirmed release when cancellation interrupts the recovery worker.

    Flow: Pending abort confirmed → Slot release blocks → Worker is cancelled → Release resumes → Ownership is removed once
    """
    async def run():
        """Cancel the worker during a protected admission release.

        Flow: Slot acquired → Entry registered → Confirmation starts release → Worker cancelled → Release resumes → Worker stops
        """
        from inference.client import RequestHandle
        from inference.request import InferenceRequest
        engine = FakeEngine()
        cfg = settings(tmp_path)
        cfg.recovery = RecoveryPolicy(initial_delay_s=0.001)
        app = create_app(cfg, client=engine)
        state = app.state.service
        slot = state.controller.slot(token_cost=1)
        await slot.__aenter__()
        handle = RequestHandle(InferenceRequest(prompt="x"), engine, sent=True)
        handle.control_instance_id = engine.instance_id
        entered, resume = asyncio.Event(), asyncio.Event()
        release = state.controller._release

        async def blocked_release(token_cost=None):
            """Pause slot release at a controlled cancellation boundary.

            Flow: Release starts → Signal test → Wait for permission → Release original slot
            """
            entered.set()
            await resume.wait()
            await release(token_cost)

        state.controller._release = blocked_release
        async with app.router.lifespan_context(app):
            engine.confirmed = True
            state.recovery.add(handle, slot, reserved_tokens=1)
            await asyncio.wait_for(entered.wait(), timeout=1)
            assert state.recovery._task is not None
            state.recovery._task.cancel()
            await asyncio.sleep(0)
            resume.set()
            deadline = asyncio.get_running_loop().time() + 1
            while state.recovery.snapshot()["pending"] and asyncio.get_running_loop().time() < deadline:
                await asyncio.sleep(0.001)
            assert state.recovery.snapshot()["pending"] == 0
            assert state.controller.snapshot()["in_flight"] == 0
    asyncio.run(run())
