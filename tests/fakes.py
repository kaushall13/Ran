"""Provide a controlled backend for service behavior tests.

Change delay and confirmation settings to test admission and cleanup.
This backend produces no device measurements.

Flow: Test selects delay and failure settings → Controlled backend records dispatch → Events
produced → Completion or cancellation state inspected
"""
import asyncio
import uuid

from inference.client import TokenizerUnavailable
from inference.streaming import StreamEvent, StreamError


class FakeEngine:
    """Store dispatched identities and simulate streamed output or failure.

    Flow: Test settings supplied → Request state initialized → Controlled requests dispatched →
    Events or failures produced → Cancellation confirmation simulated
    """

    def __init__(self, *, delay: float = 0.0, confirmed: bool = True, fail: bool = False,
                 count_delay: float = 0.0, count_fail: bool = False):
        """Set stream, count, cancellation, and failure controls.

        Flow: Stream and count controls supplied → Availability enabled → Request, count, active,
        and cancellation records initialized
        """
        self.delay, self.confirmed, self.fail = delay, confirmed, fail
        self.count_delay, self.count_fail = count_delay, count_fail
        self.available = True
        self.ready_calls = 0
        self.requests = []
        self.counts = []
        self.prompt_counts = {}
        self.active = set()
        self.cancelled = []
        self.instance_id = uuid.uuid4().hex

    async def open(self):
        """Prepare the controlled backend without external resources.

        Flow: Open called → Backend availability enabled
        """
        self.available = True

    async def close(self):
        """Mark the controlled backend as closed.

        Flow: Close called → Backend availability disabled
        """
        self.available = False

    async def ready(self):
        """Return the configured backend availability.

        Flow: Availability read → Current readiness returned
        """
        self.ready_calls += 1
        return self.available

    async def count_prompt_tokens(self, prompt, timeout_s):
        """Return a controlled whitespace token count before request admission.

        Flow: Prompt received → Record count request → Apply delay or failure → Return count
        """
        self.counts.append((prompt, timeout_s))
        await asyncio.sleep(self.count_delay)
        if self.count_fail:
            raise TokenizerUnavailable("controlled tokenizer failure")
        count = max(1, len(prompt.split()))
        self.prompt_counts[prompt] = count
        return count

    async def open_request(self, req, budget_s, handle):
        """Record dispatch and mark the request transport as sent.

        Flow: Request and handle supplied → Handle marked sent → Dispatch recorded → Request marked
        active → Handle returned
        """
        handle.sent = True
        handle.control_instance_id = self.instance_id
        self.requests.append((req, budget_s))
        self.prompt_counts.setdefault(req.prompt, max(1, len(req.prompt.split())))
        self.active.add(req.request_id)
        return handle

    async def stream(self, handle):
        """Emit text and usage events. Finish after the configured delay or raise a stream error.

        Flow: Text event yielded → Configured delay awaited → Usage yielded → Handle marked complete
        → Active identity removed → End marker yielded
        If failure is enabled: Raise StreamError after delay
        """
        yield StreamEvent({"text": "hello"})
        await asyncio.sleep(self.delay)
        if self.fail:
            raise StreamError("controlled stream failure")
        yield StreamEvent({"usage": {"prompt_tokens": self.prompt_counts[handle.request.prompt],
                                      "completion_tokens": 1}})
        handle.completed = True
        self.active.discard(handle.request.request_id)
        yield StreamEvent(done=True)

    async def cancel(self, handle):
        """Record cancellation and remove active work only when confirmation is enabled.

        Flow: Cancellation identity recorded → Confirmation setting checked → Confirmation result
        returned
        If confirmation is enabled: Remove active identity
        """
        self.cancelled.append(handle.request.request_id)
        if self.confirmed:
            self.active.discard(handle.request.request_id)
        return self.confirmed
