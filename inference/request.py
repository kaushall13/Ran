"""Store one request identity, input, and deadline.

The service copies caller dictionaries before it dispatches a request.
A monotonic deadline belongs to this process only.

Flow: Request arrives → InferenceRequest created → Missing request_id assigned →
Missing arrival_time recorded → Caller dictionaries copied → Caller checks input and
deadline → Admission → Runtime → Engine scheduler
"""
from __future__ import annotations

import time
import uuid
import math
from copy import deepcopy
from dataclasses import dataclass, field, replace
from typing import Any

PRIORITY_HIGH = 0
PRIORITY_NORMAL = 1
PRIORITY_BATCH = 2
VALID_PRIORITIES = (PRIORITY_HIGH, PRIORITY_NORMAL, PRIORITY_BATCH)


def _new_request_id() -> str:
    """Create a random identity for one request.

    Flow: Call received → Create random identity → Read hexadecimal text → Return request_id
    """
    return uuid.uuid4().hex


@dataclass(frozen=True)
class InferenceRequest:
    """Store request data in a frozen dataclass.

    Flow: Caller supplies fields → Assign missing defaults → __post_init__ copies dictionaries →
    Store request → Caller checks input or deadline
    """

    prompt: str = ""
    priority: int = PRIORITY_NORMAL
    tenant: str = "default"
    max_tokens: int = 128
    deadline: float | None = None
    request_id: str = field(default_factory=_new_request_id)
    arrival_time: float = field(default_factory=time.monotonic)
    estimated_tokens: int | None = None
    sampling: dict[str, Any] = field(default_factory=dict)
    trace: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Copy caller dictionaries. Keep later caller changes outside this request.

        Flow: Caller dictionaries received → Copy nested sampling data → Copy nested trace data →
        Store separate dictionaries
        """
        object.__setattr__(self, "sampling", deepcopy(self.sampling))
        object.__setattr__(self, "trace", deepcopy(self.trace))

    def validate(self) -> "InferenceRequest":
        """Check the prompt, priority, and output limit. Raise ValueError for incorrect input.

        Flow: Request received → Check prompt → Check priority → Check output limit → Check deadline
        → Return request
        If a field fails: Field check → Raise ValueError
        """
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be non-empty")
        if type(self.priority) is not int or self.priority not in VALID_PRIORITIES:
            raise ValueError(f"priority must be one of {VALID_PRIORITIES}")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.deadline is not None and not math.isfinite(self.deadline):
            raise ValueError("deadline must be finite")
        return self

    def with_deadline(self, timeout_s: float, clock: Any = time.monotonic) -> "InferenceRequest":
        """Return a copy with a deadline from the specified clock.

        Flow: Duration received → Check finite positive value → Read clock → Add duration → Create
        request copy → Return copy
        If duration fails: Duration check → Raise ValueError
        """
        if not math.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be finite and positive")
        return replace(self, deadline=clock() + timeout_s)

    def expired(self, now: float | None = None) -> bool:
        """Return True if the request deadline has passed.

        Flow: Request received → Read deadline → Select supplied time or current time → Compare
        values → Return expiry state
        If no deadline exists: Deadline check → Return False
        """
        if self.deadline is None:
            return False
        return self.deadline <= (time.monotonic() if now is None else now)
