"""Store one request identity, input, and deadline.

The service copies caller dictionaries before it dispatches a request.
A monotonic deadline belongs to this process only.

Flow: Request arrives → InferenceRequest created → Identity and arrival time recorded → Caller dictionaries copied →
Caller checks input and deadline → Native prompt count assigned → Cost checked → Admission → Runtime → Engine scheduler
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


class TokenCapacityError(ValueError):
    """Report a prompt and output request above a configured token limit.

    Flow: Cost checked → Context or service limit fails → Store stable reason → Raise input error
    """

    def __init__(self, reason: str, message: str) -> None:
        """Store one known capacity reason and its message.

        Flow: Reason and message received → Check allowed reason → Store reason → Initialize error
        """
        if reason not in ("context_length_exceeded", "request_token_limit"):
            raise ValueError("unknown token capacity reason")
        super().__init__(message)
        self.reason = reason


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
    prompt_tokens: int | None = None

    def __post_init__(self) -> None:
        """Copy caller dictionaries. Keep later caller changes outside this request.

        Flow: Caller dictionaries received → Copy nested sampling data → Copy nested trace data →
        Store separate dictionaries
        """
        object.__setattr__(self, "sampling", deepcopy(self.sampling))
        object.__setattr__(self, "trace", deepcopy(self.trace))

    def validate(self) -> "InferenceRequest":
        """Check the prompt, priority, and output limit. Raise ValueError for incorrect input.

        Flow: Request received → Check prompt → Check priority → Check output and prompt token
        counts → Check deadline → Return request
        If a field fails: Field check → Raise ValueError
        """
        if not isinstance(self.prompt, str) or not self.prompt.strip():
            raise ValueError("prompt must be non-empty")
        if type(self.priority) is not int or self.priority not in VALID_PRIORITIES:
            raise ValueError(f"priority must be one of {VALID_PRIORITIES}")
        if type(self.max_tokens) is not int or self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1")
        if self.prompt_tokens is not None and (type(self.prompt_tokens) is not int or self.prompt_tokens < 0):
            raise ValueError("prompt_tokens must be a nonnegative integer or None")
        if self.deadline is not None and not math.isfinite(self.deadline):
            raise ValueError("deadline must be finite")
        return self

    @property
    def token_cost(self) -> int:
        """Return prompt tokens plus the requested maximum output tokens.

        Flow: Request read → Require validated prompt count → Add output limit → Return reservation
        cost
        If the count is missing: Raise ValueError
        """
        self.validate()
        if self.prompt_tokens is None:
            raise ValueError("prompt_tokens must be known before admission")
        return self.prompt_tokens + self.max_tokens

    def check_token_capacity(self, context_limit: int, service_token_limit: int,
                             max_prompt_tokens: int | None = None) -> int:
        """Check request cost against prompt, model, and service token limits.

        Flow: Request and limits received → Check prompt limit → Calculate cost → Check both limits → Return cost
        On failure: Raise TokenCapacityError
        """
        if type(context_limit) is not int or context_limit < 1:
            raise ValueError("context_limit must be a positive integer")
        if type(service_token_limit) is not int or service_token_limit < 1:
            raise ValueError("service_token_limit must be a positive integer")
        if (max_prompt_tokens is not None
                and (type(max_prompt_tokens) is not int or max_prompt_tokens < 1)):
            raise ValueError("max_prompt_tokens must be a positive integer")
        cost = self.token_cost
        if max_prompt_tokens is not None and self.prompt_tokens > max_prompt_tokens:
            raise TokenCapacityError("context_length_exceeded",
                                     f"prompt tokens {self.prompt_tokens} exceed engine input limit "
                                     f"{max_prompt_tokens}")
        if cost > context_limit:
            raise TokenCapacityError("context_length_exceeded",
                                     f"request cost {cost} exceeds model context {context_limit}")
        if cost > service_token_limit:
            raise TokenCapacityError("request_token_limit",
                                     f"request cost {cost} exceeds service token limit {service_token_limit}")
        return cost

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
