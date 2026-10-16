"""Calculate one total request budget and check its deadline.

These functions check time at stage boundaries.
They do not stop engine work.
Phase 1 connects deadline checks to transport cancellation and engine cleanup.
Keep a monotonic deadline inside one process.
Send remaining durations across process boundaries.

Flow: Request priority and policy received → Select total budget → Set one deadline →
Compute remaining time → Cap queue budget → Check stage expiry
"""
from __future__ import annotations

import time
import math
from dataclasses import dataclass, field
from typing import Any

from .concurrency import AdmissionOutcome


class ExecutionTimeout(Exception):
    """Report expiry after admission. This error does not prove engine work stopped.

    Flow: Execution deadline passes → Caller creates stage error → Caller raises error → Service
    starts separate engine cleanup
    """

    def __init__(
        self,
        message: str = "execution exceeded deadline",
        reason: AdmissionOutcome = AdmissionOutcome.EXECUTION_TIMEOUT,
        stage: str = "engine",
    ):
        """Store execution expiry details. Engine cleanup requires a separate check.

        Flow: Message, reason, and stage received → Initialize exception message → Store reason →
        Store failed stage
        """
        super().__init__(message)
        self.reason = reason
        self.stage = stage


@dataclass
class TimeoutPolicy:
    """Store total request budgets and the service maximum.

    Flow: Caller supplies budgets → Store fields → Check finite positive limits → Select
    permitted request budget
    """

    total_budget_s: float = 120.0
    per_priority: dict[int, float] = field(default_factory=dict)
    max_total_s: float = 600.0
    allow_override: bool = True

    def __post_init__(self) -> None:
        """Reject nonfinite or nonpositive request budgets.

        Flow: Policy fields received → Check total budget → Check maximum budget → Check priority
        budgets → Accept policy
        If a value fails: Policy check → Raise ValueError
        """
        if not math.isfinite(self.total_budget_s) or self.total_budget_s <= 0:
            raise ValueError("total_budget_s must be > 0")
        if not math.isfinite(self.max_total_s) or self.max_total_s <= 0:
            raise ValueError("max_total_s must be > 0")
        for prio, budget in self.per_priority.items():
            if prio not in (0, 1, 2) or not math.isfinite(budget) or budget <= 0:
                raise ValueError(f"per_priority[{prio}] must be > 0")

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TimeoutPolicy":
        """Read total budgets, priority budgets, and the override rule from a mapping.

        Flow: Mapping received → Check override flag type → Convert total and priority budgets →
        Create checked policy → Return policy
        """
        if type(d.get("allow_override", True)) is not bool:
            raise ValueError("allow_override must be a boolean")
        return cls(
            total_budget_s=float(d.get("total_budget_s", 120.0)),
            per_priority={int(k): float(v) for k, v in d.get("per_priority", {}).items()},
            max_total_s=float(d.get("max_total_s", 600.0)),
            allow_override=bool(d.get("allow_override", True)),
        )

    def budget_for(self, priority: int, timeout_override_s: float | None = None) -> float:
        """Return the smallest permitted request budget. Apply the service maximum.

        Flow: Priority and optional override received → Select priority or default budget → Include
        permitted override → Apply service maximum → Return smallest budget
        If a permitted override fails: Duration check → Raise ValueError
        """
        candidates = [self.per_priority.get(priority, self.total_budget_s)]
        if self.allow_override and timeout_override_s is not None:
            if not math.isfinite(timeout_override_s) or timeout_override_s <= 0:
                raise ValueError("timeout_override_s must be > 0")
            candidates.append(timeout_override_s)
        return min(min(candidates), self.max_total_s)


def compute_deadline(
    policy: TimeoutPolicy,
    priority: int = 1,
    timeout_override_s: float | None = None,
    now: float | None = None,
    clock: Any = time.monotonic,
) -> float:
    """Return an absolute monotonic deadline for the request.

    Flow: Policy and priority received → Select supplied time or clock → Select request budget →
    Add budget → Return deadline
    """
    at = clock() if now is None else now
    return at + policy.budget_for(priority, timeout_override_s)


def remaining_s(deadline: float, now: float | None = None, clock: Any = time.monotonic) -> float:
    """Return the remaining budget in seconds. An expired deadline produces a negative value.

    Flow: Deadline received → Select supplied time or clock → Subtract current time from
    deadline → Return signed remaining duration
    """
    at = clock() if now is None else now
    return deadline - at


def check(
    deadline: float,
    stage: str,
    now: float | None = None,
    clock: Any = time.monotonic,
    min_remaining_s: float = 0.0,
) -> float:
    """Check the remaining budget at the specified stage. Raise the applicable timeout error if the budget has expired.

    Flow: Deadline and stage received → Calculate remaining time → Compare minimum budget →
    Return remaining duration
    If dispatch budget expires: Raise QueueTimeout
    If another stage budget expires: Raise ExecutionTimeout with stage
    """
    left = remaining_s(deadline, now, clock)
    if left <= min_remaining_s:
        if stage == "dispatch":
            from .concurrency import QueueTimeout

            raise QueueTimeout(f"deadline passed before {stage} ({left:.2f}s left)")
        raise ExecutionTimeout(f"deadline passed before {stage} ({left:.2f}s left)", stage=stage)
    return left


def queue_budget_s(deadline: float, queue_limit_s: float, *, now: float | None = None) -> float:
    """Return the smaller queue limit or remaining request budget. Preserve the original deadline.

    Flow: Deadline and queue limit received → Calculate remaining total budget → Select smaller
    value → Return queue budget without changing deadline
    """
    return min(queue_limit_s, remaining_s(deadline, now=now))
