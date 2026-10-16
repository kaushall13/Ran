"""Check deadline policy, remaining budgets, and stage errors.

Use explicit clock values when a check does not require the current time.

Flow: Policy and request supplied → Check budgets and deadlines → Check request expiry →
Check queue and engine timeout errors
"""
import time

import pytest

from inference.concurrency import AdmissionOutcome, QueueTimeout
from inference.request import InferenceRequest
from inference.timeout import (
    ExecutionTimeout,
    TimeoutPolicy,
    check,
    compute_deadline,
    remaining_s,
)


def test_policy_validation_and_loading() -> None:
    """Check invalid policy fields and limits on caller budgets.

    Flow: Invalid budgets supplied → Check ValueError → Load policy → Check priority and
    caller budgets → Check total budget cap
    """
    with pytest.raises(ValueError):
        TimeoutPolicy(total_budget_s=0)
    with pytest.raises(ValueError):
        TimeoutPolicy(per_priority={0: -1})
    p = TimeoutPolicy.from_dict(
        {"total_budget_s": 60.0, "per_priority": {"0": 10.0}, "max_total_s": 120.0}
    )
    assert p.budget_for(0) == 10.0
    assert p.budget_for(1) == 60.0
    assert p.budget_for(1, timeout_override_s=30.0) == 30.0
    assert p.budget_for(1, timeout_override_s=500.0) == 60.0  # smallest wins
    big = TimeoutPolicy(total_budget_s=200.0, max_total_s=120.0)
    assert big.budget_for(1) == 120.0  # capped


def test_override_disallowed() -> None:
    """Check disabled caller overrides and invalid override values.

    Flow: Disable overrides → Supply shorter caller budget → Check policy budget →
    Supply zero budget → Check ValueError
    """
    p = TimeoutPolicy(total_budget_s=60.0, allow_override=False)
    assert p.budget_for(1, timeout_override_s=5.0) == 60.0
    with pytest.raises(ValueError):
        TimeoutPolicy().budget_for(1, timeout_override_s=0)


def test_compute_deadline_is_absolute_and_capped() -> None:
    """Check absolute deadlines and remaining time after expiry.

    Flow: Policy and start time supplied → Compute deadline → Check initial budget →
    Advance time beyond deadline → Check negative remaining time
    """
    p = TimeoutPolicy(total_budget_s=60.0)
    t0 = time.monotonic()
    d = compute_deadline(p, priority=1, now=t0)
    assert d == pytest.approx(t0 + 60.0)
    assert remaining_s(d, now=t0) == pytest.approx(60.0)
    assert remaining_s(d, now=t0 + 61.0) < 0


def test_check_dispatch_vs_engine_reasons() -> None:
    """Check timeout reasons at dispatch and engine stages.

    Flow: Expired deadline supplied → Check QueueTimeout at dispatch → Check ExecutionTimeout
    at engine → Supply future deadline → Check remaining time
    """
    past = time.monotonic() - 1.0
    with pytest.raises(QueueTimeout) as qe:
        check(past, "dispatch")
    assert qe.value.reason == "queue_timeout"
    with pytest.raises(ExecutionTimeout) as ee:
        check(past, "engine")
    assert ee.value.reason == "execution_timeout"
    assert ee.value.stage == "engine"
    assert ee.value.reason == AdmissionOutcome.EXECUTION_TIMEOUT
    future = time.monotonic() + 10.0
    assert check(future, "engine") == pytest.approx(10.0, abs=0.5)


def test_deadline_flows_into_request() -> None:
    """Check that the policy and request use the same deadline calculation.

    Flow: Policy and start time supplied → Copy request with deadline → Compute policy
    deadline → Check equal deadlines and live request
    """
    p = TimeoutPolicy(total_budget_s=60.0)
    t0 = time.monotonic()
    req = InferenceRequest(prompt="hi").with_deadline(60.0, clock=lambda: t0)
    assert req.deadline == pytest.approx(compute_deadline(p, now=t0))
    assert not req.expired(now=t0)


def test_expired_before_dispatch_is_queue_timeout() -> None:
    """Reject an expired request at the dispatch boundary.

    Flow: Fixed clock supplied → Create request deadline → Reach deadline → Check expiry
    → Check QueueTimeout at dispatch
    """
    request = InferenceRequest(prompt="stale").with_deadline(0.01, clock=lambda: 10.0)
    assert request.expired(now=10.01)
    with pytest.raises(QueueTimeout):
        check(request.deadline, "dispatch", now=10.01)
