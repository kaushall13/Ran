"""Check request defaults, input fields, and deadline helpers.

Use controlled clock values for deadline checks.

Flow: Request inputs supplied → Check defaults and invalid fields → Check deadline and expiry
"""
import pytest

from inference.request import InferenceRequest


def req(prompt: str = "hi", priority: int = 1, **kw) -> InferenceRequest:
    """Create a request with supplied fields and test defaults.

    Flow: Prompt and priority supplied → Create InferenceRequest → Return request
    """
    return InferenceRequest(prompt=prompt, priority=priority, **kw)


def test_envelope_defaults_and_validation() -> None:
    """Check unique identifiers, default fields, and input errors.

    Flow: Two requests created → Check identifiers and defaults → Check valid input →
    Supply invalid fields → Check ValueError
    """
    r1, r2 = req(), req()
    assert r1.request_id != r2.request_id
    assert r1.tenant == "default" and r1.priority == 1
    r1.validate()
    with pytest.raises(ValueError):
        req(prompt="   ").validate()
    with pytest.raises(ValueError):
        req(priority=9).validate()
    with pytest.raises(ValueError):
        InferenceRequest(prompt="x", max_tokens=0).validate()


def test_with_deadline_and_expiry() -> None:
    """Check deadline expiry with explicit clock values.

    Flow: Fixed clock supplied → Create deadline → Check before deadline → Check at deadline
    → Check request without deadline
    """
    request = req().with_deadline(0.05, clock=lambda: 10.0)
    assert not request.expired(now=10.0)
    assert request.expired(now=10.05)
    assert not req().expired(now=10.05)
