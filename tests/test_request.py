"""Check request defaults, input fields, and deadline helpers.

Use controlled clock values for deadline checks.

Flow: Request inputs supplied → Check defaults and invalid fields → Check deadline and expiry
"""
import pytest

from inference.request import InferenceRequest, TokenCapacityError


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


def test_request_preserves_existing_positional_field_order() -> None:
    """Keep sampling and trace in their original positional fields.

    Flow: Create request with legacy positional fields → Check copied mappings → Check new count default
    """
    sampling = {"temperature": 0.2}
    trace = {"trace_id": "trace-1"}
    request = InferenceRequest("hello", 1, "tenant", 16, None, "request-1", 10.0,
                               None, sampling, trace)
    assert request.sampling == sampling
    assert request.trace == trace
    assert request.prompt_tokens is None


def test_with_deadline_and_expiry() -> None:
    """Check deadline expiry with explicit clock values.

    Flow: Fixed clock supplied → Create deadline → Check before deadline → Check at deadline
    → Check request without deadline
    """
    request = req().with_deadline(0.05, clock=lambda: 10.0)
    assert not request.expired(now=10.0)
    assert request.expired(now=10.05)
    assert not req().expired(now=10.05)


def test_token_cost_uses_counted_prompt_and_requested_output():
    """Calculate one reservation and check both model and service limits.

    Flow: Counted request created → Prompt and output cost calculated → Context and service limits checked → Cost returned or stable error raised
    """
    request = InferenceRequest(prompt="hello", prompt_tokens=12, max_tokens=8)
    assert request.token_cost == 20
    assert InferenceRequest(prompt="hi", prompt_tokens=0, max_tokens=8).token_cost == 8
    assert request.check_token_capacity(20, 20) == 20
    assert request.check_token_capacity(20, 20, max_prompt_tokens=12) == 20
    with pytest.raises(TokenCapacityError) as prompt:
        request.check_token_capacity(20, 20, max_prompt_tokens=11)
    assert prompt.value.reason == "context_length_exceeded"
    with pytest.raises(TokenCapacityError) as context:
        request.check_token_capacity(19, 20)
    assert context.value.reason == "context_length_exceeded"
    with pytest.raises(TokenCapacityError) as service:
        request.check_token_capacity(20, 19)
    assert service.value.reason == "request_token_limit"
    with pytest.raises(ValueError):
        InferenceRequest(prompt="hello").token_cost
    with pytest.raises(ValueError, match="max_prompt_tokens"):
        request.check_token_capacity(20, 20, max_prompt_tokens=True)


@pytest.mark.parametrize("count", [True, -1, 1.5])
def test_request_rejects_invalid_prompt_token_count(count):
    """Reject boolean, negative, and fractional prompt counts.

    Flow: Invalid count supplied → Request validation runs → ValueError checked
    """
    with pytest.raises(ValueError, match="prompt_tokens"):
        InferenceRequest(prompt="hello", prompt_tokens=count).validate()
