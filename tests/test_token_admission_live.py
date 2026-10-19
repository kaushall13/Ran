"""Check native count parity and token ownership against one running engine.

HTTP means Hypertext Transfer Protocol. GPU means graphics processing unit.
Set RUN_LIVE_SERVICE=1 to enable these tests. Run one engine at a time.
These checks establish behavior. They do not establish performance.

Flow: One live service selected → Native count checked → Generation and token limits exercised →
Final records and released capacity checked
If live checks are disabled: Tests skipped
"""
import asyncio
import os

import httpx
import pytest

from inference.config import load_service_config
from tests.test_live_service import ENGINE, SERVICE, terminal_record, wait_idle

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE_SERVICE") != "1", reason="live service is opt-in")


def _native_count(client: httpx.Client, runtime: str, model: str, prompt: str) -> int:
    """Return a checked count from the selected engine endpoint.

    Flow: Runtime and prompt received → Native route selected → Count and token list checked → Count returned
    """
    path = "/tokenize" if runtime == "vllm" else "/v1/tokenize"
    response = client.post(f"{ENGINE}{path}", json={
        "model": model, "prompt": prompt, "add_special_tokens": True,
    })
    assert response.is_success, response.text
    result = response.json()
    assert type(result.get("count")) is int
    assert isinstance(result.get("tokens"), list)
    assert len(result["tokens"]) == result["count"]
    assert all(type(token) is int and token >= 0 for token in result["tokens"])
    return result["count"]


def _context_boundary_prompt(client: httpx.Client, runtime: str, model: str, target: int) -> str:
    """Build text with an exact native count in at most sixteen adjustments.

    Flow: Target count received → Repeated text counted → Repetition count adjusted → Exact prompt returned or test failed
    """
    repetitions = max(1, target)
    for _ in range(16):
        prompt = "x " * repetitions
        count = _native_count(client, runtime, model, prompt)
        if count == target:
            return prompt
        repetitions = max(1, round(repetitions * target / max(count, 1)))
    pytest.fail(f"could not build an exact {target}-token prompt in 16 adjustments")


def test_native_count_matches_engine_usage():
    """Check raw, Unicode, whitespace, special-token, prefix, and near-context count parity.

    Flow: Read service identity → Count fixed prompts natively → Generate one token per prompt →
    Compare admission count, native count, and engine usage → Wait for idle state
    """
    cfg = load_service_config(os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml"))
    short = "A short sentence for token counting."
    shared = "A stable shared prefix describes a compact local inference test. " * 80
    prompts = [
        short,
        "  keep   repeated whitespace\n and tabs\t.",
        "Unicode: café 東京 ☕ naïve façade.",
        "Literal special-token text: <|im_start|>assistant<|im_end|>",
        shared + "Question A: name the subject.",
        shared + "Question B: state the main fact.",
    ]
    prompt_limit = cfg.model.get("max_prompt_tokens", cfg.model["max_model_len"] - 1)
    with httpx.Client(timeout=60, trust_env=False) as client:
        prompts.append(_context_boundary_prompt(
            client, cfg.runtime, cfg.model["served_model_name"], prompt_limit))
        for prompt in prompts:
            expected = _native_count(client, cfg.runtime, cfg.model["served_model_name"], prompt)
            response = client.post(f"{SERVICE}/generate", json={"prompt": prompt, "max_tokens": 1})
            assert response.status_code == 200, response.text
            usage = response.json().get("usage") or {}
            assert usage.get("prompt_tokens") == expected
            record = terminal_record(response.json()["request_id"])
            assert record["admission_prompt_tokens"] == expected
            assert record["prompt_tokens"] == expected
            assert record["admission_count_method"] == f"{cfg.runtime}_native_tokenize"
        wait_idle(client)


def test_live_context_boundaries():
    """Accept exact context fit and reject context and engine input overflow before dispatch.

    Flow: Read context and prompt limits → Accept exact context fit → Reject context overflow → Reject engine input overflow → Check no dispatch and idle state
    """
    cfg = load_service_config(os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml"))
    prompt_limit = min(cfg.model["max_model_len"] - 1,
                       cfg.model.get("max_prompt_tokens", cfg.model["max_model_len"] - 1))
    output_limit = cfg.model["max_model_len"] - prompt_limit
    assert output_limit <= cfg.max_output_tokens
    with httpx.Client(timeout=60, trust_env=False) as client:
        prompt = _context_boundary_prompt(client, cfg.runtime,
            cfg.model["served_model_name"], prompt_limit)
        exact = client.post(f"{SERVICE}/generate", json={"prompt": prompt, "max_tokens": output_limit})
        assert exact.status_code == 200, exact.text
        exact_record = terminal_record(exact.json()["request_id"])
        assert exact_record["token_cost"] == cfg.model["max_model_len"]
        overflow = client.post(f"{SERVICE}/generate", json={"prompt": prompt, "max_tokens": output_limit + 1})
        assert overflow.status_code == 422
        assert overflow.json()["reason"] == "context_length_exceeded"
        overflow_record = terminal_record(overflow.json()["request_id"])
        assert overflow_record["dispatched_monotonic_s"] is None
        assert overflow_record["reserved_tokens"] is None
        engine_prompt_limit = cfg.model.get("max_prompt_tokens")
        if engine_prompt_limit is not None and engine_prompt_limit < cfg.model["max_model_len"] - 1:
            prompt = _context_boundary_prompt(client, cfg.runtime,
                cfg.model["served_model_name"], engine_prompt_limit + 1)
            engine_overflow = client.post(f"{SERVICE}/generate", json={
                "prompt": prompt, "max_tokens": 1,
            })
            assert engine_overflow.status_code == 422
            assert engine_overflow.json()["reason"] == "context_length_exceeded"
            engine_record = terminal_record(engine_overflow.json()["request_id"])
            assert engine_record["dispatched_monotonic_s"] is None
            assert engine_record["reserved_tokens"] is None
        wait_idle(client)


def test_live_token_pressure_and_cleanup():
    """Keep two context-valid requests below the token budget and confirm queueing or expiry.

    Flow: Build two individually valid costly requests → Submit concurrently → Check bounded peak and queue evidence → Wait for zero ownership
    """
    cfg = load_service_config(os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml"))
    prompt_target = cfg.model["max_model_len"] - cfg.max_output_tokens

    async def run():
        """Send both costly requests while collecting their final records.

        Flow: Build prompt → Submit both requests → Check records and peak reservation
        """
        with httpx.Client(timeout=60, trust_env=False) as sync_client:
            prompt = _context_boundary_prompt(sync_client, cfg.runtime,
                cfg.model["served_model_name"], prompt_target)
        async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
            tasks = [client.post(f"{SERVICE}/generate", json={
                "prompt": prompt, "max_tokens": cfg.max_output_tokens,
            }) for _ in range(2)]
            responses = await asyncio.gather(*tasks)
            assert all(response.status_code in (200, 504) for response in responses)
            records = [terminal_record(response.json()["request_id"]) for response in responses]
            assert all(record["token_cost"] <= cfg.admission.max_tokens_in_flight for record in records)
            assert any(record["outcome"] == "queue_timeout"
                       or (record["queue_wait_ms"] is not None and record["queue_wait_ms"] > 0)
                       for record in records)
            health = (await client.get(f"{SERVICE}/health")).json()["admission"]
            assert health["peak_reserved_tokens"] <= cfg.admission.max_tokens_in_flight
            assert health["reserved_tokens_in_flight"] <= cfg.admission.max_tokens_in_flight

    asyncio.run(run())
    with httpx.Client(timeout=60, trust_env=False) as client:
        wait_idle(client)


def test_live_token_release_after_cancellation():
    """Return token capacity after confirmed cancellation and admit a replacement request.

    Flow: Long stream starts → Client closes stream → Abort confirmation recorded → Token ownership reaches zero → Replacement request completes
    """
    with httpx.Client(timeout=60, trust_env=False) as client:
        with client.stream("POST", f"{SERVICE}/generate", json={
            "prompt": "Write a very long numbered list of distinct facts.",
            "max_tokens": 512, "stream": True,
        }) as response:
            assert response.status_code == 200
            request_id = response.headers["X-Request-Id"]
            for line in response.iter_lines():
                if line.startswith("data:") and '"text"' in line:
                    break
        wait_idle(client)
        record = terminal_record(request_id)
        assert record["outcome"] == "cancelled" and record["abort_confirmed"] is True
        assert client.get(f"{SERVICE}/health").json()["admission"]["reserved_tokens_in_flight"] == 0
        replacement = client.post(f"{SERVICE}/generate", json={"prompt": "2 + 2 =", "max_tokens": 8})
        assert replacement.status_code == 200
        wait_idle(client)
