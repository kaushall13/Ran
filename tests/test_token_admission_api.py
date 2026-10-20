"""Check token counting, pre-admission rejection, and service records.

HTTP means Hypertext Transfer Protocol. JSONL means one JSON record on each file line.

Flow: Test request received → Native count simulated → Capacity checked before admission →
Response and final record checked
"""
import json
import asyncio

from fastapi.testclient import TestClient

from inference.api import create_app
from tests.fakes import FakeEngine
from tests.test_api import settings


def _records(cfg):
    """Read all final service records from the configured file.

    Flow: Record file read → Lines decoded as JSON → Record list returned
    """
    return [json.loads(line) for line in cfg.telemetry_path.read_text().splitlines()]


def test_count_cost_and_reservation_are_recorded(tmp_path):
    """Record the native prompt count separately from engine-reported usage.

    Flow: Counted request sent → Generation completes → Admission and usage fields checked
    """
    cfg, engine = settings(tmp_path), FakeEngine()
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "alpha beta", "max_tokens": 4})
    assert response.status_code == 200
    row = _records(cfg)[0]
    assert engine.counts[0][0] == "alpha beta"
    assert row["admission_prompt_tokens"] == 2
    assert row["prompt_tokens"] == 2
    assert row["requested_output_tokens"] == 4
    assert row["token_cost"] == row["reserved_tokens"] == 6
    assert row["admission_count_method"] == "vllm_native_tokenize"
    assert row["tokenization_ms"] >= 0


def test_output_limit_rejects_before_token_count(tmp_path):
    """Reject an excessive output limit before the tokenizer request starts.

    Flow: Output limit exceeds service maximum → Request rejected → Count and generation remain unused
    """
    cfg, engine = settings(tmp_path), FakeEngine()
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={
            "prompt": "alpha", "max_tokens": cfg.max_output_tokens + 1,
        })
    assert response.status_code == 422
    assert not engine.counts and not engine.requests
    row = _records(cfg)[0]
    assert row["outcome"] == "invalid_input"
    assert row["tokenization_ms"] is None


def test_service_token_limit_rejects_before_admission(tmp_path):
    """Reject an over-budget request before it owns a request slot.

    Flow: Low token budget configured → Request counted → Request rejected → No slot or dispatch checked
    """
    cfg, engine = settings(tmp_path), FakeEngine()
    cfg.admission.max_tokens_in_flight = 2
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "alpha beta", "max_tokens": 2})
        assert client.get("/health").json()["admission"]["in_flight"] == 0
    assert response.status_code == 422
    assert response.json()["reason"] == "request_token_limit"
    assert not engine.requests
    row = _records(cfg)[0]
    assert row["token_cost"] == 4
    assert row["reserved_tokens"] is None


def test_context_limit_rejects_before_admission(tmp_path):
    """Reject prompt and output cost above model context before engine dispatch.

    Flow: Small context configured → Prompt counted → Context overflow returned → No dispatch checked
    """
    cfg, engine = settings(tmp_path), FakeEngine()
    cfg.model["max_model_len"] = 3
    cfg.max_output_tokens = 3
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "alpha beta", "max_tokens": 2})
    assert response.status_code == 422
    assert response.json()["reason"] == "context_length_exceeded"
    assert not engine.requests


def test_backend_prompt_limit_rejects_before_admission(tmp_path):
    """Reject input above the selected engine limit before admission.

    Flow: Lower engine prompt limit configured → Prompt counted → Input limit checked →
    Request rejected before dispatch
    """
    cfg, engine = settings(tmp_path), FakeEngine()
    cfg.model["max_prompt_tokens"] = 1
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "alpha beta", "max_tokens": 1})
    assert response.status_code == 422
    assert response.json()["reason"] == "context_length_exceeded"
    assert not engine.requests
    row = _records(cfg)[0]
    assert row["admission_prompt_tokens"] == 2
    assert row["reserved_tokens"] is None


def test_tokenizer_failure_returns_unavailable_before_admission(tmp_path):
    """Map native count failure to a service-unavailable response.

    Flow: Count failure configured → Request sent → HTTP 503 returned → No generation dispatched
    """
    cfg, engine = settings(tmp_path), FakeEngine(count_fail=True)
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "alpha"})
    assert response.status_code == 503
    assert response.json()["reason"] == "tokenizer_unavailable"
    assert not engine.requests
    assert _records(cfg)[0]["tokenization_ms"] >= 0


def test_tokenization_cap_records_stage_and_does_not_dispatch(tmp_path):
    """Stop native counting at its cap and report the tokenization timeout stage.

    Flow: Short count cap configured → Count exceeds cap → HTTP 504 returned → Stage and no dispatch checked
    """
    cfg, engine = settings(tmp_path), FakeEngine(count_delay=0.1)
    cfg.tokenization_timeout_s = 0.01
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "alpha"})
    assert response.status_code == 504
    assert response.json()["reason"] == "execution_timeout"
    assert _records(cfg)[0]["timeout_stage"] == "tokenization"
    assert not engine.requests


def test_disconnect_during_tokenization_cancels_count_and_records_once(tmp_path):
    """Cancel native counting after disconnect and release request intake once.

    Flow: Bounded body received → Native count starts → Client disconnects → Count task stops → One cancelled record checked
    """
    async def run():
        """Drive the ASGI request and disconnect after the fake count starts.

        Flow: Request body sent → Count starts → Disconnect sent → Cancellation and record checked
        """
        cfg, engine = settings(tmp_path), FakeEngine(count_delay=1.0)
        app = create_app(cfg, client=engine)
        body = json.dumps({"prompt": "alpha"}).encode()
        body_sent = False
        sent = []

        async def receive():
            """Return the body once and signal disconnect after counting begins.

            Flow: Body requested → Body returned once → Count starts → Disconnect returned
            """
            nonlocal body_sent
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": body, "more_body": False}
            while not engine.counts:
                await asyncio.sleep(0)
            return {"type": "http.disconnect"}

        async def send(message):
            """Store response messages emitted by the application.

            Flow: ASGI message received → Message added to test output
            """
            sent.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
            "http_version": "1.1", "method": "POST", "scheme": "http",
            "path": "/generate", "raw_path": b"/generate", "query_string": b"",
            "headers": [(b"content-type", b"application/json")],
            "server": ("test", 80), "client": ("test", 1),
        }
        async with app.router.lifespan_context(app):
            await app(scope, receive, send)
        assert not sent
        assert app.state.service.controller.snapshot()["intake_in_flight"] == 0
        assert not engine.requests
        assert [row["outcome"] for row in _records(cfg)] == ["cancelled"]

    asyncio.run(run())
