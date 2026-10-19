"""Check bounded request intake, service responses, streaming, and final records.

Use a controlled backend. Inspect terminal records independently from response status.

Flow: Controlled service configured → Bounded bodies read → Valid and invalid requests sent → Response, cleanup, and final intake fields checked
"""
import asyncio
import json
import threading

import httpx
import pytest
from fastapi.testclient import TestClient

from inference.api import create_app
from inference.config import load_service_config
from tests.fakes import FakeEngine


def settings(tmp_path):
    """Load default settings and direct records to the test directory.

    Flow: Default configuration loaded → Record path set to test directory → Settings returned
    """
    cfg = load_service_config("configs/service.yaml")
    cfg.telemetry_path = tmp_path / "requests.jsonl"
    return cfg


def rows(cfg):
    """Read final request records from the test output file.

    Flow: Record file read → Each line decoded → Final record list returned
    """
    return [json.loads(line) for line in cfg.telemetry_path.read_text().splitlines()]


def test_valid_json_reaches_backend(tmp_path):
    """Check schema resolution, backend dispatch, text output, and one completed record.

    Flow: Controlled service opened → Valid request sent → Output and single dispatch checked →
    Capacity checked → Completed record checked
    """
    cfg, engine = settings(tmp_path), FakeEngine()
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "hi"})
        assert response.status_code == 200
        assert response.json()["text"] == "hello"
        assert len(engine.requests) == 1
        assert client.get("/health").json()["admission"]["in_flight"] == 0
    record = rows(cfg)[0]
    assert record["outcome"] == "completed"
    assert response.json()["request_id"] == record["request_id"]
    assert record["body_bytes"] == len(response.request.content)


def test_trailing_slash_uses_bounded_generation_path(tmp_path):
    """Route the trailing-slash path through intake and normal generation.

    Flow: Valid body sent to trailing-slash path → Intake normalizes route → Backend receives request → Response and record identity checked
    """

    cfg, engine = settings(tmp_path), FakeEngine()
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate/", json={"prompt": "hi"})
    assert response.status_code == 200
    record = rows(cfg)[0]
    assert response.json()["request_id"] == record["request_id"]
    assert len(engine.requests) == 1


@pytest.mark.parametrize("body", [{"prompt": " "}, {"prompt": "x", "priority": True},
    {"prompt": "x", "priority": 3}, {"prompt": "x", "max_tokens": 0},
    {"prompt": "x", "max_tokens": 513}, {"prompt": "x", "timeout_s": -1},
    {"prompt": "x", "timeout_s": True},
    {"prompt": "x", "extra": 1}])
def test_invalid_input_has_field_error(tmp_path, body):
    """Reject invalid fields before dispatch and write one invalid input record.

    Flow: Controlled service opened → Invalid body sent → Field error checked → No dispatch
    checked → Invalid input record checked
    """
    cfg, engine = settings(tmp_path), FakeEngine()
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json=body)
        assert response.status_code == 422 and response.json()["detail"]
    assert not engine.requests
    assert [r["outcome"] for r in rows(cfg)] == ["invalid_input"]


def test_invalid_input_uses_intake_identity_and_measurements(tmp_path):
    """Use one request identity and record intake data for schema errors.

    Flow: Invalid request body sent → Intake context created → Schema check fails → Response and matching record checked
    """

    cfg, engine = settings(tmp_path), FakeEngine()
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "hi", "extra": True})
        assert response.status_code == 422
        record = rows(cfg)[0]
        assert response.json()["request_id"] == record["request_id"]
        assert record["body_bytes"] == len(response.request.content)
        assert record["upload_ms"] >= 0
        assert record["arrival_monotonic_s"] <= record["finished_monotonic_s"]
    assert not engine.requests


def test_intake_limits_body_before_schema_and_dispatch(tmp_path):
    """Reject a body above the byte limit before schema parsing or engine dispatch.

    Flow: Small body limit configured → Oversized body sent → HTTP 413 and intake record checked → No engine dispatch checked
    """

    cfg, engine = settings(tmp_path), FakeEngine()
    cfg.max_body_bytes = 8
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", content=b"123456789",
                               headers={"content-type": "application/json"})
        assert response.status_code == 413
        assert response.json()["reason"] == "body_too_large"
        assert response.headers["connection"] == "close"
    record = rows(cfg)[0]
    assert record["outcome"] == "body_too_large"
    assert record["body_bytes"] == 9
    assert response.json()["request_id"] == record["request_id"]
    assert not engine.requests


@pytest.mark.parametrize("oversized", [False, True])
def test_generation_without_content_length_uses_received_body_size(tmp_path, oversized):
    """Accept or reject a streamed request from its received byte count.

    Flow: Body fragments sent without length header → Service counts encoded bytes → Accept or reject → Record size and dispatch checked
    """

    cfg, engine = settings(tmp_path), FakeEngine()
    body = json.dumps({"prompt": "café ☕"}, ensure_ascii=False).encode("utf-8")
    cfg.max_body_bytes = len(body) - 1 if oversized else len(body)
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", content=iter([body[:5], body[5:]]),
                               headers={"content-type": "application/json"})
        assert "content-length" not in response.request.headers
        assert response.status_code == (413 if oversized else 200)
        assert client.get("/health").json()["admission"]["intake_in_flight"] == 0
    records = rows(cfg)
    assert len(records) == 1
    assert records[0]["body_bytes"] == len(body)
    assert records[0]["outcome"] == ("body_too_large" if oversized else "completed")
    assert len(engine.requests) == (0 if oversized else 1)
    if not oversized:
        assert engine.requests[0][0].prompt == "café ☕"


@pytest.mark.parametrize("timeout_s", [None, 0.005])
def test_upload_preserves_selected_priority_and_original_arrival(tmp_path, timeout_s):
    """Apply the selected request budget after upload without using another priority's budget.

    Flow: Unrelated short priority configured → Upload waits → Parse selected priority → Accept request or expire its caller deadline
    """

    async def run():
        """Upload two fragments and check dispatch against the original arrival time.

        Flow: Body starts → Delay next fragment → Parse body → Check deadline, outcome, and dispatch
        """

        cfg, engine = settings(tmp_path), FakeEngine()
        cfg.max_upload_s = 0.5
        cfg.timeouts.per_priority = {2: 0.001}
        body = json.dumps({"prompt": "x", "priority": 0, "timeout_s": timeout_s}).encode()

        async def upload():
            """Yield body fragments with a controlled upload delay.

            Flow: Yield first fragment → Wait → Yield final fragment
            """

            yield body[:5]
            await asyncio.sleep(0.02)
            yield body[5:]

        app = create_app(cfg, client=engine)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            response = await client.post("/generate", content=upload(),
                                         headers={"content-type": "application/json"})
        assert response.status_code == (200 if timeout_s is None else 504)
        record = rows(cfg)[0]
        assert record["upload_ms"] >= 10
        assert record["body_bytes"] == len(body)
        assert len(engine.requests) == (1 if timeout_s is None else 0)
        if timeout_s is not None:
            assert record["timeout_stage"] == "intake"
        assert app.state.service.controller.snapshot()["intake_in_flight"] == 0

    asyncio.run(run())


@pytest.mark.parametrize("body,statuses", [
    (b'{"prompt":', (422,)),
    (b"\xff", (400,)),
    (b"[" * 2000 + b"0" + b"]" * 2000, (400, 422)),
], ids=["invalid-json", "invalid-encoding", "excessive-nesting"])
def test_malformed_body_has_one_final_record(tmp_path, body, statuses):
    """Record malformed or deeply nested input before engine dispatch.

    Flow: Bounded malformed body uploaded → Framework rejects parsing → Check one final record and released intake
    """

    cfg, engine = settings(tmp_path), FakeEngine()
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", content=body, headers={"content-type": "application/json"})
        assert response.status_code in statuses
        assert client.get("/health").json()["admission"]["intake_in_flight"] == 0
    records = rows(cfg)
    assert len(records) == 1
    assert records[0]["outcome"] == "invalid_input"
    assert records[0]["status_code"] == response.status_code
    assert records[0]["body_bytes"] == len(body)
    assert not engine.requests


def test_cancellation_during_validation_record_writes_once(tmp_path, monkeypatch):
    """Finish an invalid-input record before cancellation can create another outcome.

    Flow: Validation fails → Record write waits → Cancel request → Finish original write → Check one outcome and released intake
    """

    import inference.api as api_module

    cfg = settings(tmp_path)
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    original_record = api_module.record_outcome

    def blocked_record(path, outcome):
        """Pause the validation record until the test releases it.

        Flow: Record starts → Signal test → Wait for release → Append record → Signal completion
        """

        started.set()
        try:
            assert release.wait(2)
            original_record(path, outcome)
        finally:
            finished.set()

    monkeypatch.setattr(api_module, "record_outcome", blocked_record)

    async def run():
        """Cancel the request during its record write and wait for cleanup.

        Flow: Start invalid request → Wait for writer → Cancel request → Release writer → Check final record
        """

        app = create_app(cfg, client=FakeEngine())
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            task = asyncio.create_task(client.post("/generate", json={"prompt": ""}))
            try:
                assert await asyncio.to_thread(started.wait, 2)
                task.cancel()
                await asyncio.sleep(0)
            finally:
                release.set()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2)
        assert await asyncio.to_thread(finished.wait, 2)
        assert app.state.service.controller.snapshot()["intake_in_flight"] == 0
        records = rows(cfg)
        assert len(records) == 1
        assert records[0]["outcome"] == "invalid_input"

    asyncio.run(run())


def test_readiness_checks_backend(tmp_path):
    """Make readiness false when the backend becomes unavailable.

    Flow: Initial readiness checked → Backend availability disabled → Failed readiness checked →
    Generation rejection checked
    """
    engine = FakeEngine()
    with TestClient(create_app(settings(tmp_path), client=engine)) as client:
        assert client.get("/ready").status_code == 200
        engine.available = False
        assert client.get("/ready").status_code == 503
        assert client.post("/generate", json={"prompt": "x"}).status_code == 503


def test_stream_failure_after_headers(tmp_path):
    """Keep stream status after headers and record the backend failure with one error event.

    Flow: Failing backend configured → Stream requested → Response status and error event
    checked → Missing end marker checked → Failure record checked
    """
    cfg = settings(tmp_path)
    with TestClient(create_app(cfg, client=FakeEngine(fail=True))) as client:
        response = client.post("/generate", json={"prompt": "x", "stream": True})
        assert response.status_code == 200
        assert "event: error" in response.text and "[DONE]" not in response.text
    assert [r["outcome"] for r in rows(cfg)] == ["backend_error"]


def test_execution_expiry_confirms_cleanup(tmp_path):
    """Expire active generation and return capacity only after confirmed cleanup.

    Flow: Delayed backend configured → Short deadline requested → Execution timeout checked →
    Engine cleanup and capacity checked → Single record checked
    """
    cfg, engine = settings(tmp_path), FakeEngine(delay=1)
    with TestClient(create_app(cfg, client=engine)) as client:
        response = client.post("/generate", json={"prompt": "x", "timeout_s": 0.02})
        assert response.status_code == 504 and response.json()["reason"] == "execution_timeout"
        assert not engine.active
        assert client.get("/health").json()["admission"]["in_flight"] == 0
    assert len(rows(cfg)) == 1


def test_uncertain_abort_retains_capacity_until_reconciliation(tmp_path):
    """Block dispatch after an uncertain abort. Restore capacity after later confirmation without another final record.

    Flow: Abort confirmation disabled → Generation expires → Retained capacity and blocked
    dispatch checked → Confirmation enabled → Readiness retry releases capacity → Final records
    checked
    """
    cfg, engine = settings(tmp_path), FakeEngine(delay=1, confirmed=False)
    with TestClient(create_app(cfg, client=engine)) as client:
        client.post("/generate", json={"prompt": "x", "timeout_s": 0.02})
        assert client.get("/health").json()["admission"]["in_flight"] == 1
        assert client.get("/ready").status_code == 503
        assert client.post("/generate", json={"prompt": "y"}).status_code == 503
        assert len(engine.requests) == 1
        engine.confirmed = True
        assert client.get("/ready").status_code == 200
        assert client.get("/health").json()["admission"]["in_flight"] == 0
    assert [r["outcome"] for r in rows(cfg)] == ["abort_unconfirmed", "backend_error"]



def test_abort_exception_keeps_readiness_false_and_capacity_owned(tmp_path):
    """Keep uncertain capacity when a readiness cleanup retry raises an error.

    Flow: Cancellation failure supplied → Request expires → Check unavailable readiness and retained slot → Close backend
    """
    class BrokenAbort(FakeEngine):
        """Raise an error instead of confirming request cancellation.

        Flow: Cancellation requested → Raise controlled backend error
        """
        async def cancel(self, handle):
            """Fail the explicit cleanup request.

            Flow: Handle received → Raise cancellation error
            """
            raise RuntimeError("controlled abort failure")

    cfg, engine = settings(tmp_path), BrokenAbort(delay=1)
    with TestClient(create_app(cfg, client=engine)) as client:
        client.post("/generate", json={"prompt": "x", "timeout_s": 0.02})
        assert client.get("/ready").status_code == 503
        assert client.get("/health").json()["admission"]["in_flight"] == 1
    assert not engine.available
    assert [row["outcome"] for row in rows(cfg)] == ["abort_unconfirmed"]


def test_shutdown_closes_client_when_readiness_raises(tmp_path):
    """Close the backend transport even when the shutdown readiness check fails.

    Flow: Failing readiness supplied → Service stops → Check propagated error and closed backend
    """
    class BrokenReady(FakeEngine):
        """Raise a controlled readiness error.

        Flow: Readiness requested → Raise backend error
        """
        async def ready(self):
            """Fail the readiness operation.

            Flow: Readiness called → Raise runtime error
            """
            raise RuntimeError("controlled readiness failure")

    engine = BrokenReady()
    with pytest.raises(RuntimeError, match="controlled readiness failure"):
        with TestClient(create_app(settings(tmp_path), client=engine)):
            assert engine.available
    assert not engine.available
