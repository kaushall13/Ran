"""Check service input, response errors, streaming, and final records.

Use a controlled backend. Inspect terminal records independently from response status.

Flow: Controlled service configured → Valid and invalid requests sent → Response and cleanup
state checked → Final records checked
"""
import json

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
    assert [r["outcome"] for r in rows(cfg)] == ["completed"]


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
