"""Check local engine control attachment and cancellation barriers.

Use a controlled engine state. Check late arrival rejection after cancellation.

Flow: Controlled engine and scheduler supplied → Control attached to either middleware state
→ Abort ordering and late arrival rejection checked
"""
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from runtimes.control import attach_control


class Core:
    """Record scheduler pause and resume operations.

    Flow: Scheduler operation list initialized → Pause and resume calls recorded → Test checks
    operation order
    """

    def __init__(self):
        """Create an empty scheduler operation list.

        Flow: Scheduler object created → Empty operation list stored
        """
        self.calls = []

    async def pause_scheduler_async(self, **kwargs):
        """Record the non-destructive scheduler barrier settings.

        Flow: Pause settings supplied → Pause operation and settings recorded
        """
        self.calls.append(("pause", kwargs))

    async def resume_scheduler_async(self):
        """Record scheduler resumption after the abort barrier.

        Flow: Resume called → Resume operation recorded
        """
        self.calls.append(("resume", {}))


class Engine:
    """Record request-specific aborts and expose a controlled scheduler.

    Flow: Abort list and scheduler created → Request identities recorded on abort → Test checks
    abort identity
    """

    def __init__(self):
        """Create abort records and a scheduler control object.

        Flow: Engine object created → Empty abort list stored → Controlled scheduler created
        """
        self.calls, self.engine_core = [], Core()

    async def abort(self, request_id):
        """Record the engine request identity supplied for cancellation.

        Flow: Request identity supplied → Identity appended to abort list
        """
        self.calls.append(request_id)


@pytest.mark.parametrize("stack_exists", [False, True])
def test_control_attaches_before_or_after_stack_build(stack_exists):
    """Attach control to either middleware state. Confirm abort ordering and reject a late arrival.

    Flow: Engine application created → Optional middleware stack built → Control attached →
    Abort requested → Confirmation, mapped identity, and scheduler order checked → Late arrival
    rejected → Empty active state checked
    """
    app, engine = FastAPI(), Engine()
    app.state.engine_client = engine
    if stack_exists:
        app.middleware_stack = app.build_middleware_stack()
    attach_control(app, "vllm")
    request_id = uuid.uuid4().hex
    with TestClient(app) as client:
        info = client.get("/_control/info").json()
        response = client.post("/_control/abort", json={"request_id": request_id,
                                                           "instance_id": info["instance_id"]})
        assert response.json() == {"protocol": 2, "runtime": "vllm",
                                   "instance_id": info["instance_id"],
                                   "request_id": request_id, "confirmed": True}
        assert info["protocol"] == 2
        assert engine.calls == [f"cmpl-{request_id}-0"]
        assert engine.engine_core.calls == [("pause", {"mode": "keep", "clear_cache": False}), ("resume", {})]
        assert client.post("/v1/completions", headers={"X-Request-Id": request_id}, json={}).status_code == 409
        assert client.get("/_control/info").json()["active"] == {}


@pytest.mark.parametrize("body", [b'[]', b'null', b'123', b'{bad', b'{"request_id":true}'])
def test_control_rejects_invalid_abort_body(body):
    """Reject malformed abort input before changing engine state.

    Flow: Invalid body supplied → Abort requested → Check status 422 and unchanged engine state
    """
    app, engine = FastAPI(), Engine()
    app.state.engine_client = engine
    attach_control(app, "vllm")
    with TestClient(app) as client:
        response = client.post("/_control/abort", content=body, headers={"Content-Type": "application/json"})
        assert response.status_code == 422
        assert engine.calls == []
        assert engine.engine_core.calls == []


def test_wrong_adapter_identity_does_not_change_engine_state():
    """Reject an abort from another adapter instance before engine state changes.

    Flow: Adapter identity read → Wrong identity supplied → Conflict returned → Engine and tombstone state remain unchanged
    """
    app, engine = FastAPI(), Engine()
    app.state.engine_client = engine
    attach_control(app, "vllm")
    request_id = uuid.uuid4().hex
    with TestClient(app) as client:
        response = client.post("/_control/abort", json={"request_id": request_id,
                                                          "instance_id": "0" * 32})
        assert response.status_code == 409
        assert engine.calls == []
        assert engine.engine_core.calls == []
        assert client.post("/v1/completions", headers={"X-Request-Id": request_id},
                           json={}).status_code == 404


def test_generation_rejects_wrong_adapter_header_before_tracking():
    """Reject a managed generation request from a replaced adapter before engine work.

    Flow: Adapter identity created → Wrong identity header supplied → Conflict returned → Active request state remains empty
    """
    app, engine = FastAPI(), Engine()
    app.state.engine_client = engine
    attach_control(app, "vllm")
    with TestClient(app) as client:
        response = client.post("/v1/completions",
                               headers={"X-Request-Id": uuid.uuid4().hex,
                                        "X-Control-Instance-Id": "0" * 32}, json={})
        assert response.status_code == 409
        assert client.get("/_control/info").json()["active"] == {}
        assert engine.calls == []
