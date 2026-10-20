"""Check one real cleanup retry against the selected local engine.

HTTP means Hypertext Transfer Protocol. GPU means graphics processing unit.
Enable with RUN_LIVE_SERVICE=1. Run one engine and one gateway at a time.
The test forces one false client result, then uses the real abort endpoint.

Flow: Live check enabled → Real engine selected → First abort confirmation withheld → Recovery retries → Real confirmation releases capacity → Replacement request completes
"""
from __future__ import annotations

import json
import os
import time
import uuid

import httpx
import pytest
from fastapi.testclient import TestClient

from inference.client import EngineClient
from inference.config import load_service_config
from inference.recovery import RecoveryPolicy
from inference.api import create_app

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE_SERVICE") != "1", reason="live service is opt-in")


class FailFirstAbortClient(EngineClient):
    """Return one controlled false result before using the real engine abort.

    Flow: First abort received → Return false → Later abort received → Call real engine client
    """

    def __init__(self, config):
        """Create the real client and arm one false abort result.

        Flow: Service settings received → EngineClient created → One false result armed
        """
        super().__init__(config)
        self.fail_first_abort = True

    async def cancel(self, handle):
        """Withhold one client confirmation, then call the real abort path.

        Flow: Handle received → Return false once → Send later abort to the real engine
        """
        if self.fail_first_abort:
            self.fail_first_abort = False
            return False
        return await super().cancel(handle)


class DeclineAbortClient(EngineClient):
    """Decline service cleanup attempts and retain the last real request handle.

    Flow: Cleanup attempt received → Store request handle → Return false without engine confirmation
    """

    def __init__(self, config):
        """Create the real client with no automatic confirmation.

        Flow: Service settings received → EngineClient created → Empty request handle stored
        """
        super().__init__(config)
        self.last_handle = None

    async def cancel(self, handle):
        """Decline a cleanup attempt and keep its handle for explicit test cleanup.

        Flow: Handle received → Save handle → Return false
        """
        self.last_handle = handle
        return False


def test_real_engine_recovers_after_one_false_abort_result(tmp_path):
    """Recover one timed-out real generation after a controlled first false result.

    Flow: Real engine readiness checked → Long generation expires → First abort result is false → Recovery confirms cleanup → Capacity and replacement request checked
    """
    config_path = os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml")
    cfg = load_service_config(config_path)
    cfg.telemetry_path = tmp_path / "requests.jsonl"
    cfg.cleanup_timeout_s = 5.0
    cfg.recovery = RecoveryPolicy(max_retries=3, initial_delay_s=0.05, max_delay_s=0.1)
    client = FailFirstAbortClient(cfg)

    with TestClient(create_app(cfg, client=client)) as service:
        assert service.get("/ready").status_code == 200
        response = service.post("/generate", json={
            "prompt": "Write a long numbered list of 500 facts.",
            "max_tokens": 512,
            "timeout_s": 2.0,
        })
        assert response.status_code == 504
        request_id = response.json()["request_id"]
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            health = service.get("/health").json()
            recovery = health["recovery"]
            if recovery["recovered"] == 1 and recovery["pending"] == 0:
                break
            time.sleep(0.05)

        assert recovery["recovered"] == 1
        assert recovery["pending"] == recovery["retained_tokens"] == 0
        assert health["admission"]["in_flight"] == 0
        assert service.get("/ready").status_code == 200
        rows = [json.loads(line) for line in cfg.telemetry_path.read_text().splitlines()]
        request_rows = [row for row in rows if row["request_id"] == request_id]
        assert len(request_rows) == 1
        assert request_rows[0]["outcome"] == "abort_unconfirmed"
        assert request_rows[0]["dispatched_monotonic_s"] is not None

        replacement = service.post("/generate", json={"prompt": "2 + 2 =", "max_tokens": 8})
        assert replacement.status_code == 200


def test_real_engine_rejects_abort_from_another_instance():
    """Reject a valid request identity when the caller names another adapter instance.

    Flow: Real adapter identity read → Different identity sent → HTTP 409 returned → Active requests remain unchanged
    """
    cfg = load_service_config(os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml"))
    engine_url = cfg.base_url.removesuffix("/v1")
    with httpx.Client(timeout=8, trust_env=False) as engine:
        info = engine.get(f"{engine_url}/_control/info")
        assert info.status_code == 200
        identity = info.json()["instance_id"]
        wrong_identity = "0" * 32 if identity != "0" * 32 else "1" * 32
        active_before = info.json()["active"]
        response = engine.post(f"{engine_url}/_control/abort", json={
            "request_id": uuid.uuid4().hex,
            "instance_id": wrong_identity,
        })
        assert response.status_code == 409
        assert engine.get(f"{engine_url}/_control/info").json()["active"] == active_before


def test_real_engine_exhaustion_retains_service_capacity(tmp_path):
    """Keep admission capacity when all automatic confirmations return false.

    Flow: Real generation expires → Initial and retry confirmations fail → Capacity stays reserved → Matching manual cleanup leaves service gate closed
    """
    cfg = load_service_config(os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml"))
    cfg.telemetry_path = tmp_path / "requests.jsonl"
    cfg.cleanup_timeout_s = 5.0
    cfg.recovery = RecoveryPolicy(max_retries=2, initial_delay_s=0.05, max_delay_s=0.1)
    client = DeclineAbortClient(cfg)

    with TestClient(create_app(cfg, client=client)) as service:
        assert service.get("/ready").status_code == 200
        response = service.post("/generate", json={
            "prompt": "Write a long numbered list of 500 facts.",
            "max_tokens": 512,
            "timeout_s": 2.0,
        })
        assert response.status_code == 504
        request_id = response.json()["request_id"]
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            health = service.get("/health").json()
            if health["recovery"]["exhausted"] == 1:
                break
            time.sleep(0.05)

        recovery = health["recovery"]
        assert recovery["exhausted"] == recovery["pending"] == 1
        assert recovery["retained_tokens"] > 0
        assert health["admission"]["in_flight"] == 1
        assert service.get("/ready").status_code == 503
        blocked = service.post("/generate", json={"prompt": "Do not dispatch after exhaustion.",
                                  "max_tokens": 8})
        assert blocked.status_code == 503
        handle = client.last_handle
        assert handle is not None

        engine_url = cfg.base_url.removesuffix("/v1")
        with httpx.Client(timeout=8, trust_env=False) as engine:
            confirmation = engine.post(f"{engine_url}/_control/abort", json={
                "request_id": handle.request.request_id,
                "instance_id": handle.control_instance_id,
            })
            assert confirmation.status_code == 200
            assert confirmation.json()["confirmed"] is True
            assert engine.get(f"{engine_url}/_control/info").json()["active"] == {}

        record = [json.loads(line) for line in cfg.telemetry_path.read_text().splitlines()]
        request_records = [item for item in record if item["request_id"] == request_id]
        assert len(request_records) == 1
        assert request_records[0]["outcome"] == "abort_unconfirmed"
        assert service.get("/ready").status_code == 503

