"""Check real output and cleanup against an explicitly started local service.

HTTP means Hypertext Transfer Protocol. GPU means graphics processing unit.
Set RUN_LIVE_SERVICE=1 to enable these tests. Run one engine at a time.
These checks establish behavior. They do not establish performance.

Flow: Live checks explicitly enabled → One running engine service selected → Real requests
sent → Output, overload, deadlines, and cleanup checked
If live checks are disabled: Tests skipped
"""
import asyncio
import json
import os
import time

import httpx
import pytest
from inference.config import load_service_config

pytestmark = pytest.mark.skipif(os.getenv("RUN_LIVE_SERVICE") != "1", reason="live service is opt-in")
SERVICE = os.getenv("LIVE_SERVICE_URL", "http://127.0.0.1:8000")
ENGINE = os.getenv("LIVE_ENGINE_URL", "http://127.0.0.1:8001")


def terminal_record(request_id):
    """Read the unique final record for a live request. Wait for the asynchronous record write.

    Flow: Service record path loaded → Records polled within deadline → Matching identity
    selected → Unique final record returned
    If no record arrives: Fail test
    """
    cfg = load_service_config(os.getenv("LIVE_SERVICE_CONFIG", "configs/service.yaml"))
    deadline = time.monotonic() + cfg.cleanup_timeout_s + 1
    while time.monotonic() < deadline:
        if cfg.telemetry_path.exists():
            records = [json.loads(line) for line in cfg.telemetry_path.read_text().splitlines()]
            matches = [record for record in records if record["request_id"] == request_id]
            if matches:
                assert len(matches) == 1
                return matches[0]
        time.sleep(0.01)
    pytest.fail("live request lacks a unique terminal record")


def wait_idle(client):
    """Wait for automatic recovery and require confirmed backend readiness.

    Flow: Health state polled → Zero intake, request, queue, token, and recovery counts checked → Readiness checked once → Empty engine state checked → Return
    If work remains: Continue polling health without triggering retries
    If deadline expires: Fail test
    """
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        health = client.get(f"{SERVICE}/health").json()
        recovery = health["recovery"]
        if (health["admission"]["in_flight"] == health["admission"]["queued"]
                == health["admission"]["reserved_tokens_in_flight"]
                == health["admission"]["intake_in_flight"]
                == health["abort_pending"] == recovery["pending"]
                == recovery["exhausted"] == recovery["retained_tokens"] == 0
                and recovery["registration_failures"] == 0
                and recovery["worker_state"] == "running"):
            assert client.get(f"{SERVICE}/ready").status_code == 200
            if client.get(f"{ENGINE}/_control/info").json()["active"] == {}:
                return
        time.sleep(0.05)
    pytest.fail("engine cleanup or admission release did not complete")


def test_real_output_and_stream():
    """Return nonempty real model output through both service response modes.

    Flow: Readiness checked → Plain generation requested → Nonempty output checked → Stream
    requested → End marker checked → Idle resources checked
    """
    with httpx.Client(timeout=60, trust_env=False) as client:
        assert client.get(f"{SERVICE}/ready").status_code == 200
        response = client.post(f"{SERVICE}/generate", json={"prompt": "The capital of France is", "max_tokens": 16})
        assert response.status_code == 200 and response.json()["text"].strip()
        response = client.post(f"{SERVICE}/generate", json={"prompt": "Count: 1, 2,", "max_tokens": 16, "stream": True})
        assert response.status_code == 200 and "[DONE]" in response.text
        wait_idle(client)


def test_real_deadline_and_disconnect_abort():
    """Expire active generation, then close a stream. Confirm scheduler cleanup and a successful replacement request.

    Flow: Long generation expires → Timeout and confirmed abort record checked → Idle state
    checked → Stream closed after text → Cancellation confirmation checked → Replacement
    generation checked
    """
    with httpx.Client(timeout=60, trust_env=False) as client:
        response = client.post(f"{SERVICE}/generate", json={"prompt": "Write a long numbered list of 500 facts.",
                               "max_tokens": 512, "timeout_s": 2.0})
        assert response.status_code == 504 and response.json()["reason"] == "execution_timeout"
        record = terminal_record(response.json()["request_id"])
        assert record["dispatched_monotonic_s"] is not None and record["abort_confirmed"] is True
        wait_idle(client)
        with client.stream("POST", f"{SERVICE}/generate", json={"prompt": "Write a long list of numbers.",
                           "max_tokens": 512, "stream": True}) as response:
            assert response.status_code == 200
            request_id = response.headers["X-Request-Id"]
            for line in response.iter_lines():
                if line.startswith("data:") and '"text"' in line:
                    break
        wait_idle(client)
        record = terminal_record(request_id)
        assert record["outcome"] == "cancelled" and record["abort_confirmed"] is True
        response = client.post(f"{SERVICE}/generate", json={"prompt": "2 + 2 =", "max_tokens": 8})
        assert response.status_code == 200 and response.json()["text"]


def test_real_overload_and_queue_expiry():
    """Exceed configured active and queue limits with concurrent requests. Check rejection headers and final resource counts.

    Flow: Concurrent request test runs → Rejection headers and queue expiry checked → Idle
    service and engine state checked
    """
    async def run():
        """Send concurrent long requests and collect their terminal responses.

        Flow: Fourteen long requests sent → Responses collected → Overload and retry headers checked
        → Queue expiry checked → Permitted statuses checked
        """
        async with httpx.AsyncClient(timeout=60, trust_env=False) as client:
            tasks = [client.post(f"{SERVICE}/generate", json={"prompt": f"Write 500 numbered facts. Request {i}.",
                      "max_tokens": 512}) for i in range(14)]
            responses = await asyncio.gather(*tasks)
            rejected = [r for r in responses if r.status_code == 429]
            assert rejected and all("Retry-After" in r.headers for r in rejected)
            assert any(r.status_code == 504 and r.json()["reason"] == "queue_timeout" for r in responses)
            assert all(r.status_code in (200, 429, 504) for r in responses)
    asyncio.run(run())
    with httpx.Client(timeout=60, trust_env=False) as client:
        wait_idle(client)
