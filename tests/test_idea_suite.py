"""Check fixed benchmark coverage, saved failures, and conservative comparisons.

HTTP means Hypertext Transfer Protocol. JSON means JavaScript Object Notation.
Controlled streams establish behavior. They do not measure model performance.
Flow: Supply controlled streams → Run fixed cases → Inspect artifacts → Check comparison guards and missing measurements
"""
import asyncio
import copy
import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

from benchmark.idea_suite import compare_suites, incomplete_upload, load_suite, run_suite, summarize_rows, summarize_run
from benchmark.metrics import summarize
from benchmark.runner import BenchmarkClient, load_experiment_config, run_experiment
from benchmark.workloads import build_cases
from inference.config import load_service_config


class CompleteStream(httpx.AsyncByteStream):
    """Supply one complete text event with actual-count test values.

    Flow: Stream opened → Yield text, usage, and terminal event
    """
    async def __aiter__(self):
        """Yield a complete controlled response.

        Flow: Reader requests bytes → Yield events with known usage → End stream
        """
        yield b'data: {"text":"42"}\n\ndata: {"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\ndata: [DONE]\n\n'


@pytest.fixture
def controlled(monkeypatch):
    """Replace host sampling with explicit test metadata and shorten arrival windows.

    Flow: Load fixed suite → Shorten test windows → Install controlled environment and sampler → Return controls
    """
    cfg = load_suite("configs/idea_benchmark.yaml")
    cfg.pop("expanded_cases")
    cfg["repeats"] = 2
    cfg["profiles"][0]["duration_s"] = cfg["profiles"][1]["duration_s"] = 2
    cfg["profiles"][2].update(rate_rps=1000, duration_s=0.03, max_outstanding=100)
    env = {"platform": "test", "python": "3.12", "packages": {"httpx": "1"},
           "engine_environment": {"python": "3.12", "packages": {"vllm": "1", "torch": "1"}},
           "gpu": {"device_index": 0, "name": "test-device", "driver_version": "1", "total_mib": 8192}}
    monkeypatch.setattr("benchmark.runner.capture_environment", lambda *args: copy.deepcopy(env))
    monkeypatch.setattr("benchmark.runner.capture_model_revision", lambda *args: {"config_hash": "a", "tensor_metadata_hash": "b"})

    async def samples(stop, interval_s, *, on_sample=None):
        """Return a known memory value and missing power measurement.

        Flow: Sampler starts → Record controlled values → Wait for stop → Return sample
        """
        sample = {"used_mib": 100, "total_mib": 8192, "temp_c": 30, "power_w": None, "utilization_pct": 10}
        on_sample(sample)
        await stop.wait()
        return [sample]

    monkeypatch.setattr("benchmark.runner.sample_during_run", samples)
    return cfg


def test_fixed_cases_and_expansion():
    """Keep all ten cases deterministic and keep equal-size prefix controls explicit.

    Flow: Build cases with two seeds → Compare order and content → Check prefix control and expansion errors
    """
    suite = load_suite("configs/idea_benchmark.yaml")
    cases = build_cases({"cases": suite["cases"]}, 1)
    assert cases == build_cases({"cases": suite["cases"]}, 999)
    assert len(cases) == 10 and len({case["case_id"] for case in cases}) == 10
    assert [case["max_tokens"] for case in cases] == [8, 32, 64, 48, 32, 256, 256, 64, 64, 64]
    assert len(cases[7]["prompt"]) == len(cases[9]["prompt"])
    assert cases[7]["prompt"] != cases[9]["prompt"]
    assert "Copy the following source text four times" in cases[6]["prompt"]
    with pytest.raises(ValueError, match="case_id"):
        build_cases({"cases": [suite["cases"][0]] * 2}, 1)
    with pytest.raises(ValueError, match="character limits"):
        build_cases({"cases": [{"case_id": "large", "prompt": "x" * 100, "prompt_repeat": 10000, "max_tokens": 1}]}, 1)
    assert len(build_cases({"name": "simple", "count": 3}, 1)) == 3


def test_suite_normalizes_effective_defaults():
    """Retain effective runner defaults in checked controls and profiles.

    Flow: Remove optional controls → Load suite → Check explicit defaults
    """
    suite = load_suite("configs/idea_benchmark.yaml")
    suite.pop("expanded_cases")
    suite["controls"] = {}
    checked = load_suite(suite)
    assert checked["controls"]["warmup_requests"] == 2
    assert checked["controls"]["request_timeout_s"] == 30
    assert checked["profiles"][0]["max_outstanding"] == 8


def test_successful_suite_and_comparison(controlled, tmp_path):
    """Exercise all profiles and compare saved repeats without pooling their latency.

    Flow: Serve controlled output → Run six profiles → Read artifacts → Check coverage, null values, and comparison guards
    """
    async def respond(request):
        """Return engine identity or a complete gateway stream.

        Flow: Request received → Select control or generation response → Return controlled data
        """
        if request.url.path == "/_control/info":
            return httpx.Response(200, json={"protocol": 2, "runtime": "vllm",
                                              "instance_id": "a" * 32,
                                              "engine_version": "1", "active": {}})
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            from inference.config import load_service_config
            model_name = load_service_config("configs/service.yaml").model["served_model_name"]
            return httpx.Response(200, json={"data": [{"id": model_name}]})
        if request.url.path == "/generate":
            return httpx.Response(200, stream=CompleteStream())
        return httpx.Response(404)

    directory = asyncio.run(run_suite(controlled, label="test", output_dir=str(tmp_path),
                                     transport=httpx.MockTransport(respond)))
    data = json.loads((directory / "suite.json").read_text())
    assert data["status"] == "completed" and len(data["runs"]) == 6
    assert [run["scheduled_count"] for run in data["runs"]] == [10, 10, 30, 10, 10, 30]
    assert all(run["metrics"]["outcomes"]["excluded_warmup"] == 0 for run in data["runs"])
    assert data["runs"][0]["metrics"]["completion_tokens"]["sum"] == 20
    assert data["runs"][0]["metrics"]["upload_ms"]["n"] == 0
    assert data["runs"][0]["metrics"]["upload_ms"]["p10"] is None
    assert data["runs"][0]["hardware"]["power_w"]["n"] == 0
    assert data["runs"][0]["context_check"]["known_requests"] == 10
    assert data["settings"]["recovery"] == {
        "max_retries": 5, "initial_delay_s": 0.25, "max_delay_s": 4.0,
    }
    assert data["settings"]["request"]["send_stall_s"] == 2.0
    delivery = data["runs"][0]["metrics"]["delivery"]
    assert delivery["known_requests"] == 0
    assert delivery["max_send_ms"]["p50"] is None
    assert data["aggregate"]["sequential"]["metrics.total_ms.p50"]["known_repeats"] == 2
    assert "p10/p50/p90" in (directory / "report.md").read_text()
    assert "| sequential | arithmetic | 2 |" in (directory / "report.md").read_text()
    comparison = compare_suites(data, copy.deepcopy(data))
    assert comparison["compatible"]
    assert comparison["metrics"]["sequential"]["throughput.requests_per_s"]["relative_change_pct"] == 0
    assert comparison["metrics"]["sequential"]["metrics.outcomes.failed"]["relative_change_pct"] is None
    baseline = copy.deepcopy(data)
    current = copy.deepcopy(data)
    baseline["aggregate"]["sequential"]["metrics.total_ms.p50"]["median"] = 100
    current["aggregate"]["sequential"]["metrics.total_ms.p50"]["median"] = 80
    current["aggregate"]["sequential"]["metrics.completion_tokens.sum"]["median"] = 15
    comparison = compare_suites(baseline, current)
    assert comparison["metrics"]["sequential"]["metrics.total_ms.p50"]["relative_change_pct"] == -20
    tokens = comparison["metrics"]["sequential"]["metrics.completion_tokens.sum"]
    assert tokens["before"]["median"] == 20 and tokens["after"]["median"] == 15
    changed = copy.deepcopy(data)
    changed["settings"]["request"]["max_upload_s"] = 3
    comparison = compare_suites(data, changed)
    assert comparison["compatible"] and comparison["setting_changes"]["request.max_upload_s"]["after"] == 3
    for field in ("case_hash", "schedule_hash", "measurement_protocol", "identity"):
        changed = {**data, field: None}
        assert not compare_suites(data, changed)["compatible"]
    missing = copy.deepcopy(data)
    missing["identity"]["device"]["name"] = None
    assert not compare_suites(missing, missing)["compatible"]


def test_failure_keeps_partial_evidence(controlled, tmp_path):
    """Retain warmup failure artifacts and stop incomplete normal profiles.

    Flow: Reject generation → Run suite → Catch failure → Check saved status, error, and first run
    """
    async def respond(request):
        """Return a controlled outage for all requests.

        Flow: Request received → Return backend error
        """
        return httpx.Response(503, json={"reason": "backend_error"})

    with pytest.raises(RuntimeError, match="failed suite saved"):
        asyncio.run(run_suite(controlled, label="failed", output_dir=str(tmp_path),
                              transport=httpx.MockTransport(respond)))
    data = json.loads(next(tmp_path.glob("*/suite.json")).read_text())
    assert data["status"] == "failed" and len(data["runs"]) == 1
    assert data["runs"][0]["stop_reason"] == "warmup_failed"
    assert Path(data["runs"][0]["manifest"]).exists()
    assert data["runs"][0]["metrics"]["total_ms"]["p50"] is None


def test_failures_and_unknown_usage_stay_visible():
    """Exclude failed timing from completion timing without hiding failure counts.

    Flow: Supply completion and rejection → Summarize rows → Check successful percentile and missing usage
    """
    summary = summarize_rows([{"case_id": "a", "outcome": "completed", "total_ms": 10},
                              {"case_id": "b", "outcome": "queue_full", "total_ms": 2}])
    assert summary["total_ms"]["p50"] == 10
    assert summary["failed_total_ms"]["p50"] == 2
    assert summary["outcomes"]["counts"] == {"completed": 1, "queue_full": 1}
    assert summary["completion_tokens"]["sum"] is None


def test_delivery_summary_keeps_failed_writes_and_unknowns_separate():
    """Summarize known delivery attempts without counting missing values as zero.

    Flow: Completed, failed, and unknown rows supplied → Delivery coverage summarized → Durations and outcomes checked
    """
    result = summarize_rows([
        {"outcome": "completed", "max_send_ms": 4.0,
         "response_started": True, "response_completed": True},
        {"outcome": "abort_unconfirmed", "requested_outcome": "slow_consumer",
         "max_send_ms": 12.0, "response_started": True, "response_completed": False},
        {"outcome": "queue_full"},
    ])
    delivery = result["delivery"]
    assert delivery["known_requests"] == 2
    assert delivery["measured_requests"] == 3
    assert delivery["max_send_ms"]["n"] == 2
    assert delivery["failed_max_send_ms"]["p50"] == 12.0
    assert delivery["response_started"] == 2
    assert delivery["response_completed"] == 1
    assert delivery["slow_consumer"] == 1


def test_cancelled_suite_keeps_evidence_and_cancellation(controlled, tmp_path, monkeypatch):
    """Save progress without converting caller cancellation into an ordinary error.

    Flow: Cancel the first run → Await suite → Check cancellation and saved active-run evidence
    """
    async def cancel(*args, **kwargs):
        """Cancel the controlled run before it creates artifacts.

        Flow: Run starts → Raise caller cancellation
        """
        raise asyncio.CancelledError()

    monkeypatch.setattr("benchmark.idea_suite.run_experiment", cancel)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(run_suite(controlled, label="cancelled", output_dir=str(tmp_path)))
    data = json.loads(next(tmp_path.glob("*/suite.json")).read_text())
    assert data["status"] == "failed" and data["error"].startswith("CancelledError")
    assert data["active_run"] == {"profile": "sequential", "repeat": 1}


def test_command_help():
    """Exercise the public command without starting an engine.

    Flow: Invoke help option → Read command output → Check comparison and protection options
    """
    result = subprocess.run([sys.executable, "scripts/benchmark_ideas.py", "--help"],
                            capture_output=True, text=True, timeout=10, check=True)
    assert "--compare" in result.stdout and "--protection" in result.stdout


def test_upload_probe_reads_early_response_without_finishing_body():
    """Read a timeout response while the server waits for an incomplete body.

    Flow: Start local server → Read one body fragment → Reply before body completion → Check probe status and close server
    """
    async def run():
        """Exercise the probe through a real local socket.

        Flow: Open local listener → Run incomplete upload → Check transmitted headers → Close listener
        """
        received = []
        finished = asyncio.Event()

        async def reply(reader, writer):
            """Return an early timeout without waiting for another upload fragment.

            Flow: Read headers and first chunk → Save input → Send timeout response → Close connection
            """
            try:
                headers = await reader.readuntil(b"\r\n\r\n")
                fragment = await reader.readexactly(10)
                received.append((headers, fragment))
                writer.write(b"HTTP/1.1 408 Request Timeout\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                await writer.drain()
            finally:
                writer.close()
                await writer.wait_closed()
                finished.set()

        server = await asyncio.start_server(reply, "127.0.0.1", 0)
        async with server:
            result = await incomplete_upload("127.0.0.1", server.sockets[0].getsockname()[1], 2)
            await asyncio.wait_for(finished.wait(), 2)
        assert result["passed"] and result["status"] == 408
        assert result["content_length_sent"] is False
        assert b"Transfer-Encoding: chunked" in received[0][0]
        assert b"Content-Length" not in received[0][0]
        assert received[0][1] == b'5\r\n{"pro\r\n'

    asyncio.run(run())


def test_token_metrics_keep_failed_counts_and_missing_usage_separate():
    """Summarize count timing without filling missing actual usage from admission counts.

    Flow: Supply completed, failed, and warmup records → Summarize counts → Check timing, coverage, and parity
    """
    rows = [
        {"case_id": "a", "outcome": "completed", "prompt_tokens": 3, "admission_prompt_tokens": 3,
         "requested_output_tokens": 8, "token_cost": 11, "reserved_tokens": 11, "tokenization_ms": 2},
        {"case_id": "b", "outcome": "completed", "prompt_tokens": 4, "admission_prompt_tokens": 5,
         "requested_output_tokens": 8, "token_cost": 13, "reserved_tokens": 13, "tokenization_ms": 4},
        {"case_id": "c", "outcome": "completed", "admission_prompt_tokens": 0,
         "requested_output_tokens": 8, "token_cost": 8, "reserved_tokens": 8},
        {"case_id": "d", "outcome": "queue_full", "admission_prompt_tokens": 9,
         "requested_output_tokens": 8, "token_cost": 17, "tokenization_ms": 100},
        {"case_id": "e", "outcome": "tokenization_timeout", "requested_output_tokens": 8, "tokenization_ms": 200},
        {"case_id": "warm", "outcome": "completed", "warmup": True, "tokenization_ms": 1000},
    ]
    metrics = summarize_rows(rows)
    assert metrics["tokenization_ms"]["n"] == 3
    assert [metrics["tokenization_ms"][f"p{q}"] for q in (10, 50, 90)] == [2, 4, 100]
    assert metrics["failed_tokenization_ms"]["n"] == 1
    assert metrics["failed_tokenization_ms"]["mean"] == 200
    assert metrics["tokenization_coverage"] == {
        "attempted": 5, "counted": 4, "failed": 1, "not_attempted": 0,
    }
    assert metrics["admission"]["admission_prompt_tokens"]["known_requests"] == 4
    assert metrics["admission"]["admission_prompt_tokens"]["measured_requests"] == 5
    assert metrics["admission"]["reserved_tokens"]["sum"] == 32
    assert metrics["prompt_tokens"]["sum"] == 7
    assert metrics["prompt_tokens"]["known_requests"] == 2
    assert metrics["admission_parity"] == {"completed_requests": 3, "known_pairs": 2, "missing_pairs": 1, "mismatches": 1}
    assert summarize(rows)["tokenization_ms"]["n"] == 3


def test_token_fields_join_and_old_record_fallback(controlled, tmp_path, monkeypatch):
    """Join service token measurements while preserving client output limits and timing boundaries.

    Flow: Return controlled output → Save new and old service records → Run benchmark → Check joins, manifest, and parity
    """
    service = load_service_config("configs/service.yaml")
    service.telemetry_path = tmp_path / "service.jsonl"
    monkeypatch.setattr("benchmark.runner.load_service_config", lambda path: service)
    cases = [{"case_id": "new", "prompt": "new", "max_tokens": 8},
             {"case_id": "old", "prompt": "old", "max_tokens": 16}]

    async def respond(request):
        """Write controlled service measurements for the request identity.

        Flow: Read generation input → Select service schema fields → Append matching record → Return actual usage
        """
        if request.url.path != "/generate":
            return httpx.Response(404)
        payload = json.loads(request.content)
        row = {"run_id": request.headers["X-Benchmark-Run-Id"],
               "client_request_id": request.headers["X-Benchmark-Request-Id"], "queue_wait_ms": 7,
               "upstream_ms": 8, "body_bytes": 100, "upload_ms": 0.2,
               "first_output_ms": 10000, "total_ms": 20000}
        if payload["prompt"] == "new":
            row.update(tokenization_ms=1.25, admission_prompt_tokens=4, admission_count_method="vllm_native_tokenize",
                       requested_output_tokens=8, token_cost=12, reserved_tokens=12)
        with service.telemetry_path.open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        return httpx.Response(200, stream=CompleteStream())

    directory = asyncio.run(run_experiment({"output_dir": str(tmp_path), "duration_s": 1,
        "max_requests": 2, "warmup_requests": 0, "workload": {"cases": cases}}, transport=httpx.MockTransport(respond)))
    rows = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
    new, old = rows
    assert new["tokenization_ms"] == 1.25 and new["admission_prompt_tokens"] == 4
    assert new["admission_count_method"] == "vllm_native_tokenize"
    assert new["token_cost"] == new["reserved_tokens"] == 12
    assert new["prompt_tokens"] == 3 and new["requested_output_tokens"] == 8
    assert old["requested_output_tokens"] == 16 and old["admission_prompt_tokens"] is None
    assert old["tokenization_ms"] is None and old["reserved_tokens"] is None
    assert all(row["queue_wait_ms"] == 7 and 0 <= row["first_output_ms"] < 1000 and row["total_ms"] < 1000 for row in rows)
    manifest = json.loads((directory / "manifest.json").read_text())
    assert manifest["settings"]["request"]["tokenization_timeout_s"] == service.tokenization_timeout_s
    assert manifest["settings"]["service"]["max_tokens_in_flight"] == service.admission.max_tokens_in_flight
    summary = summarize_run(directory, build_cases({"cases": cases}, 1))
    assert summary["admission_parity"]["known_pairs"] == 1
    assert summary["admission_parity"]["missing_pairs"] == 1
    assert summary["admission_parity"]["mismatch_cases"] == [{"case_id": "new", "admission_prompt_tokens": 4, "prompt_tokens": 3}]


def test_direct_benchmark_keeps_output_limit_without_counting():
    """Preserve direct-engine dispatch without adding a native count call.

    Flow: Open direct client → Dispatch one case → Inspect requested paths and output limit → Close transports
    """
    paths = []
    service = load_service_config("configs/service.yaml")

    async def respond(request):
        """Return generation output and record each transport path.

        Flow: Request received → Save path → Return complete stream
        """
        paths.append(request.url.path)
        if request.url.path == "/health":
            return httpx.Response(200)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": service.model["served_model_name"]}]})
        if request.url.path == "/_control/info":
            return httpx.Response(200, json={"protocol": 2, "runtime": "vllm",
                                              "instance_id": "c" * 32})
        return httpx.Response(200, stream=CompleteStream())

    async def run():
        """Send one bounded direct-engine request.

        Flow: Create client → Open transports → Send case → Return record → Close transports
        """
        client = BenchmarkClient(load_experiment_config({"endpoint": "engine"}), "direct", httpx.MockTransport(respond))
        try:
            await client.open()
            return await client.send({"case_id": "direct", "prompt": "Count", "max_tokens": 8, "priority": 1}, 0)
        finally:
            await client.close()

    row = asyncio.run(run())
    assert row.outcome == "completed" and row.requested_output_tokens == 8
    assert row.admission_prompt_tokens is None and row.tokenization_ms is None
    assert paths == ["/health", "/v1/models", "/_control/info", "/v1/completions"]
    assert "/tokenize" not in paths
