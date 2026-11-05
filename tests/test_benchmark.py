"""Check complete streaming measurements and saved run artifacts.

HTTP means Hypertext Transfer Protocol. GPU means graphics processing unit.
Use a controlled transport and hardware samples. These tests do not measure device performance.

Flow: Controlled stream supplied → Run measured workload → Read saved artifacts → Check
warmup exclusion, usage, timing labels, and unique identities
"""
import asyncio
import json

import httpx
import pytest

from benchmark.runner import (
    BenchmarkClient, _join_service_records, engine_metrics, load_experiment_config,
    read_engine_metrics_text, run_experiment,
)
from tests.test_api import settings


class TextStream(httpx.AsyncByteStream):
    """Yield text deltas, usage, and an end marker with controlled delays.

    Flow: Stream created → Yield first text → Wait → Yield second text and usage → Yield end marker
    """
    async def __aiter__(self):
        """Yield complete events through the byte transport.

        Flow: First text yielded → Delay awaited → Remaining events yielded
        """
        yield b'data: {"text":"a"}\n\n'
        await asyncio.sleep(0.002)
        yield b'data: {"text":"b"}\n\ndata: {"usage":{"prompt_tokens":3,"completion_tokens":2}}\n\n'
        yield b'data: [DONE]\n\n'


def controls(tmp_path):
    """Build a small valid benchmark configuration.

    Flow: Test directory supplied → Set conservative controls → Return configuration
    """
    return {"output_dir": str(tmp_path), "warmup_requests": 1, "duration_s": 0.1,
            "max_requests": 2, "workload": {"name": "simple", "count": 2, "max_tokens": 8}}


def test_complete_stream_run_and_unique_artifacts(tmp_path, monkeypatch):
    """Save controlled measurements without including warmup in rates.

    Flow: Fake environment and samples selected → Run two experiments → Read artifacts →
    Check identities, usage, timings, and warmup exclusion
    """
    async def respond(request):
        """Return a complete controlled gateway stream.

        Flow: Request received → Return text stream and request identity
        """
        return httpx.Response(200, stream=TextStream(), headers={"X-Request-Id": "a" * 32})

    async def samples(stop, interval_s, *, on_sample=None):
        """Return one controlled hardware sample within the run.

        Flow: Sampler starts → Supply known sample → Wait for stop → Return sample list
        """
        sample = {"time_monotonic_s": 1.0, "used_mib": None, "total_mib": None,
                  "temp_c": None, "thermal_throttle": False}
        if on_sample:
            on_sample(sample)
        await stop.wait()
        return [sample]

    monkeypatch.setattr("benchmark.runner.capture_environment", lambda *args: {"python": "test"})
    monkeypatch.setattr("benchmark.runner.capture_model_revision", lambda *args: {"revision": "test"})
    monkeypatch.setattr("benchmark.runner.sample_during_run", samples)
    cfg = controls(tmp_path)
    first = asyncio.run(run_experiment(cfg, transport=httpx.MockTransport(respond)))
    second = asyncio.run(run_experiment(cfg, transport=httpx.MockTransport(respond)))
    assert first != second
    rows = [json.loads(line) for line in (first / "requests.jsonl").read_text().splitlines()]
    result = json.loads((first / "summary.json").read_text())
    manifest = json.loads((first / "manifest.json").read_text())
    assert len(rows) == 3 and sum(row["warmup"] for row in rows) == 1
    assert result["throughput"]["completed_requests"] == 2
    assert result["throughput"]["output_tokens_per_s"] > 0
    assert all(row["first_output_ms"] is not None and row["completion_tokens"] == 2 for row in rows)
    assert all(len(row["chunk_gaps_ms"]) == 1 and row["engine_tpot_ms"] is None for row in rows)
    assert manifest["run_id"] == rows[0]["run_id"] and manifest["run_status"] == "completed"
    assert (first / "samples.jsonl").exists()


def test_gateway_join_keeps_server_delivery_fields(tmp_path, monkeypatch):
    """Join delivery measurements by the benchmark request identity.

    Flow: Gateway request arrives → Matching service record written → Benchmark run completes → Delivery fields checked
    """
    from telemetry.metrics import record_outcome

    service = settings(tmp_path)
    monkeypatch.setattr("benchmark.runner.load_service_config", lambda _: service)
    monkeypatch.setattr("benchmark.runner.capture_environment", lambda *args: {"python": "test"})
    monkeypatch.setattr("benchmark.runner.capture_model_revision", lambda *args: {"revision": "test"})

    async def samples(stop, interval_s, *, on_sample=None):
        """Return no hardware samples for the controlled runner.

        Flow: Sampler starts → Wait for stop → Return an empty sample list
        """
        await stop.wait()
        return []

    async def respond(request):
        """Write one matching service record and return a complete stream.

        Flow: Benchmark request received → Read identity headers → Write delivery record → Return stream
        """
        if request.url.path == "/generate":
            record_outcome(service.telemetry_path, {
                "run_id": request.headers["x-benchmark-run-id"],
                "client_request_id": request.headers["x-benchmark-request-id"],
                "outcome": "completed", "requested_outcome": "completed",
                "max_send_ms": 4.5, "response_started": True,
                "response_completed": True,
            })
            return httpx.Response(200, stream=TextStream())
        return httpx.Response(200, json={"active": {}, "runtime": "vllm", "engine_version": "test"})

    monkeypatch.setattr("benchmark.runner.sample_during_run", samples)
    cfg = controls(tmp_path)
    cfg["warmup_requests"] = 0
    cfg["max_requests"] = 1
    directory = asyncio.run(run_experiment(cfg, transport=httpx.MockTransport(respond)))
    row = json.loads((directory / "requests.jsonl").read_text().splitlines()[0])
    assert row["max_send_ms"] == 4.5
    assert row["response_started"] is True
    assert row["response_completed"] is True
    assert row["outcome"] == "completed"


def test_gateway_join_waits_for_matching_service_record(tmp_path):
    """Wait for the gateway's terminal record without reading older rows.

    Flow: Old service row saved → Matching row appended later → Join returns only the current identity
    """
    path = tmp_path / "service.jsonl"
    path.write_text(json.dumps({"run_id": "older", "client_request_id": "other"}) + "\n")
    offset = path.stat().st_size
    expected = {"client-1"}

    async def append_record():
        await asyncio.sleep(0.04)
        with path.open("ab") as target:
            target.write(json.dumps({
                "run_id": "current", "client_request_id": "client-1",
                "response_completed": True,
            }).encode() + b"\n")

    async def run():
        writer = asyncio.create_task(append_record())
        result = await _join_service_records(path, offset, "current", expected)
        await writer
        return result

    assert asyncio.run(run()) == {
        "client-1": {
            "run_id": "current", "client_request_id": "client-1",
            "response_completed": True,
        },
    }


@pytest.mark.parametrize("changes", [{"duration_s": True}, {"concurrency": 0},
    {"rate_rps": float("nan")}, {"sample_interval_s": 0.01}, {"base_url": "https://example.com"},
    {"thresholds": {"max_error_fraction": 2}}, {"allow_software_thermal_slowdown": 1},
    {"unknown": 1}])
def test_invalid_controls_fail_before_dispatch(tmp_path, changes):
    """Reject invalid benchmark settings before network work starts.

    Flow: Invalid controls supplied → Configuration checked → ValueError checked
    """
    with pytest.raises(ValueError):
        load_experiment_config({**controls(tmp_path), **changes})


def test_warmup_failure_is_saved(tmp_path, monkeypatch):
    """Preserve a failed warmup without starting measured load.

    Flow: Backend rejection supplied → Warmup fails → Run artifacts saved → Failure and empty
    measured window checked
    """
    async def respond(request):
        """Return a controlled backend outage.

        Flow: Request received → Return backend failure response
        """
        return httpx.Response(503, json={"reason": "backend_error"})

    monkeypatch.setattr("benchmark.runner.capture_environment", lambda *args: {})
    monkeypatch.setattr("benchmark.runner.capture_model_revision", lambda *args: {})
    path = asyncio.run(run_experiment(controls(tmp_path), transport=httpx.MockTransport(respond)))
    result = json.loads((path / "summary.json").read_text())
    row = json.loads((path / "requests.jsonl").read_text().splitlines()[0])
    assert result["stop_reason"] == "warmup_failed" and result["throughput"] is None
    assert row["outcome"] == "backend_error" and row["first_output_ms"] is None


def test_sampler_failure_preserves_requests(tmp_path, monkeypatch):
    """Save measured requests when the hardware sampler fails.

    Flow: Complete stream supplied → Sampler fails → Runner saves artifacts → Check failure and records
    """
    async def respond(request):
        """Return controlled text for measured requests.

        Flow: Request received → Return complete stream
        """
        return httpx.Response(200, stream=TextStream())

    async def fail_samples(*args, **kwargs):
        """Raise a controlled sampler error.

        Flow: Sampling starts → Raise runtime error
        """
        raise RuntimeError("sample unavailable")

    monkeypatch.setattr("benchmark.runner.capture_environment", lambda *args: {})
    monkeypatch.setattr("benchmark.runner.capture_model_revision", lambda *args: {})
    monkeypatch.setattr("benchmark.runner.sample_during_run", fail_samples)
    with pytest.raises(RuntimeError, match="failed run saved"):
        asyncio.run(run_experiment(controls(tmp_path), transport=httpx.MockTransport(respond)))
    directory = next(tmp_path.iterdir())
    manifest = json.loads((directory / "manifest.json").read_text())
    result = json.loads((directory / "summary.json").read_text())
    assert manifest["run_status"] == "failed" and result["stop_reason"] == "sampler_error"
    assert result["outcomes"]["completed"] == 2
    assert len((directory / "requests.jsonl").read_text().splitlines()) == 3


def test_engine_metrics_keep_labels_and_missing_values(tmp_path):
    """Keep finite aggregate engine values without fabricating unavailable metrics.

    Flow: Metric text supplied → Read snapshot → Check labels and finite values → Close client
    """
    async def run():
        """Read a controlled metrics endpoint through the benchmark client.

        Flow: Client prepared → Read aggregate metrics → Close transports → Return snapshot
        """
        async def respond(request):
            """Return finite and unavailable metric values.

            Flow: Metrics requested → Return controlled metric text
            """
            return httpx.Response(200,text='vllm:num_requests_running{model_name="test"} 2\nvllm:missing NaN\n')
        client=BenchmarkClient(load_experiment_config(controls(tmp_path)), "a" * 32, httpx.MockTransport(respond))
        try:
            return await engine_metrics(client)
        finally:
            await client.close()
    assert asyncio.run(run()) == [{"name":"vllm:num_requests_running","labels":'{model_name="test"}',"value":2.0}]


def test_engine_metric_text_reader_rejects_compression_and_oversize(tmp_path, monkeypatch):
    """Reject encoded and oversized metrics before parsing their body."""
    async def check(response):
        async def respond(request):
            return response
        client = BenchmarkClient(load_experiment_config(controls(tmp_path)), "b" * 32,
                                 httpx.MockTransport(respond))
        try:
            return await read_engine_metrics_text(client)
        finally:
            await client.close()

    assert asyncio.run(check(httpx.Response(
        200, stream=httpx.ByteStream(b"metrics"),
        headers={"Content-Encoding": "gzip"}))) is None
    monkeypatch.setattr("benchmark.runner.MAX_ENGINE_METRICS_BYTES", 8)
    assert asyncio.run(check(httpx.Response(200, content=b"0123456789"))) is None


def test_engine_metric_text_reader_uses_total_deadline(tmp_path, monkeypatch):
    """Stop a streamed metrics read when its total deadline expires."""
    monkeypatch.setattr("benchmark.runner.ENGINE_METRICS_TIMEOUT_S", 0.01)

    class SlowStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            await asyncio.sleep(0.05)
            yield b"vllm:num_requests_running 0\n"

    async def respond(request):
        return httpx.Response(200, stream=SlowStream())

    async def check():
        client = BenchmarkClient(load_experiment_config(controls(tmp_path)), "c" * 32,
                                 httpx.MockTransport(respond))
        try:
            return await read_engine_metrics_text(client)
        finally:
            await client.close()

    assert asyncio.run(check()) is None


@pytest.mark.parametrize("invalid", [False, True])
def test_service_records_benchmark_identity_and_warmup(tmp_path, invalid):
    """Retain benchmark identity and warmup markers for valid and invalid service input.

    Flow: Controlled service opened → Marked request sent → Read final record → Check identity and timing boundaries
    """
    from fastapi.testclient import TestClient
    from inference.api import create_app
    from tests.fakes import FakeEngine
    cfg=settings(tmp_path)
    with TestClient(create_app(cfg,client=FakeEngine())) as client:
        response=client.post("/generate",json={"prompt":"" if invalid else "hi","stream":True},
            headers={"X-Benchmark-Run-Id":"a"*32,"X-Benchmark-Request-Id":"b"*32,"X-Benchmark-Warmup":"1"})
        assert response.status_code == (422 if invalid else 200)
    row=json.loads(cfg.telemetry_path.read_text().splitlines()[0])
    assert row["run_id"] == "a"*32 and row["client_request_id"] == "b"*32 and row["warmup"] is True
    assert row["record_kind"] == "service"
    if not invalid:
        assert row["queue_wait_ms"] == 0 and row["first_output_ms"] is not None
        assert row["arrival_monotonic_s"] <= row["dispatched_monotonic_s"] <= row["first_output_monotonic_s"] <= row["finished_monotonic_s"]
