"""Check frozen capacity workloads, sampling, and raw evidence rebuilding.

Flow: Supply bounded inputs → Load or sample capacity data → Verify exact saved evidence
"""
import asyncio
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import benchmark.capacity_suite as capacity
from telemetry.environment import hash_config


def reference_workload() -> dict:
    """Return the fixed reference configuration used by focused tests.

    Flow: Copy fixed controls → Add source and cycle count → Return independent mapping
    """
    return {
        "version": 1,
        "source_suite": "configs/idea_benchmark.yaml",
        "cycles": 4,
        "controls": deepcopy(capacity.FIXED_CONTROLS),
    }


def test_capacity_workload_freezes_ten_cases_and_four_cycles():
    """Import every historical case without changing its request fields.

    Flow: Reference configuration loaded → Cases expanded → Counts and fields checked
    """
    workload = capacity.load_capacity_workload(reference_workload())
    assert len(workload["cases"]) == 10
    assert workload["controls"]["concurrency"] == 8
    assert workload["controls"]["max_requests"] == 40
    assert len(workload["source_hash"]) == 64
    assert capacity.load_capacity_workload(workload) == workload


def test_capacity_workload_rejects_control_drift_and_boolean_numbers():
    """Reject settings that change the planned workload or imitate numeric values.

    Flow: Fixed configuration copied → One control changed → Validation error checked
    """
    for field, value in (("concurrency", 4), ("max_requests", 41),
                         ("admission_sample_interval_s", True)):
        source = reference_workload()
        source["controls"][field] = value
        with pytest.raises(ValueError, match="fixed values"):
            capacity.load_capacity_workload(source)
    source = reference_workload()
    source["cycles"] = 3
    with pytest.raises(ValueError, match="four cycles"):
        capacity.load_capacity_workload(source)


def test_capacity_aggregation_keeps_historical_default_profiles():
    """Aggregate the new profile only when its caller requests that profile.

    Flow: Capacity run supplied → Explicit profile aggregated → Historical defaults preserved
    """
    run = {"profile": "capacity", "metrics": {"value": 2},
           "throughput": {"output_tokens_per_s": 4.0}, "hardware": {}, "cases": {}}
    assert capacity.aggregate_runs([run]) == {
        "sequential": {}, "concurrent": {}, "overload": {},
    }
    aggregate = capacity.aggregate_runs([run], profiles=("capacity",))
    assert aggregate["capacity"]["throughput.output_tokens_per_s"]["median"] == 4.0


def test_admission_sampler_records_initial_and_final_power(tmp_path, monkeypatch):
    """Save bounded health and online power at both workload boundaries.

    Flow: Stable gateway sampled → Stop signalled → Final sample and summary checked
    """
    async def bounded(*_args, **_kwargs):
        return {"process_id": 12, "admission": {
            "in_flight": 1, "queued": 0, "reserved_tokens_in_flight": 10,
            "peak_reserved_tokens": 10, "token_head_blocked": False,
        }}

    monkeypatch.setattr(capacity, "_bounded_json", bounded)
    monkeypatch.setattr(capacity, "capture_power_state", lambda: {
        "line_status": "online", "method": "test",
    })
    async def immediate(function, *args):
        return function(*args)

    monkeypatch.setattr(capacity.asyncio, "to_thread", immediate)

    async def collect():
        stop = asyncio.Event()
        task = asyncio.create_task(capacity.sample_admission(
            "http://127.0.0.1:8000", 12, stop, tmp_path / "admission.jsonl",
            interval_s=0.01, power_interval_s=10.0,
        ))
        await asyncio.sleep(0.001)
        stop.set()
        return await task

    result = asyncio.run(collect())
    rows = [json.loads(line) for line in (tmp_path / "admission.jsonl").read_text().splitlines()]
    assert result == {"samples": 2, "power_samples": 2, "errors": 0, "stop_reason": None}
    assert rows[0]["final"] is False
    assert rows[1]["final"] is True
    assert all(row["power"]["line_status"] == "online" for row in rows)


def test_running_identity_checks_gateway_and_engine_capacity(monkeypatch):
    """Verify live admission limits and the bounded engine process argument.

    Flow: Live process data supplied → Configured capacities checked → Readback evidence returned
    """
    responses = iter([
        {"process_id": 12, "ok": True, "abort_pending": 0,
         "admission": {"max_in_flight": 4, "max_queued": 8, "max_intake": 16,
                       "max_tokens_in_flight": 32768, "in_flight": 0, "queued": 0,
                       "reserved_tokens_in_flight": 0},
         "recovery": {"worker_state": "running", "pending": 0, "retained_tokens": 0}},
        {"ready": True},
        {"process_id": 13, "instance_id": "engine", "active": {}},
    ])

    async def bounded(*_args, **_kwargs):
        return next(responses)

    monkeypatch.setattr(capacity, "_bounded_json", bounded)
    monkeypatch.setattr(capacity, "_read_engine_sequence", lambda process_id, size: 4)
    async def immediate(function, *args):
        return function(*args)

    monkeypatch.setattr(capacity.asyncio, "to_thread", immediate)
    service = SimpleNamespace(
        host="127.0.0.1", port=8000, base_url="http://127.0.0.1:8001/v1",
        admission=SimpleNamespace(max_in_flight=4, max_queued=8, max_intake=16,
                                  max_tokens_in_flight=32768),
        model={"max_num_seqs": 4},
    )
    result = asyncio.run(capacity._running_identity(service, 2.0, 65536))
    assert result["gateway_pid"] == 12
    assert result["engine_pid"] == 13
    assert result["engine_max_num_seqs"] == 4
    assert result["admission"]["max_in_flight"] == 4


def test_capacity_service_controls_reject_policy_drift():
    """Reject queue and deadline controls outside the fixed capacity policy.

    Flow: Fixed service supplied → Check controls → Change queue wait → Reject drift
    """
    service = SimpleNamespace(
        admission=SimpleNamespace(max_queued=8, max_intake=16, max_queue_wait_s=30.0),
        timeouts=SimpleNamespace(total_budget_s=60.0, max_total_s=60.0, allow_override=True),
    )
    capacity._check_service_controls(service)
    service.admission.max_queue_wait_s = 2.0
    with pytest.raises(ValueError, match="queue and deadline"):
        capacity._check_service_controls(service)


def test_native_token_precheck_records_context_cost(monkeypatch):
    """Count every prompt before load and retain its requested context cost.

    Flow: Cases supplied → Native counts returned → Context totals checked and saved
    """
    class Client:
        def __init__(self, _service):
            self.prompts = []

        async def open(self, **_kwargs):
            return None

        async def count_prompt_tokens(self, prompt, _timeout):
            self.prompts.append(prompt)
            return len(prompt)

        async def close(self):
            return None

    monkeypatch.setattr(capacity, "EngineClient", Client)
    service = SimpleNamespace(tokenization_timeout_s=2.0, model={"max_model_len": 16})
    counts = asyncio.run(capacity._count_cases(service, [
        {"case_id": "one", "prompt": "abcd", "max_tokens": 3},
        {"case_id": "two", "prompt": "xy", "max_tokens": 5},
    ]))
    assert counts == [
        {"case_id": "one", "prompt_tokens": 4, "requested_output_tokens": 3,
         "context_tokens": 7},
        {"case_id": "two", "prompt_tokens": 2, "requested_output_tokens": 5,
         "context_tokens": 7},
    ]


def test_admission_sampler_stops_on_gateway_identity_change(tmp_path, monkeypatch):
    """Cancel sampling when the running gateway process differs from the expected process.

    Flow: Changed process observed → Critical reason saved → Stop event set
    """
    async def bounded(*_args, **_kwargs):
        return {"process_id": 99, "admission": {}}

    monkeypatch.setattr(capacity, "_bounded_json", bounded)
    monkeypatch.setattr(capacity, "capture_power_state", lambda: {"line_status": "online"})
    async def immediate(function, *args):
        return function(*args)

    monkeypatch.setattr(capacity.asyncio, "to_thread", immediate)
    stop = asyncio.Event()
    result = asyncio.run(capacity.sample_admission(
        "http://127.0.0.1:8000", 12, stop, tmp_path / "admission.jsonl",
    ))
    row = json.loads((tmp_path / "admission.jsonl").read_text())
    assert stop.is_set()
    assert result["stop_reason"] == "gateway_identity_changed"
    assert row["critical"] == "gateway_identity_changed"


def test_admission_sampler_stops_when_power_state_is_unknown(tmp_path, monkeypatch):
    """Stop collection when power telemetry cannot confirm online operation.

    Flow: Health identity matches → Power state is unknown → Sampler records stop reason
    """
    async def bounded(*_args, **_kwargs):
        return {"process_id": 12, "admission": {}}

    monkeypatch.setattr(capacity, "_bounded_json", bounded)
    monkeypatch.setattr(capacity, "capture_power_state", lambda: {"line_status": "unknown"})

    async def immediate(function, *args):
        return function(*args)

    monkeypatch.setattr(capacity.asyncio, "to_thread", immediate)
    stop = asyncio.Event()
    path = tmp_path / "admission.jsonl"
    result = asyncio.run(capacity.sample_admission("http://127.0.0.1:8000", 12, stop, path))
    row = json.loads(path.read_text())
    assert result["stop_reason"] == "external_power_unknown"
    assert row["critical"] == "external_power_unknown"


def complete_fixture(tmp_path: Path) -> tuple[Path, dict]:
    """Create one contained suite with complete raw rows and sampled admission data.

    Flow: Freeze workload → Write one raw run → Write suite and samples → Return paths
    """
    workload = capacity.load_capacity_workload(reference_workload())
    suite_dir = tmp_path / "suite"
    raw_dir = suite_dir / "runs" / "raw"
    raw_dir.mkdir(parents=True)
    settings = {
        "runtime": "vllm", "engine": {"max_model_len": 4096, "max_num_seqs": 2},
        "admission": {"max_in_flight": 2, "max_queued": 8, "max_intake": 16,
                      "max_tokens_in_flight": 32768},
        "timeouts": {"total_budget_s": 60.0},
        "request": {}, "cleanup_timeout_s": 5.0, "recovery": {},
    }
    raw_settings = {
        "engine": settings["engine"], "service": settings["admission"],
        "timeouts": settings["timeouts"], "request": {},
    }
    rows = [
        {"case_id": workload["cases"][index % 10]["case_id"], "outcome": "completed",
         "warmup": index < 2, "prompt_tokens": 5 if index >= 2 else None,
         "admission_prompt_tokens": 5 if index >= 2 else None,
         "requested_output_tokens": workload["cases"][index % 10]["max_tokens"] if index >= 2 else None,
         "response_started": index >= 2,
         "response_completed": index >= 2,
         "completion_tokens": 2 if index >= 2 else None}
        for index in range(42)
    ]
    (raw_dir / "requests.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    workload_hash = hash_config({"cases": workload["cases"]})
    manifest = {
        "run_id": "raw", "workload_hash": workload_hash, "workload": workload["cases"],
        "started_monotonic_s": 10.0, "finished_monotonic_s": 20.0,
        "settings": raw_settings, "model": {}, "environment": {},
    }
    (raw_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (raw_dir / "summary.json").write_text("{}", encoding="utf-8")
    gpu_sample = {"used_mib": 100.0, "total_mib": 1000.0, "temp_c": 50.0,
                  "thermal_throttle": False}
    (raw_dir / "samples.jsonl").write_text(json.dumps(gpu_sample) + "\n", encoding="utf-8")
    admission = suite_dir / "admission.jsonl"
    sample = {"time_monotonic_s": 1.0, "health": {"ok": True, "process_id": 1,
        "admission": {
         "in_flight": 2, "queued": 6, "reserved_tokens_in_flight": 100,
        "peak_reserved_tokens": 100, "token_head_blocked": False,
    }}, "power": {"line_status": "online"}, "error": None, "critical": None}
    admission.write_text(json.dumps(sample) + "\n" + json.dumps(sample) + "\n", encoding="utf-8")
    suite = {
        "schema_version": 1, "status": "completed", "profile": "capacity",
        "workload": workload, "cases": workload["cases"],
        "case_hash": hash_config({"cases": workload["cases"]}),
        "schedule_hash": hash_config({
            "cycles": 4, "controls": workload["controls"], "protocol": capacity.PROTOCOL,
        }),
        "settings": settings,
        "running_settings_before": {
            "gateway_pid": 1, "engine_pid": 2, "instance_id": "engine",
            "admission": settings["admission"], "engine_max_num_seqs": 2,
        },
        "running_settings_after": {
            "gateway_pid": 1, "engine_pid": 2, "instance_id": "engine",
            "admission": settings["admission"], "engine_max_num_seqs": 2,
        },
        "native_token_counts": [
            {"case_id": case["case_id"], "prompt_tokens": 5,
             "requested_output_tokens": case["max_tokens"],
             "context_tokens": 5 + case["max_tokens"]}
            for case in workload["cases"]
        ],
        "identity": capacity.identity(manifest),
        "runs": [{"directory": str(raw_dir), "run_id": "raw", "workload_hash": workload_hash,
                  "admission_samples": str(admission), "throughput": {"output_tokens_per_s": 999.0}}],
    }
    (suite_dir / "suite.json").write_text(json.dumps(suite), encoding="utf-8")
    return suite_dir, workload


def test_capacity_check_recomputes_throughput_from_raw_rows(tmp_path, monkeypatch):
    """Replace a saved rate with the rate from raw work and measured boundaries.

    Flow: Complete fixture supplied → Raw evidence rebuilt → Edited rate replaced
    """
    suite_dir, workload = complete_fixture(tmp_path)

    def summarize(raw_dir, cases):
        assert cases == workload["cases"]
        return {
            "directory": str(raw_dir), "run_id": "raw",
            "workload_hash": hash_config({"cases": workload["cases"]}),
            "stop_reason": None, "scheduled_count": 40,
            "context_check": {"over_capacity": []}, "metrics": {}, "hardware": {},
            "cases": {}, "case_counts": {case["case_id"]: 4 for case in cases},
            "throughput": {"output_tokens_per_s": 999.0},
        }

    monkeypatch.setattr(capacity, "summarize_run", summarize)
    checked = capacity.check_capacity_suite(suite_dir, tmp_path)
    run = checked["runs"][0]
    assert run["throughput"]["completed_requests"] == 40
    assert run["throughput"]["output_tokens_per_s"] == 8.0
    assert run["admission"]["max_queued"] == 6
    assert checked["aggregate"]["capacity"]["throughput.output_tokens_per_s"]["median"] == 8.0


def test_capacity_check_rejects_missing_gpu_samples(tmp_path, monkeypatch):
    """Reject a completed suite without any saved GPU samples.

    Flow: Valid fixture supplied → GPU samples removed → Evidence check fails
    """
    suite_dir, _ = complete_fixture(tmp_path)
    raw_dir = Path(json.loads((suite_dir / "suite.json").read_text())["runs"][0]["directory"])
    (raw_dir / "samples.jsonl").write_text("", encoding="utf-8")
    with pytest.raises(ValueError, match="GPU safety evidence"):
        capacity.check_capacity_suite(suite_dir, tmp_path)


def test_capacity_check_rejects_gpu_throttle_and_bad_numeric_data(tmp_path, monkeypatch):
    """Reject thermal throttle and nonnumeric raw GPU fields.

    Flow: Valid fixture supplied → Safety sample changed → Evidence check fails
    """
    for index, update in enumerate(({"thermal_throttle": True}, {"used_mib": "unknown"})):
        fixture_root = tmp_path / str(index)
        fixture_root.mkdir()
        suite_dir, _ = complete_fixture(fixture_root)
        raw_dir = Path(json.loads((suite_dir / "suite.json").read_text())["runs"][0]["directory"])
        sample_path = raw_dir / "samples.jsonl"
        sample = json.loads(sample_path.read_text())
        sample.update(update)
        sample_path.write_text(json.dumps(sample) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="GPU safety evidence"):
            capacity.check_capacity_suite(suite_dir, fixture_root)


def test_capacity_check_rejects_symlinked_raw_artifact_escape(tmp_path):
    """Keep child raw evidence contained even when a required file is a symlink.

    Flow: Valid fixture supplied → Raw sample link points outside campaign → Path check fails
    """
    suite_dir, _ = complete_fixture(tmp_path)
    raw_dir = Path(json.loads((suite_dir / "suite.json").read_text())["runs"][0]["directory"])
    outside = tmp_path / "outside.jsonl"
    outside.write_text("{}\n", encoding="utf-8")
    (raw_dir / "samples.jsonl").unlink()
    (raw_dir / "samples.jsonl").symlink_to(outside)
    with pytest.raises(ValueError, match="remain inside the campaign"):
        capacity.check_capacity_suite(suite_dir, suite_dir)


def test_capacity_check_rejects_changed_case_coverage(tmp_path, monkeypatch):
    """Reject a raw run that omits one required measured case occurrence.

    Flow: Complete fixture changed → One row removed → Coverage error checked
    """
    suite_dir, _ = complete_fixture(tmp_path)
    request_path = next((suite_dir / "runs").glob("*/requests.jsonl"))
    lines = request_path.read_text().splitlines()
    request_path.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")
    monkeypatch.setattr(capacity, "summarize_run", lambda *_args: {})
    with pytest.raises(ValueError, match="complete case"):
        capacity.check_capacity_suite(suite_dir, tmp_path)


def test_capacity_runner_cancels_load_when_sampler_fails(tmp_path, monkeypatch):
    """Cancel the measured task when the sibling admission sampler raises an error.

    Flow: Sampler fails → Load task cancelled → Partial suite retained as failed
    """
    cancelled = False

    async def identity(*_args):
        return {"gateway_pid": 1, "engine_pid": 2, "instance_id": "engine",
                "admission": {}, "engine_max_num_seqs": 2}

    async def sampler(*_args, **_kwargs):
        raise RuntimeError("sampler failed")

    async def counts(*_args):
        return []

    async def runner(_config):
        nonlocal cancelled
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled = True
            raise

    monkeypatch.setattr(capacity, "_running_identity", identity)
    monkeypatch.setattr(capacity, "_hardware_conditions", lambda: {
        "power": {"line_status": "online"},
        "gpu": {"used_mib": 100.0, "total_mib": 1000.0, "temp_c": 50.0,
                "thermal_throttle": False},
    })
    async def immediate(function, *args):
        return function(*args)

    monkeypatch.setattr(capacity.asyncio, "to_thread", immediate)
    monkeypatch.setattr(capacity, "_count_cases", counts)
    monkeypatch.setattr(capacity, "_check_service_controls", lambda _service: None)
    monkeypatch.setattr(capacity, "sample_admission", sampler)
    monkeypatch.setattr(capacity, "run_experiment", runner)
    with pytest.raises(RuntimeError, match="failed capacity suite saved"):
        asyncio.run(capacity.run_capacity_suite(
            reference_workload(), label="S2", service_config="configs/service.yaml",
            output_dir=str(tmp_path),
        ))
    saved = json.loads(next(tmp_path.glob("*/suite.json")).read_text())
    assert cancelled is True
    assert saved["status"] == "failed"
    assert "sampler failed" in saved["error"]


def test_capacity_command_prints_completed_artifact(monkeypatch, capsys, tmp_path):
    """Pass command inputs to the checked runner and print its artifact path.

    Flow: Run command parsed → Async helper called → Success status and path returned
    """
    async def run(source, *, label, service_config, output_dir):
        assert (source, label, service_config, output_dir) == (
            "workload.yaml", "S2", "service.yaml", str(tmp_path))
        return tmp_path / "artifact"

    monkeypatch.setattr(capacity, "run_capacity_suite", run)
    status = capacity.main([
        "run", "--config", "workload.yaml", "--service-config", "service.yaml",
        "--output-dir", str(tmp_path), "--label", "S2",
    ])
    assert status == 0
    assert str(tmp_path / "artifact") in capsys.readouterr().out
