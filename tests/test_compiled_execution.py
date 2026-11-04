"""Check startup timing, safety evidence, and cleanup of owned service processes.

GPU means graphics processing unit.
Flow: Controlled host and process behavior supplied → Run the probe → Check saved evidence and cleanup
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments import compiled_execution


def _gpu_sample():
    return {"time_monotonic_s": 1.0, "used_mib": 1000.0, "total_mib": 8000.0,
            "temp_c": 43.0, "thermal_throttle": False}


def _install_startup_fakes(monkeypatch, root: Path):
    monkeypatch.setattr(compiled_execution, "ARTIFACT_ROOT", root)
    monkeypatch.setattr(compiled_execution, "build_launch_spec", lambda runtime, cfg, interpreter: {
        "runtime": runtime, "engine_version": "0.30.0", "command": [str(interpreter), "engine"]})
    monkeypatch.setattr(compiled_execution, "_host_conditions", lambda **_kwargs: {
        "power": {"line_status": "online"}, "gpu": _gpu_sample()})
    processes = {"engine": SimpleNamespace(pid=1234, returncode=None),
                 "gateway": SimpleNamespace(pid=1235, returncode=None)}

    async def start(cfg, attempt_dir, service=None, env=None):
        assert env["VLLM_CACHE_ROOT"].endswith("/vllm")
        assert env["TORCHINDUCTOR_CACHE_DIR"].endswith("/torchinductor")
        assert env["TRITON_CACHE_DIR"].endswith("/triton")
        Path(attempt_dir).mkdir(parents=True, exist_ok=True)
        return processes

    async def wait_ready(service, owned, timeout_s):
        assert owned is processes
        return "engine-instance"

    async def stop(owned):
        for process in owned.values():
            process.returncode = 0

    async def sample_until_stopped(stop_event, interval_s, device_index=0, on_sample=None):
        on_sample(_gpu_sample())
        while not stop_event.is_set():
            await asyncio.sleep(0.001)
        return [_gpu_sample()]

    async def smoke(service):
        return {"status_code": 200, "text": "Hello.", "prompt_tokens": 7,
                "completion_tokens": 2, "request_id": "smoke-id"}

    monkeypatch.setattr(compiled_execution, "start_services", start)
    monkeypatch.setattr(compiled_execution, "_wait_ready", wait_ready)
    monkeypatch.setattr(compiled_execution, "stop_services", stop)
    monkeypatch.setattr(compiled_execution, "sample_during_run", sample_until_stopped)
    monkeypatch.setattr(compiled_execution, "_smoke_request", smoke)
    return processes


def test_startup_probe_records_clock_boundaries_smoke_and_cleanup(tmp_path, monkeypatch):
    """Record successful readiness and stop only processes returned by startup.

    Flow: Controlled service started → Readiness and smoke complete → Startup and cleanup evidence checked
    """
    _install_startup_fakes(monkeypatch, tmp_path / "artifacts")
    for name in compiled_execution.COMPILE_DISABLE_CONTROLS:
        monkeypatch.delenv(name, raising=False)
    output = tmp_path / "artifacts" / "evidence" / "startup-A"
    caches = tmp_path / "artifacts" / "evidence" / "cache-A"
    result = asyncio.run(compiled_execution.measure_startup(
        "configs/service.yaml", output, caches, timeout_s=30))
    evidence = json.loads((output / "startup.json").read_text())
    assert result["status"] == "completed"
    assert evidence["launch_monotonic_s"] <= evidence["ready_monotonic_s"]
    assert evidence["launch_to_gateway_ready_s"] >= 0
    assert evidence["readiness_timing_uncertainty_s"] == 1.0
    assert evidence["ready_identity"] == "engine-instance"
    assert evidence["smoke"]["text"] == "Hello."
    assert evidence["gpu_sample_count"] == 1
    assert evidence["cleanup"]["status"] == "completed"
    assert evidence["max_temperature_c"] == 80.0
    assert evidence["allow_software_thermal_slowdown"] is False
    assert all(value["returncode"] == 0 for value in evidence["cleanup"]["owned_processes"].values())
    samples = [json.loads(line) for line in (output / "gpu-samples.jsonl").read_text().splitlines()]
    assert len(samples) == 1 and samples[0]["temp_c"] == 43.0


def test_startup_failure_saves_reason_and_stops_without_unowned_processes(tmp_path, monkeypatch):
    """Preserve a failed preflight without starting a service process.

    Flow: Required host check fails → Startup reason saved → Empty ownership set cleaned
    """
    processes = _install_startup_fakes(monkeypatch, tmp_path / "artifacts")
    for name in compiled_execution.COMPILE_DISABLE_CONTROLS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(compiled_execution, "_host_conditions", lambda **_kwargs: (_ for _ in ()).throw(
        RuntimeError("power is offline")))
    output = tmp_path / "artifacts" / "evidence" / "startup-fail"
    result = asyncio.run(compiled_execution.measure_startup(
        "configs/service.yaml", output, tmp_path / "artifacts" / "cache-fail", timeout_s=30))
    evidence = json.loads((output / "startup.json").read_text())
    assert result["status"] == "failed"
    assert "power is offline" in evidence["failure"]
    assert evidence["cleanup"]["owned_processes"] == {}
    assert all(process.returncode is None for process in processes.values())


def test_startup_preflight_fails_closed_on_unknown_thermal_state(monkeypatch):
    """Reject missing thermal status before an owned engine can start."""
    monkeypatch.setattr(compiled_execution, "capture_power_state", lambda: {
        "line_status": "online"})
    monkeypatch.setattr(compiled_execution, "sample_gpu", lambda: {
        "used_mib": 0.0, "total_mib": 8188.0, "temp_c": 43.0,
        "thermal_throttle": None})
    with pytest.raises(RuntimeError, match="unknown or active"):
        compiled_execution._host_conditions()


def test_startup_scope_allows_software_slowdown_but_rejects_hardware(monkeypatch):
    monkeypatch.setattr(compiled_execution, "capture_power_state", lambda: {
        "line_status": "online"})
    monkeypatch.setattr(compiled_execution, "sample_gpu", lambda: {
        "used_mib": 0.0, "total_mib": 8188.0, "temp_c": 43.0,
        "thermal_throttle": True, "software_thermal_slowdown": True,
        "hardware_thermal_slowdown": False})
    result = compiled_execution._host_conditions(
        max_temperature_c=85.0, allow_software_thermal_slowdown=True)
    assert result["gpu"]["software_thermal_slowdown"] is True

    monkeypatch.setattr(compiled_execution, "sample_gpu", lambda: {
        "used_mib": 0.0, "total_mib": 8188.0, "temp_c": 43.0,
        "thermal_throttle": True, "software_thermal_slowdown": True,
        "hardware_thermal_slowdown": True})
    with pytest.raises(RuntimeError, match="unknown or active"):
        compiled_execution._host_conditions(
            max_temperature_c=85.0, allow_software_thermal_slowdown=True)


def test_startup_applies_scope_to_both_host_checks(tmp_path, monkeypatch):
    _install_startup_fakes(monkeypatch, tmp_path / "artifacts")
    for name in compiled_execution.COMPILE_DISABLE_CONTROLS:
        monkeypatch.delenv(name, raising=False)
    calls = []
    software_sample = {
        **_gpu_sample(), "thermal_throttle": True,
        "software_thermal_slowdown": True, "hardware_thermal_slowdown": False,
    }

    def host_conditions(**kwargs):
        calls.append(kwargs)
        return {"power": {"line_status": "online"}, "gpu": software_sample}

    monkeypatch.setattr(compiled_execution, "_host_conditions", host_conditions)
    output = tmp_path / "artifacts" / "evidence" / "scoped-startup"
    result = asyncio.run(compiled_execution.measure_startup(
        "configs/service.yaml", output, tmp_path / "artifacts" / "cache" / "scoped-startup",
        timeout_s=30, max_temperature_c=85.0,
        allow_software_thermal_slowdown=True))
    evidence = json.loads((output / "startup.json").read_text())

    assert result["status"] == "completed"
    assert len(calls) == 2
    assert all(call == {"max_temperature_c": 85.0,
                        "allow_software_thermal_slowdown": True} for call in calls)
    assert evidence["host_after"]["gpu"]["software_thermal_slowdown"] is True


def test_startup_records_effective_prefill_settings(tmp_path, monkeypatch):
    """Require live scheduler arguments to match the requested startup settings."""
    root = tmp_path / "repo"
    root.mkdir()
    monkeypatch.setattr(compiled_execution, "ROOT", root)
    _install_startup_fakes(monkeypatch, root / "artifacts")
    for name in compiled_execution.COMPILE_DISABLE_CONTROLS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(compiled_execution, "read_vllm_scheduler_settings", lambda pid: {
        "max_num_seqs": 8, "max_num_batched_tokens": 512,
        "enable_chunked_prefill": True,
    })
    source = Path("configs/service.yaml").read_text()
    source = source.replace("max_num_seqs: 2", "max_num_seqs: 8")
    source = source.replace("max_in_flight: 2", "max_in_flight: 8")
    engine = Path("runtimes/vllm/configs/qwen3.5-0.8b.yaml").read_text()
    engine = engine.replace("max_num_seqs: 2", "max_num_seqs: 8")
    engine += "max_num_batched_tokens: 512\nenable_chunked_prefill: true\n"
    engine_path = tmp_path / "engine.yaml"
    engine_path.write_text(engine)
    service = source.replace("runtimes/vllm/configs/qwen3.5-0.8b.yaml", str(engine_path))
    service_path = root / "service.yaml"
    service_path.write_text(service)
    result = asyncio.run(compiled_execution.measure_startup(
        service_path, root / "artifacts" / "evidence" / "prefill-startup",
        root / "artifacts" / "cache" / "prefill-startup", timeout_s=30))
    evidence = json.loads(Path(result["startup_json"]).read_text())
    assert result["status"] == "completed"
    assert evidence["running_scheduler_settings"] == {
        "max_num_seqs": 8, "max_num_batched_tokens": 512,
        "enable_chunked_prefill": True,
    }


def test_startup_rejects_paths_outside_phase2_artifacts(tmp_path, monkeypatch):
    """Reject output paths that escape the selected artifact root.

    Flow: External output path supplied → Artifact boundary check runs → Startup probe rejected
    """
    _install_startup_fakes(monkeypatch, tmp_path / "artifacts")
    with pytest.raises(ValueError, match="startup output"):
        asyncio.run(compiled_execution.measure_startup(
            "configs/service.yaml", tmp_path / "outside", tmp_path / "artifacts" / "cache"))
