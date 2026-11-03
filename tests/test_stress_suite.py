"""Check stress session controls, safety evidence, and owned process groups.

GPU means graphics processing unit. MiB means mebibyte. JSON means JavaScript Object Notation.
JSONL means JSON Lines. AC means alternating current.
Flow: Load controls → Check plans and rates → Test safety → Check saved evidence → Check process groups
"""
from __future__ import annotations

import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from benchmark import stress_suite


def _config(tmp_path: Path) -> dict:
    """Load fixed controls and use one temporary campaign folder.

    Flow: Read the checked YAML → Set a temporary output path → Return the controls
    """
    cfg = deepcopy(stress_suite.load_stress_config())
    cfg["output_dir"] = str(tmp_path / "campaign")
    return cfg


def _gpu(temp_c: float = 50.0, throttle: bool = False) -> dict:
    """Build one valid fake GPU sample.

    Flow: Temperature and throttle state supplied → Add fixed memory values → Return the sample
    """
    return {"used_mib": 1000.0, "total_mib": 8000.0, "temp_c": temp_c,
            "thermal_throttle": throttle}


def _host() -> dict:
    """Build one valid fake host memory sample.

    Flow: Fixed memory values supplied → Return the host sample
    """
    return {"total_mib": 16000.0, "available_mib": 12000.0, "swap_used_mib": 0.0}


def _processes() -> dict:
    """Build one valid fake process memory sample.

    Flow: Fixed RSS and PSS values supplied → Return the process sample
    """
    return {"rss_mib": 100.0, "pss_mib": 90.0}


def _probe() -> dict:
    """Build healthy gateway, readiness, and engine responses.

    Flow: Fixed healthy response bodies supplied → Return the three probe results
    """
    return {
        "health": (200, {"ok": True, "recovery": {"worker_state": "running", "registration_failures": 0}}),
        "ready": (200, {"ready": True}),
        "engine": (200, {"instance_id": "engine-test"}),
    }


def _write_json(path: Path, value: dict) -> None:
    """Write one JSON fixture and create its parent folder.

    Flow: Path and mapping supplied → Create parent folders → Save JSON
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def test_fixed_schema_and_session_plan(tmp_path):
    """Check the fixed config and the required phase order.

    Flow: Load fixed controls → Build Session 1 and Session 2 plans → Check names and phase schemas
    """
    cfg = _config(tmp_path)
    first = stress_suite.build_session_plan(1, cfg)
    later = stress_suite.build_session_plan(2, cfg, {"low_rate_rps": 1.0})
    assert [phase["name"] for phase in first[:6]] == [
        "baseline_engine_c1", "baseline_engine_c2", "baseline_gateway_c1",
        "baseline_gateway_c2", "baseline_gateway_c4", "ten_case_suite",
    ]
    assert first[6]["name"] == "capacity_calibration"
    assert sum(phase["name"].startswith("burst_") for phase in first) == 3
    assert all(set(phase) == {"name", "kind", "status", "run_dir"} for phase in first + later)
    assert not any(phase["name"] == "capacity_calibration" for phase in later)
    with pytest.raises(ValueError, match="calibration"):
        stress_suite.build_session_plan(2, cfg)


def test_burst_phase_records_expected_rejections_without_generic_error_stop(tmp_path):
    """Check that only overload phases allow expected request rejection.

    Flow: Build one burst and one low-load phase → Check their error thresholds
    """
    cfg = _config(tmp_path)
    calibration = {"low_rate_rps": 1.0, "burst_rate_rps": 3.0}
    kind, burst = stress_suite._phase_controls(
        "burst_1", cfg, tmp_path, calibration, calibration["burst_rate_rps"],
    )
    _, low = stress_suite._phase_controls("low_1", cfg, tmp_path, calibration, None)

    assert kind == "benchmark"
    assert burst["thresholds"] == {"max_error_fraction": 1.0}
    assert "thresholds" not in low


def test_preflight_requires_valid_boolean_throttle_and_all_host_gates(tmp_path):
    """Check AC, sensors, ports, GPU ownership, and free output space.

    Flow: Supply fake preflight sources → Check a valid host → Reject an invalid throttle field
    """
    cfg = _config(tmp_path)
    valid = stress_suite.preflight(
        cfg,
        power_fn=Mock(return_value={"line_status": "online"}),
        gpu_fn=Mock(return_value=_gpu()), host_fn=Mock(return_value=_host()),
        process_fn=Mock(return_value=[]), port_fn=Mock(return_value=True),
        disk_fn=Mock(return_value=6.0),
    )
    assert valid["free_disk_gib"] == 6.0
    bad_gpu = _gpu()
    bad_gpu["thermal_throttle"] = 0x20
    with pytest.raises(RuntimeError, match="sensor"):
        stress_suite.preflight(
            cfg,
            power_fn=Mock(return_value={"line_status": "online"}),
            gpu_fn=Mock(return_value=bad_gpu), host_fn=Mock(return_value=_host()),
            process_fn=Mock(return_value=[]), port_fn=Mock(return_value=True),
            disk_fn=Mock(return_value=6.0),
        )


def test_campaign_saves_runtime_and_exact_session_schema(tmp_path, monkeypatch):
    """Check report metadata and the fixed attempt record shape.

    Flow: Replace host identity readers → Create a campaign and attempt → Check saved fields
    """
    cfg = _config(tmp_path)
    cfg["timing"]["idle_s"] = 0.01
    service = SimpleNamespace(runtime="vllm", model={"model_path": "models/test", "logical_name": "test"})
    monkeypatch.setattr(stress_suite, "load_service_config", Mock(return_value=service))
    monkeypatch.setattr(stress_suite, "capture_source_snapshot", Mock(return_value={"revision": "test"}))
    monkeypatch.setattr(stress_suite, "capture_model_revision", Mock(return_value={"revision": "model"}))
    directory = stress_suite.create_campaign(cfg)
    campaign = json.loads((directory / "campaign.json").read_text(encoding="utf-8"))
    attempt, session = stress_suite._new_attempt(directory, 1, None)
    saved = json.loads((attempt / "session.json").read_text(encoding="utf-8"))
    assert campaign["runtime"] == "vllm"
    assert set(saved) == {
        "schema_version", "session_number", "status", "created_utc", "finished_utc",
        "stop_reason", "engine_instance_id", "phases", "safety_samples",
    }
    assert saved["safety_samples"] == "safety_samples.jsonl"
    assert saved["phases"] == session["phases"]


def test_calibration_uses_ten_one_minute_completion_rates(tmp_path):
    """Check measured rates, half-capacity load, and the ten requests per second cap.

    Flow: Write ten one-minute completion cells → Calibrate rates → Check median and derived rates
    """
    cfg = _config(tmp_path)
    run = tmp_path / "calibration"
    _write_json(run / "manifest.json", {"started_monotonic_s": 100.0})
    rows = []
    for minute in range(10):
        for index in range((minute + 1) * 10):
            rows.append({"outcome": "completed", "finished_monotonic_s": 100.0 + 600 + minute * 60 + index / 100})
    rows.extend([
        {"outcome": "completed", "finished_monotonic_s": 100.0 + 601, "warmup": True},
        {"outcome": "failed", "finished_monotonic_s": 200.0},
    ])
    (run / "requests.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    rates = stress_suite.calibrate_rates(run, cfg)
    assert rates["one_minute_rates_rps"] == pytest.approx([i * 10 / 60 for i in range(1, 11)])
    assert rates["median_capacity_rps"] == pytest.approx(55 / 60)
    assert rates["low_rate_rps"] == pytest.approx(55 / 120)
    assert rates["burst_rate_rps"] == pytest.approx(2.75)
    assert rates["raised_burst_rate_rps"] == pytest.approx(5 * 55 / 60)


async def _test_cooldown_requires_stable_temperature_and_minimum_gap_async(tmp_path):
    """Check the minimum gap and the full stable-temperature interval.

    Flow: Advance fake time through the gap → Check stable cooling → Hold a hot sample until timeout
    """
    cfg = _config(tmp_path)
    cfg["cooldown"].update(minimum_gap_s=2, stable_s=2, maximum_wait_s=4)
    state = [0.0]

    def clock():
        """Return fake monotonic time."""
        return state[0]

    def wall_clock():
        """Return fake wall time aligned with the monotonic clock."""
        return 1000.0 + state[0]

    async def sleep(seconds):
        """Advance fake time without waiting for real seconds."""
        state[0] += seconds

    async def cool_gpu():
        """Return a cool fake GPU sample."""
        return _gpu(temp_c=50.0)

    not_before = datetime.fromtimestamp(1002.0, timezone.utc).isoformat()
    assert await stress_suite.wait_for_cooldown(
        cfg, not_before_utc=not_before, gpu_fn=cool_gpu, sleep_fn=sleep,
        clock=clock, wall_clock=wall_clock,
    )
    state[0] = 0.0

    async def hot_gpu():
        """Return a GPU sample above the cooling limit."""
        return _gpu(temp_c=60.0)

    cfg["cooldown"]["maximum_wait_s"] = 3
    assert not await stress_suite.wait_for_cooldown(
        cfg, gpu_fn=hot_gpu, sleep_fn=sleep, clock=clock, wall_clock=wall_clock,
    )


async def _test_safety_samples_append_and_stop_on_temperature_async(tmp_path):
    """Check append-only samples and cancellation at the temperature limit.

    Flow: Run two safe short phases → Count saved samples → Raise temperature → Check cancellation evidence
    """
    cfg = _config(tmp_path)
    cfg["sample_interval_s"] = 0.05
    cfg["host_sample_interval_s"] = 0.1
    cfg["process_sample_interval_s"] = 0.1
    cfg["safety"]["missing_sensor_s"] = 0.25
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    service = SimpleNamespace(base_url="http://127.0.0.1:8001", host="127.0.0.1", port=8000)
    sources = {
        "gpu_process_fn": AsyncMock(return_value=[
            {"process_id": 123, "process_name": "engine", "used_mib": 512.0},
        ]),
        "host_fn": AsyncMock(return_value=_host()),
        "process_fn": AsyncMock(return_value=_processes()),
        "power_fn": AsyncMock(return_value={"line_status": "online"}),
        "disk_fn": AsyncMock(return_value=20.0),
        "probe_fn": AsyncMock(return_value=_probe()),
    }

    async def safe_gpu():
        """Return a safe fake GPU sample.

        Flow: Safety query received → Return a safe GPU sample
        """
        return _gpu()

    for phase in ("first", "second"):
        active = asyncio.create_task(asyncio.sleep(0.155))
        assert await stress_suite.monitor_safety(
            cfg, attempt, {}, phase_name=phase, active_task=active,
            service=service, gpu_fn=safe_gpu, **sources,
        ) is None
    sample_path = attempt / "safety_samples.jsonl"
    rows = [json.loads(line) for line in sample_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) >= 6
    assert {row["phase"] for row in rows} == {"first", "second"}
    assert rows[0]["gpu_processes_sampled"] is True
    assert rows[0]["gpu_processes"] == [
        {"process_id": 123, "process_name": "engine", "used_mib": 512.0},
    ]

    cancelled = asyncio.Event()

    async def long_phase():
        """Wait until the safety monitor cancels this phase."""
        try:
            await asyncio.sleep(5)
        finally:
            cancelled.set()

    async def hot_gpu():
        """Return a GPU sample at the hard temperature limit."""
        return _gpu(temp_c=80.0)

    active = asyncio.create_task(long_phase())
    await asyncio.sleep(0)
    reason = await stress_suite.monitor_safety(
        cfg, attempt, {}, phase_name="hot", active_task=active,
        service=service, gpu_fn=hot_gpu, **sources,
    )
    rows_after = sample_path.read_text(encoding="utf-8").splitlines()
    assert reason == "gpu_temperature_limit"
    assert cancelled.is_set()
    assert len(rows_after) == len(rows) + 1


async def _test_unparseable_throttle_sample_stops_as_missing_sensor_async(tmp_path):
    """Treat a raw throttle mask as missing required sensor data.

    Flow: Supply a raw mask instead of a Boolean → Reach the missing-sensor limit → Check the stop reason
    """
    cfg = _config(tmp_path)
    cfg["sample_interval_s"] = 0.01
    cfg["host_sample_interval_s"] = 0.01
    cfg["process_sample_interval_s"] = 0.01
    cfg["safety"]["missing_sensor_s"] = 0.02
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    service = SimpleNamespace(base_url="http://127.0.0.1:8001", host="127.0.0.1", port=8000)
    gpu = _gpu()
    gpu["thermal_throttle"] = 0x20

    async def raw_gpu():
        """Return a raw mask instead of decoded throttle evidence."""
        return gpu

    active = asyncio.create_task(asyncio.sleep(2))
    reason = await stress_suite.monitor_safety(
        cfg, attempt, {}, phase_name="invalid-sensor", active_task=active,
        service=service, gpu_fn=raw_gpu, host_fn=AsyncMock(return_value=_host()),
        process_fn=AsyncMock(return_value=_processes()),
        power_fn=AsyncMock(return_value={"line_status": "online"}),
        disk_fn=AsyncMock(return_value=20.0), probe_fn=AsyncMock(return_value=_probe()),
    )
    assert reason == "required_sensor_missing"
    assert active.cancelled()


def test_monitor_safety_waits_only_for_remaining_interval(tmp_path):
    """Run the cadence check with the standard event loop.

    Flow: Temporary path supplied → Run the fake-clock monitor → Check saved intervals
    """
    asyncio.run(_test_monitor_safety_waits_only_for_remaining_interval_async(tmp_path))


async def _test_monitor_safety_waits_only_for_remaining_interval_async(tmp_path):
    """Subtract sensor work from the configured sampling interval.

    Flow: Advance a fake clock during sampling → Run the monitor → Check saved sample intervals
    """
    cfg = _config(tmp_path)
    cfg["sample_interval_s"] = 0.1
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    service = SimpleNamespace(base_url="http://127.0.0.1:8001", host="127.0.0.1", port=8000)
    now = [0.0]
    active = asyncio.get_running_loop().create_future()

    async def slow_gpu():
        """Advance the fake clock to represent sensor work.

        Flow: GPU query starts → Add 0.03 seconds → Return a safe sample
        """
        now[0] += 0.03
        return _gpu()

    async def fake_sleep(delay):
        """Advance the fake clock by the requested wait.

        Flow: Wait supplied → Advance fake time → Finish phase at its deadline
        """
        now[0] += delay
        if now[0] >= 0.31 and not active.done():
            active.set_result(None)

    await _run_monitor_with_fake_clock(
        cfg, attempt, service, active, slow_gpu, fake_sleep, now,
    )
    rows = [json.loads(line) for line in (attempt / "safety_samples.jsonl").read_text().splitlines()]
    times = [row["time_monotonic_s"] for row in rows]
    assert times == pytest.approx([0.0, 0.1, 0.2, 0.3])


async def _run_monitor_with_fake_clock(cfg, attempt, service, active, gpu_fn, sleep_fn, now):
    """Run the safety monitor with controlled sensors and time.

    Flow: Build safe sensor replies → Run one monitor phase → Return saved sample evidence
    """
    await stress_suite.monitor_safety(
        cfg, attempt, {}, phase_name="cadence", active_task=active,
        service=service, gpu_fn=gpu_fn,
        host_fn=AsyncMock(return_value=_host()),
        process_fn=AsyncMock(return_value=_processes()),
        gpu_process_fn=AsyncMock(return_value=[]),
        power_fn=AsyncMock(return_value={"line_status": "online"}),
        disk_fn=AsyncMock(return_value=20.0),
        probe_fn=AsyncMock(return_value=_probe()),
        sleep_fn=sleep_fn, clock=lambda: now[0],
    )


def test_completion_gate_requires_every_phase_unique_engine_and_95_percent_samples(tmp_path):
    """Keep incomplete, reused, and under-sampled sessions invalid.

    Flow: Save 95 valid records → Check the gate → Reduce coverage and reuse the engine → Check rejection
    """
    cfg = _config(tmp_path)
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    session = {"engine_instance_id": "engine-a", "phases": [{"status": "completed"}]}
    sample_path = attempt / "safety_samples.jsonl"
    sample_path.write_text("".join(json.dumps({"sample": index}) + "\n" for index in range(95)), encoding="utf-8")
    assert stress_suite._completion_gate(session, set(), {"planned_samples": 100}, attempt, cfg) is None
    sample_path.write_text("".join(json.dumps({"sample": index}) + "\n" for index in range(94)), encoding="utf-8")
    assert stress_suite._completion_gate(session, set(), {"planned_samples": 100}, attempt, cfg) == "safety_sample_coverage"
    assert stress_suite._completion_gate(session, {"engine-a"}, {"planned_samples": 100}, attempt, cfg) == "engine_instance_not_unique"
    session["phases"][0]["status"] = "stopped"
    assert stress_suite._completion_gate(session, set(), {"planned_samples": 100}, attempt, cfg) == "required_phase_incomplete"


async def _test_run_session_keeps_completed_status_when_post_shutdown_cooling_fails_async(tmp_path, monkeypatch):
    """Check the exact session schema and preserve valid work after a cooling failure.

    Flow: Replace engine and sensor operations with fakes → Run one short phase → Check completion and campaign gate evidence
    """
    cfg = _config(tmp_path)
    cfg["timing"]["idle_s"] = 0.01
    service = SimpleNamespace(runtime="vllm", model={"model_path": "models/test", "logical_name": "test"})
    monkeypatch.setattr(stress_suite, "load_service_config", Mock(return_value=service))
    monkeypatch.setattr(stress_suite, "capture_source_snapshot", Mock(return_value={"revision": "test"}))
    monkeypatch.setattr(stress_suite, "capture_model_revision", Mock(return_value={"revision": "model"}))
    monkeypatch.setattr(stress_suite, "build_session_plan", Mock(return_value=[
        {"name": "idle", "kind": "idle", "status": "pending", "run_dir": None},
    ]))
    monkeypatch.setattr(stress_suite, "preflight", Mock(return_value={"host": {"swap_used_mib": 0.0}}))
    monkeypatch.setattr(stress_suite, "start_services", AsyncMock(return_value={
        "engine": SimpleNamespace(pid=1234, returncode=None),
    }))
    monkeypatch.setattr(stress_suite, "stop_services", AsyncMock())
    monkeypatch.setattr(stress_suite, "_wait_ready", AsyncMock(return_value="engine-unique"))
    monkeypatch.setattr(stress_suite, "wait_for_cooldown", AsyncMock(side_effect=[True, False]))

    async def monitor(cfg_arg, attempt, processes, **kwargs):
        """Save one fake safety record and planned sample."""
        kwargs["coverage"]["planned_samples"] = 1
        path = Path(attempt) / "safety_samples.jsonl"
        path.write_text(json.dumps({"gpu": _gpu()}) + "\n", encoding="utf-8")
        return None

    monkeypatch.setattr(stress_suite, "monitor_safety", monitor)
    attempt = await stress_suite.run_session(cfg, session_number=1)
    saved = json.loads((attempt / "session.json").read_text(encoding="utf-8"))
    campaign = json.loads((Path(cfg["output_dir"]) / "campaign.json").read_text(encoding="utf-8"))
    assert saved["status"] == "completed"
    assert saved["stop_reason"] is None
    assert saved["engine_instance_id"] == "engine-unique"
    assert set(saved) == stress_suite._SESSION_KEYS
    assert campaign["runtime"] == "vllm"
    assert campaign["last_shutdown_cooldown_ok"] is False


async def _test_start_and_stop_own_only_their_process_groups_async(tmp_path, monkeypatch):
    """Stop only the two process groups created by the service starter.

    Flow: Replace engine launch with sleeping test processes → Start both owned groups → Check exact argv and protect an unrelated group
    """
    cfg = _config(tmp_path)
    service = SimpleNamespace(
        model={"logical_name": "test"}, runtime="vllm",
        base_url="http://127.0.0.1:8001", host="127.0.0.1", port=8000,
    )
    expected_engine = ["/fake/python", "-m", "vllm.entrypoints.openai.api_server"]
    monkeypatch.setattr(stress_suite, "build_server_command", Mock(return_value=expected_engine))
    original_create = asyncio.create_subprocess_exec
    launched = []

    async def fake_create(*argv, **kwargs):
        """Launch a harmless sleeper while recording the requested command."""
        launched.append((list(argv), kwargs.get("start_new_session")))
        return await original_create(
            sys.executable, "-c", "import time; time.sleep(30)",
            cwd=kwargs["cwd"], stdout=kwargs["stdout"], stderr=kwargs["stderr"],
            start_new_session=kwargs["start_new_session"],
        )

    unrelated = await original_create(
        sys.executable, "-c", "import time; time.sleep(30)",
        start_new_session=True, stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.DEVNULL,
    )
    monkeypatch.setattr(stress_suite.asyncio, "create_subprocess_exec", fake_create)
    processes = {}
    try:
        processes = await stress_suite.start_services(cfg, tmp_path / "attempt", service)
        assert launched == [
            (expected_engine, True),
            ([sys.executable, "-m", "inference.api", "--config", cfg["service_config"]], True),
        ]
        assert all(os.getpgid(process.pid) == process.pid for process in processes.values())
        await stress_suite.stop_services(processes, grace_s=0.2)
        assert all(not stress_suite._group_exists(process.pid) for process in processes.values())
        assert unrelated.returncode is None
    finally:
        await stress_suite.stop_services(processes, grace_s=0.1)
        if unrelated.returncode is None:
            os.killpg(unrelated.pid, signal.SIGTERM)
            await unrelated.wait()


def test_start_services_passes_selected_environment(tmp_path, monkeypatch):
    """Pass compiler cache controls to the two owned service processes.

    Flow: Selected child environment supplied → Start both services → Check both launch environments
    """
    cfg = _config(tmp_path)
    service = SimpleNamespace(
        model={"logical_name": "test"}, runtime="vllm",
        base_url="http://127.0.0.1:8001", host="127.0.0.1", port=8000,
    )
    monkeypatch.setattr(stress_suite, "build_server_command", Mock(return_value=["engine"]))
    launches = []

    async def fake_create(*argv, **kwargs):
        launches.append((argv, kwargs["env"]))
        return SimpleNamespace(pid=len(launches), returncode=None)

    monkeypatch.setattr(stress_suite.asyncio, "create_subprocess_exec", fake_create)
    env = {"VLLM_CACHE_ROOT": "/campaign/cache/vllm"}
    processes = asyncio.run(stress_suite.start_services(cfg, tmp_path / "attempt", service, env=env))
    assert len(processes) == 2
    assert [child_env for _, child_env in launches] == [env, env]


def test_cooldown_requires_stable_temperature_and_minimum_gap(tmp_path):
    """Run the cooldown gate test with the standard event loop.

    Flow: Temporary path supplied → Run the async cooldown check → Return its assertions
    """
    asyncio.run(_test_cooldown_requires_stable_temperature_and_minimum_gap_async(tmp_path))


def test_safety_samples_append_and_stop_on_temperature(tmp_path):
    """Run the safety sample test with the standard event loop.

    Flow: Temporary path supplied → Run the async safety check → Return its assertions
    """
    asyncio.run(_test_safety_samples_append_and_stop_on_temperature_async(tmp_path))


def test_unparseable_throttle_sample_stops_as_missing_sensor(tmp_path):
    """Run the throttle parsing test with the standard event loop.

    Flow: Temporary path supplied → Run the async missing-sensor check → Return its assertions
    """
    asyncio.run(_test_unparseable_throttle_sample_stops_as_missing_sensor_async(tmp_path))


def test_run_session_keeps_completed_status_when_post_shutdown_cooling_fails(tmp_path, monkeypatch):
    """Run the session lifecycle test with the standard event loop.

    Flow: Temporary path and patch fixture supplied → Run the async session → Return its assertions
    """
    asyncio.run(_test_run_session_keeps_completed_status_when_post_shutdown_cooling_fails_async(
        tmp_path, monkeypatch,
    ))


def test_start_and_stop_own_only_their_process_groups(tmp_path, monkeypatch):
    """Run the process ownership test with the standard event loop.

    Flow: Temporary path and patch fixture supplied → Run the async process check → Return its assertions
    """
    asyncio.run(_test_start_and_stop_own_only_their_process_groups_async(tmp_path, monkeypatch))
