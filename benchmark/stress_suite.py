"""Control one checked stress session and save its evidence.

GPU means graphics processing unit. MiB means mebibyte. GiB means gibibyte.
AC means alternating current. HTTP means Hypertext Transfer Protocol.
JSON means JavaScript Object Notation. JSONL means JSON Lines.
RSS means resident set size. PSS means proportional set size.
Flow: Check host → Save attempt data → Start services → Run session → Stop services → Save evidence
"""
from __future__ import annotations

import asyncio
from contextlib import suppress
from datetime import datetime, timedelta, timezone
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import statistics
import subprocess
import sys
import time
from typing import Any, Callable
import uuid
from urllib.parse import urlsplit

import httpx
import yaml

from inference.config import ROOT, load_service_config
from runtimes.vllm.serve import build_server_command
from telemetry.environment import (
    capture_model_revision, capture_power_state, capture_source_snapshot, hash_config,
)
from telemetry.gpu import sample_gpu, sample_gpu_processes
from telemetry.memory import host_memory_snapshot, process_tree_snapshot
from .idea_suite import load_suite, run_suite
from .runner import run_experiment
from .workloads import build_stress_variants

_SESSION_KEYS = {
    "schema_version", "session_number", "status", "created_utc", "finished_utc",
    "stop_reason", "engine_instance_id", "phases", "safety_samples",
}
_CONFIG_KEYS = {
    "version", "runtime", "service_config", "output_dir", "expected_sessions", "seed",
    "sample_interval_s", "host_sample_interval_s", "process_sample_interval_s",
    "health_sample_interval_s", "request_timeout_s", "max_outstanding", "max_rate_rps",
    "max_requests", "variant_count_per_case", "cooldown", "safety", "timing",
}
_COOLDOWN_KEYS = {"minimum_gap_s", "temperature_c", "stable_s", "maximum_wait_s"}
_SAFETY_KEYS = {
    "max_temperature_c", "max_gpu_memory_fraction", "minimum_host_memory_mib",
    "minimum_host_memory_fraction", "max_swap_growth_mib", "missing_sensor_s",
    "minimum_disk_free_gib",
}
_TIMING_KEYS = {
    "baseline_cell_s", "calibration_s", "calibration_window_start_s",
    "calibration_window_end_s", "condition_s", "steady_s", "burst_cycles",
    "low_s", "burst_s", "recovery_s", "unique_s", "idle_s", "memory_window_s",
    "min_percentile_samples_p95", "min_percentile_samples_p99",
    "min_safety_sample_fraction",
}
_GIB = 1024 ** 3


def _finite(value: Any) -> bool:
    """Check whether a value is a finite number.

    Flow: Receive a value → Check its numeric type and range → Return the result
    """
    return type(value) in (int, float) and math.isfinite(value)


def _utc_now() -> str:
    """Return a timezone-aware timestamp in UTC.

    Flow: Read current UTC time → Return an ISO timestamp
    """
    return datetime.now(timezone.utc).isoformat()


def _resolve(root: Path, value: str | Path) -> Path:
    """Resolve one project path from the repository root.

    Flow: Receive a path → Apply the root when needed → Return the resolved path
    """
    path = Path(value)
    return (path if path.is_absolute() else root / path).resolve()


def _atomic_json(path: Path, value: dict) -> None:
    """Save one JSON mapping with an atomic replacement.

    Flow: Encode finite JSON → Write a sibling temporary file → Replace the destination
    """
    path.with_name(path.name + ".tmp").write_text(
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    path.with_name(path.name + ".tmp").replace(path)


def _read_json(path: Path) -> dict:
    """Read one JSON mapping from a saved artifact.

    Flow: Receive a path → Decode JSON → Check the mapping → Return the data
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON mapping in {path}")
    return value


def _free_gib(path: Path) -> float:
    """Return free output space in GiB.

    Flow: Read filesystem usage → Convert free bytes to GiB → Return the value
    """
    return shutil.disk_usage(path).free / _GIB


def _free_port(host: str, port: int) -> bool:
    """Check whether a local TCP port accepts a temporary bind.

    Flow: Receive a host and port → Bind a temporary socket → Return whether the port is free
    """
    family = socket.AF_INET6 if ":" in host else socket.AF_INET
    with socket.socket(family, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError:
            return False
    return True


def _gpu_compute_processes() -> list[int]:
    """Read process identifiers for active GPU compute jobs.

    Flow: Find nvidia-smi → Query compute process identifiers → Return identifiers or raise
    """
    executable = shutil.which("nvidia-smi")
    fallback = Path("/usr/lib/wsl/lib/nvidia-smi")
    if executable is None and fallback.is_file():
        executable = str(fallback)
    if executable is None:
        raise RuntimeError("nvidia-smi is required for the GPU process check")
    result = subprocess.run(
        [executable, "--query-compute-apps=pid", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=5, check=False,
    )
    if result.returncode != 0:
        raise RuntimeError("the GPU compute process check failed")
    return [int(line.strip()) for line in result.stdout.splitlines() if line.strip().isdigit()]


def _sensor_ready(gpu: dict, host: dict) -> bool:
    """Check the GPU and host measurements required by the safety gates.

    Flow: Receive both samples → Check finite measurements and throttle evidence → Return validity
    """
    gpu_ok = all(_finite(gpu.get(name)) for name in ("used_mib", "total_mib", "temp_c"))
    throttle_known = type(gpu.get("thermal_throttle")) is bool
    host_ok = all(_finite(host.get(name)) for name in ("total_mib", "available_mib", "swap_used_mib"))
    return gpu_ok and gpu["total_mib"] > 0 and throttle_known and host_ok and host["total_mib"] > 0


def _service_ports(service: Any) -> tuple[tuple[str, int], tuple[str, int]]:
    """Return the gateway and engine bind addresses.

    Flow: Service settings received → Parse the backend address → Return both host and port pairs
    """
    address = urlsplit(service.base_url)
    return (service.host, service.port), (address.hostname or "127.0.0.1", address.port or 8001)


def load_stress_config(source: str | Path | dict = "configs/stress_benchmark.yaml") -> dict:
    """Read and check the fixed stress configuration.

    Flow: Receive a YAML path or mapping → Check keys and limits → Return checked controls
    """
    if isinstance(source, dict):
        data = json.loads(json.dumps(source))
    else:
        path = _resolve(ROOT, source)
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != _CONFIG_KEYS:
        raise ValueError("stress configuration has an invalid root schema")
    if type(data["version"]) is not int or data["version"] != 1 or data["runtime"] != "vllm":
        raise ValueError("stress configuration must select version 1 and vLLM")
    if type(data["expected_sessions"]) is not int or data["expected_sessions"] != 3:
        raise ValueError("expected_sessions must equal three")
    for name in ("service_config", "output_dir"):
        if not isinstance(data[name], str) or not data[name].strip():
            raise ValueError(f"{name} must contain a path")
    for name, low, high in (
        ("seed", 0, 2**32 - 1), ("max_outstanding", 1, 10000),
        ("max_requests", 1, 100000), ("variant_count_per_case", 1, 1000),
    ):
        if type(data[name]) is not int or not low <= data[name] <= high:
            raise ValueError(f"{name} is outside its allowed range")
    for name in ("sample_interval_s", "host_sample_interval_s", "process_sample_interval_s",
                 "health_sample_interval_s", "request_timeout_s", "max_rate_rps"):
        if not _finite(data[name]) or data[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if data["max_rate_rps"] > 10:
        raise ValueError("max_rate_rps must not exceed 10")
    for name, keys in (("cooldown", _COOLDOWN_KEYS), ("safety", _SAFETY_KEYS),
                       ("timing", _TIMING_KEYS)):
        if not isinstance(data[name], dict) or set(data[name]) != keys:
            raise ValueError(f"{name} has an invalid schema")
    for name, value in data["cooldown"].items():
        if not _finite(value) or value < 0:
            raise ValueError(f"cooldown.{name} must be finite and nonnegative")
    for name, value in data["safety"].items():
        if not _finite(value) or value <= 0:
            raise ValueError(f"safety.{name} must be finite and positive")
    if data["safety"]["max_gpu_memory_fraction"] > 1 or data["safety"]["minimum_host_memory_fraction"] > 1:
        raise ValueError("memory fractions must not exceed one")
    for name, value in data["timing"].items():
        if not _finite(value) or value <= 0:
            raise ValueError(f"timing.{name} must be finite and positive")
    if data["timing"]["calibration_window_end_s"] <= data["timing"]["calibration_window_start_s"]:
        raise ValueError("calibration window end must follow its start")
    if data["timing"]["calibration_window_end_s"] > data["timing"]["calibration_s"]:
        raise ValueError("calibration window must fit inside calibration")
    if data["timing"]["burst_cycles"] != 3:
        raise ValueError("burst_cycles must equal three")
    return data


def preflight(
    cfg: dict,
    *,
    power_fn=capture_power_state,
    gpu_fn=sample_gpu,
    host_fn=host_memory_snapshot,
    process_fn=_gpu_compute_processes,
    port_fn=_free_port,
    disk_fn=_free_gib,
) -> dict:
    """Check power, ports, sensors, GPU ownership, and output space.

    Flow: Check service settings → Check AC, sensors, ports, GPU processes, and disk → Return the preflight record
    """
    cfg = load_stress_config(cfg)
    service = load_service_config(cfg["service_config"])
    power = power_fn()
    gpu, host = gpu_fn(), host_fn()
    if not isinstance(power, dict) or power.get("line_status") != "online":
        raise RuntimeError("external power is not online")
    if not isinstance(gpu, dict) or not isinstance(host, dict) or not _sensor_ready(gpu, host):
        raise RuntimeError("required GPU or host sensor is unavailable")
    for host_name, port in _service_ports(service):
        if not port_fn(host_name, port):
            raise RuntimeError(f"service port is not free: {host_name}:{port}")
    process_ids = process_fn()
    if process_ids:
        raise RuntimeError(f"GPU compute processes already exist: {process_ids}")
    output = _resolve(ROOT, cfg["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    free_gib = disk_fn(output)
    if not _finite(free_gib) or free_gib < cfg["safety"]["minimum_disk_free_gib"]:
        raise RuntimeError("output disk does not have the required free space")
    return {"power": power, "gpu": gpu, "host": host, "gpu_process_ids": process_ids,
            "free_disk_gib": free_gib, "checked_utc": _utc_now()}


def create_campaign(cfg: dict) -> Path:
    """Create or reuse the campaign folder and save fixed identity data.

    Flow: Check controls → Resolve the campaign path → Read or create campaign metadata → Return its path
    """
    cfg = load_stress_config(cfg)
    directory = _resolve(ROOT, cfg["output_dir"])
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "campaign.json"
    if path.exists():
        campaign = _read_json(path)
        if campaign.get("config_hash") != hash_config(cfg):
            raise ValueError("campaign configuration differs from the saved controls")
        if campaign.get("runtime", cfg["runtime"]) != cfg["runtime"]:
            raise ValueError("campaign runtime differs from the saved controls")
        campaign["runtime"] = cfg["runtime"]
        _atomic_json(path, campaign)
        return directory
    if any(directory.iterdir()):
        raise FileExistsError("output directory has files but no campaign.json")
    service = load_service_config(cfg["service_config"])
    campaign = {
        "schema_version": 1, "campaign_id": uuid.uuid4().hex,
        "created_utc": _utc_now(), "expected_sessions": cfg["expected_sessions"],
        "config_hash": hash_config(cfg), "config": cfg, "runtime": cfg["runtime"],
        "source": capture_source_snapshot(ROOT),
        "model": capture_model_revision(service.model["model_path"]),
        "settings": {"runtime": service.runtime, "model": service.model,
                     "service_config": cfg["service_config"]},
        "calibration": None, "last_shutdown_utc": None,
        "last_shutdown_cooldown_ok": None,
    }
    _atomic_json(path, campaign)
    return directory


def build_session_plan(
    session_number: int, cfg: dict, calibration: dict | None = None,
) -> list[dict]:
    """Build the ordered baseline and stress phases for one session.

    Flow: Check the session number → Add baseline cells and the suite → Add calibrated phases → Return the plan
    """
    cfg = load_stress_config(cfg)
    if type(session_number) is not int or not 1 <= session_number <= cfg["expected_sessions"]:
        raise ValueError("session_number must be from one to expected_sessions")
    if session_number > 1 and not isinstance(calibration, dict):
        raise ValueError("later sessions require Session 1 calibration")
    phases = [
        {"name": name, "kind": kind, "status": "pending", "run_dir": None}
        for name, kind in (
            ("baseline_engine_c1", "benchmark"), ("baseline_engine_c2", "benchmark"),
            ("baseline_gateway_c1", "benchmark"), ("baseline_gateway_c2", "benchmark"),
            ("baseline_gateway_c4", "benchmark"), ("ten_case_suite", "idea_suite"),
        )
    ]
    if session_number == 1:
        phases.append({"name": "capacity_calibration", "kind": "calibration",
                       "status": "pending", "run_dir": None})
    phases.extend((
        {"name": "conditioning", "kind": "benchmark", "status": "pending", "run_dir": None},
        {"name": "steady", "kind": "benchmark", "status": "pending", "run_dir": None},
    ))
    for number in range(1, cfg["timing"]["burst_cycles"] + 1):
        phases.extend((
            {"name": f"low_{number}", "kind": "benchmark", "status": "pending", "run_dir": None},
            {"name": f"burst_{number}", "kind": "benchmark", "status": "pending", "run_dir": None},
            {"name": f"recovery_{number}", "kind": "idle", "status": "pending", "run_dir": None},
        ))
    phases.extend((
        {"name": "unique_variants", "kind": "benchmark", "status": "pending", "run_dir": None},
        {"name": "idle", "kind": "idle", "status": "pending", "run_dir": None},
    ))
    return phases


def _load_run_records(run_dir: Path) -> tuple[dict, list[dict]]:
    """Read the manifest and request records from one normal run.

    Flow: Run path supplied → Read the manifest → Decode request lines → Return both artifacts
    """
    manifest = _read_json(run_dir / "manifest.json")
    rows = []
    with (run_dir / "requests.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                row = json.loads(line)
                if isinstance(row, dict):
                    rows.append(row)
    return manifest, rows


def calibrate_rates(run_dir: str | Path, cfg: dict) -> dict:
    """Calculate low and burst rates from Session 1 completion samples.

    Flow: Read calibration records → Count ten time windows → Return median capacity and capped rates
    """
    cfg = load_stress_config(cfg)
    manifest, rows = _load_run_records(Path(run_dir))
    started = manifest.get("started_monotonic_s")
    lower_offset = cfg["timing"]["calibration_window_start_s"]
    upper_offset = cfg["timing"]["calibration_window_end_s"]
    span = upper_offset - lower_offset
    if not _finite(started) or span <= 0:
        raise ValueError("calibration needs a valid timed window")
    cells = max(1, math.ceil(span / 60))
    width = span / cells
    rates = []
    for index in range(cells):
        left = started + lower_offset + index * width
        right = started + lower_offset + (index + 1) * width
        count = sum(
            row.get("outcome") == "completed"
            and _finite(row.get("finished_monotonic_s"))
            and left <= row["finished_monotonic_s"] < right
            for row in rows if row.get("warmup") is not True
        )
        rates.append(count / width)
    median = statistics.median(rates)
    if median <= 0:
        raise ValueError("calibration window has no completed requests")
    cap = min(10.0, cfg["max_rate_rps"])
    return {
        "one_minute_rates_rps": rates, "median_capacity_rps": median,
        "low_rate_rps": min(cap, 0.5 * median),
        "burst_rate_rps": min(cap, 3.0 * median),
        "raised_burst_rate_rps": min(cap, 5.0 * median),
        "calibration_window_s": [lower_offset, upper_offset],
    }


async def wait_for_cooldown(
    cfg: dict,
    *,
    not_before_utc: str | None = None,
    gpu_fn=sample_gpu,
    sleep_fn=asyncio.sleep,
    clock=time.monotonic,
    wall_clock=time.time,
) -> bool:
    """Wait for the minimum session gap and stable GPU temperature.

    Flow: Read the shutdown time → Check the gap and temperature each second → Return true or timeout
    """
    cfg = load_stress_config(cfg)
    controls = cfg["cooldown"]
    started = clock()
    deadline = started + controls["maximum_wait_s"]
    not_before = datetime.fromisoformat(not_before_utc).timestamp() if not_before_utc else None
    stable_since = None
    while True:
        now = clock()
        gpu = await _call_sensor(gpu_fn)
        temperature = gpu.get("temp_c") if isinstance(gpu, dict) else None
        if _finite(temperature) and temperature <= controls["temperature_c"]:
            stable_since = now if stable_since is None else stable_since
        else:
            stable_since = None
        gap_ready = not_before is None or wall_clock() >= not_before
        stable_ready = stable_since is not None and now - stable_since >= controls["stable_s"]
        if gap_ready and stable_ready:
            return True
        if now >= deadline:
            return False
        await sleep_fn(min(1.0, max(0.01, deadline - now)))


def _engine_python() -> Path:
    """Return the interpreter in the dedicated vLLM environment.

    Flow: Resolve the project root → Select the vLLM interpreter → Return its path
    """
    return ROOT / ".venv" / "bin" / "python"


async def start_services(
    cfg: dict, attempt_dir: str | Path, service: Any | None = None,
    env: dict[str, str] | None = None,
    on_started: Callable[[dict], None] | None = None,
) -> dict[str, asyncio.subprocess.Process]:
    """Start vLLM and the gateway in separate owned process groups.

    Flow: Check service settings → Open unique logs → Start vLLM → Start the gateway → Return both processes
    """
    cfg = load_stress_config(cfg)
    service = service or load_service_config(cfg["service_config"])
    directory = Path(attempt_dir)
    directory.mkdir(parents=True, exist_ok=True)
    engine_argv = build_server_command(service.model, str(_engine_python()))
    gateway_argv = [sys.executable, "-m", "inference.api", "--config", cfg["service_config"]]
    processes = {}
    try:
        for name, argv in (("engine", engine_argv), ("gateway", gateway_argv)):
            with (directory / f"{name}.log").open("ab") as log:
                process = await asyncio.create_subprocess_exec(
                    *argv, cwd=ROOT, stdout=log, stderr=asyncio.subprocess.STDOUT,
                    start_new_session=True, env=env,
                )
            processes[name] = process
            if on_started is not None:
                on_started(process_group_identity(process, name))
        return processes
    except BaseException:
        await stop_services(processes)
        raise


def _group_exists(pgid: int) -> bool:
    """Check whether an owned process group still exists.

    Flow: Receive an owned process group ID → Probe the group → Return existence
    """
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _proc_identity(pid: int) -> dict | None:
    """Read a Linux process start token and command hash to guard against PID reuse."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        fields = stat[stat.rfind(")") + 2:].split()
        command = Path(f"/proc/{pid}/cmdline").read_bytes()
        pgid = os.getpgid(pid)
        session = os.getsid(pid)
    except (FileNotFoundError, ProcessLookupError, PermissionError, OSError):
        return None
    if len(fields) <= 19 or not command:
        return None
    return {"pid": pid, "pgid": pgid, "session": session, "start_ticks": fields[19],
            "command_sha256": hashlib.sha256(command).hexdigest()}


def process_group_identity(process: asyncio.subprocess.Process, name: str) -> dict:
    """Capture the launched process-group identity for interruption recovery."""
    if not isinstance(name, str) or not name:
        raise ValueError("process group name must be nonempty")
    identity = _proc_identity(process.pid)
    if (identity is None or identity["pgid"] != process.pid
            or identity["session"] != process.pid):
        raise RuntimeError("launched service process identity is unavailable")
    return {"name": name, **identity}


async def stop_recorded_process_groups(
    identities: list[dict], *, grace_s: float = 10.0,
) -> list[dict]:
    """Recover only process groups whose saved leader identity still matches."""
    if not isinstance(identities, list) or not _finite(grace_s) or grace_s < 0:
        raise ValueError("identities must be a list and grace_s must be nonnegative")
    results = []
    for saved in identities:
        if not isinstance(saved, dict):
            raise ValueError("saved process identity must be a mapping")
        pid, pgid = saved.get("pid"), saved.get("pgid")
        start_ticks, command_sha256 = saved.get("start_ticks"), saved.get("command_sha256")
        if (type(pid) is not int or pid <= 0 or type(pgid) is not int or pgid != pid
                or type(saved.get("session")) is not int or saved["session"] != pgid
                or not isinstance(start_ticks, str) or not start_ticks.isdigit()
                or not isinstance(command_sha256, str) or len(command_sha256) != 64
                or any(char not in "0123456789abcdef" for char in command_sha256)):
            raise ValueError("saved process identity is malformed")
        current = _proc_identity(pid)
        if current is None:
            if _group_exists(pgid) and not _group_has_session_member(pgid, saved["session"]):
                raise RuntimeError(f"cannot verify remaining owned process group {pgid}")
            if not _group_exists(pgid):
                results.append({"name": saved.get("name"), "pgid": pgid,
                                "status": "already_stopped"})
                continue
        elif (any(current.get(key) != saved.get(key)
                  for key in ("pid", "pgid", "session", "start_ticks", "command_sha256"))
              and not _group_has_session_member(pgid, saved["session"])):
            raise RuntimeError(f"saved process identity no longer matches process {pid}")
        with suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = asyncio.get_running_loop().time() + grace_s
        while _group_exists(pgid) and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.05)
        if _group_exists(pgid):
            with suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
        deadline = asyncio.get_running_loop().time() + 2.0
        while _group_exists(pgid) and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.05)
        if _group_exists(pgid):
            raise RuntimeError(f"owned process group {pgid} survived recovery cleanup")
        results.append({"name": saved.get("name"), "pgid": pgid,
                        "status": "stopped"})
    return results


def _group_has_session_member(pgid: int, session: int) -> bool:
    """Confirm an orphaned group still contains a member of its isolated session."""
    for stat_path in Path("/proc").glob("[0-9]*/stat"):
        try:
            stat = stat_path.read_text(encoding="utf-8")
            fields = stat[stat.rfind(")") + 2:].split()
            if len(fields) > 3 and int(fields[2]) == pgid and int(fields[3]) == session:
                return True
        except (FileNotFoundError, ProcessLookupError, PermissionError, OSError, ValueError):
            continue
    return False


async def stop_services(
    processes: dict[str, asyncio.subprocess.Process], *, grace_s: float = 10.0,
) -> None:
    """Stop only process groups returned by start_services.

    Flow: Send TERM to owned groups → Wait for their children → Send KILL when needed → Reap leaders
    """
    if not isinstance(processes, dict) or not _finite(grace_s) or grace_s < 0:
        raise ValueError("processes must be a mapping and grace_s must be nonnegative")
    for process in processes.values():
        pgid = getattr(process, "pid", None)
        if type(pgid) is not int or pgid <= 0:
            continue
        with suppress(ProcessLookupError):
            os.killpg(pgid, signal.SIGTERM)
        deadline = asyncio.get_running_loop().time() + grace_s
        while _group_exists(pgid) and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.05)
        if _group_exists(pgid):
            with suppress(ProcessLookupError):
                os.killpg(pgid, signal.SIGKILL)
        with suppress(ProcessLookupError, asyncio.TimeoutError):
            await asyncio.wait_for(process.wait(), timeout=max(1.0, grace_s))


async def _response(client: httpx.AsyncClient, url: str) -> tuple[int, Any]:
    """Read one bounded HTTP status and optional JSON response.

    Flow: Receive a client and URL → Send GET → Decode JSON → Return status and body
    """
    response = await client.get(url, timeout=2.0)
    try:
        body = response.json()
    except ValueError:
        body = None
    return response.status_code, body


async def _probe_services(service: Any) -> dict:
    """Read service health, readiness, and engine control identity.

    Flow: Service settings received → Probe three endpoints → Return statuses and response bodies
    """
    address = urlsplit(service.base_url)
    engine_root = f"{address.scheme}://{address.netloc}"
    gateway_root = f"http://{service.host}:{service.port}"
    try:
        async with httpx.AsyncClient(trust_env=False) as client:
            health = await _response(client, gateway_root + "/health")
            ready = await _response(client, gateway_root + "/ready")
            engine = await _response(client, engine_root + "/_control/info")
        return {"health": health, "ready": ready, "engine": engine}
    except httpx.HTTPError as error:
        return {"error": type(error).__name__}


def _probe_ok(probe: dict, expected_id: str | None) -> tuple[bool, str | None, str | None]:
    """Check health, readiness, recovery, and engine identity evidence.

    Flow: Endpoint results received → Check service state and identity → Return status and identity
    """
    try:
        health_status, health = probe["health"]
        ready_status, ready = probe["ready"]
        engine_status, engine = probe["engine"]
    except (KeyError, TypeError, ValueError):
        return False, None, "service_health_unavailable"
    if (health_status != 200 or not isinstance(health, dict) or health.get("ok") is not True
            or ready_status != 200 or not isinstance(ready, dict) or ready.get("ready") is not True
            or engine_status != 200 or not isinstance(engine, dict)):
        return False, None, "service_unhealthy"
    recovery = health.get("recovery")
    if (not isinstance(recovery, dict) or recovery.get("worker_state") != "running"
            or recovery.get("registration_failures", 0) != 0):
        return False, None, "recovery_unhealthy"
    identity = engine.get("instance_id")
    if not isinstance(identity, str) or not identity.strip():
        return False, None, "engine_identity_missing"
    if expected_id is not None and identity != expected_id:
        return False, identity, "engine_instance_changed"
    return True, identity, None


async def _call_sensor(function, *args):
    """Run one synchronous or asynchronous sensor function.

    Flow: Sensor function supplied → Call it outside the event loop → Return its value
    """
    import inspect
    if inspect.iscoroutinefunction(function):
        return await function(*args)
    return await asyncio.to_thread(function, *args)


def _sample_validity(gpu: dict, host: dict, processes: dict) -> dict[str, bool]:
    """Check required GPU, host, and process measurements.

    Flow: Three snapshots received → Check required fields → Return validity by sensor group
    """
    return {
        "gpu": (_finite(gpu.get("used_mib")) and _finite(gpu.get("total_mib"))
                and _finite(gpu.get("temp_c")) and gpu.get("total_mib", 0) > 0
                and type(gpu.get("thermal_throttle")) is bool),
        "host": (_finite(host.get("total_mib")) and _finite(host.get("available_mib"))
                 and _finite(host.get("swap_used_mib")) and host.get("total_mib", 0) > 0),
        "processes": _finite(processes.get("rss_mib")) and _finite(processes.get("pss_mib")),
    }


def _safety_reason(
    cfg: dict, gpu: dict, host: dict, power: dict | None, probe: dict,
    disk_free_gib: float, baseline_swap_mib: float | None, expected_id: str | None,
) -> tuple[str | None, str | None]:
    """Select one safety reason from current measurements.

    Flow: Current sample received → Check hard limits and service state → Return stop reason and identity
    """
    limits = cfg["safety"]
    temperature = gpu.get("temp_c")
    if _finite(temperature) and temperature >= limits["max_temperature_c"]:
        return "gpu_temperature_limit", None
    if gpu.get("thermal_throttle") is True:
        return "thermal_throttle", None
    used, total = gpu.get("used_mib"), gpu.get("total_mib")
    if _finite(used) and _finite(total) and total > 0 and used / total >= limits["max_gpu_memory_fraction"]:
        return "gpu_memory_limit", None
    total, available = host.get("total_mib"), host.get("available_mib")
    floor = max(limits["minimum_host_memory_mib"], total * limits["minimum_host_memory_fraction"]) if _finite(total) else None
    if _finite(available) and floor is not None and available < floor:
        return "host_memory_limit", None
    swap = host.get("swap_used_mib")
    if _finite(swap) and _finite(baseline_swap_mib) and swap - baseline_swap_mib >= limits["max_swap_growth_mib"]:
        return "swap_growth_limit", None
    if not _finite(disk_free_gib) or disk_free_gib < limits["minimum_disk_free_gib"]:
        return "output_disk_limit", None
    if power is not None and power.get("line_status") != "online":
        return "external_power_lost", None
    healthy, identity, reason = _probe_ok(probe, expected_id)
    return (None, identity) if healthy else (reason, identity)


async def monitor_safety(
    cfg: dict,
    attempt_dir: str | Path,
    processes: dict[str, asyncio.subprocess.Process],
    *,
    phase_name: str,
    active_task: asyncio.Task,
    service: Any | None = None,
    engine_instance_id: str | None = None,
    baseline_swap_mib: float | None = None,
    gpu_fn=sample_gpu,
    gpu_process_fn=sample_gpu_processes,
    host_fn=host_memory_snapshot,
    process_fn=process_tree_snapshot,
    power_fn=capture_power_state,
    disk_fn=_free_gib,
    probe_fn=None,
    sleep_fn=asyncio.sleep,
    clock=time.monotonic,
    coverage: dict | None = None,
) -> str | None:
    """Sample safety evidence and cancel a phase when a safety gate fails.

    Flow: Sample on fixed intervals → Append records → Check safety gates → Cancel and await the phase
    """
    cfg = load_stress_config(cfg)
    service = service or load_service_config(cfg["service_config"])
    attempt = Path(attempt_dir)
    sample_path = attempt / "safety_samples.jsonl"
    pids = [process.pid for process in processes.values() if getattr(process, "pid", None)]
    started = clock()
    host_due = started
    process_due = started
    power_due = started
    missing_since: dict[str, float] = {}
    output = _resolve(ROOT, cfg["output_dir"])
    while not active_task.done():
        now = clock()
        gpu = await _call_sensor(gpu_fn)
        host_sampled = now >= host_due
        process_sampled = now >= process_due
        power_sampled = now >= power_due
        host = await _call_sensor(host_fn) if host_sampled else None
        process_sample = await _call_sensor(process_fn, pids) if process_sampled else None
        gpu_process_sample = await _call_sensor(gpu_process_fn) if process_sampled else None
        power = await _call_sensor(power_fn) if power_sampled else None
        if host_sampled:
            host_due = now + cfg["host_sample_interval_s"]
        if process_sampled:
            process_due = now + cfg["process_sample_interval_s"]
        if power_sampled:
            power_due = now + cfg["host_sample_interval_s"]
        try:
            probe = await _call_sensor(probe_fn, service) if probe_fn else await _probe_services(service)
        except Exception as error:
            probe = {"error": type(error).__name__}
        disk_free = await _call_sensor(disk_fn, output)
        sample = {
            "time_monotonic_s": now, "time_utc": _utc_now(), "phase": phase_name,
            "gpu": gpu, "gpu_processes_sampled": process_sampled,
            "gpu_processes": gpu_process_sample, "host": host,
            "processes": process_sample, "power": power,
            "health": probe, "disk_free_gib": disk_free,
        }
        with sample_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(sample, allow_nan=False) + "\n")
            stream.flush()
        reason, found_id = _safety_reason(
            cfg, gpu if isinstance(gpu, dict) else {},
            host if isinstance(host, dict) else {}, power, probe,
            disk_free, baseline_swap_mib, engine_instance_id,
        )
        if found_id is not None and engine_instance_id is None:
            engine_instance_id = found_id
        group_samples = {
            "gpu": (gpu, True), "host": (host, host_sampled),
            "processes": (process_sample, process_sampled),
        }
        for name, (value, sampled) in group_samples.items():
            if not sampled:
                continue
            validity = _sample_validity(
                value if name == "gpu" and isinstance(value, dict) else {},
                value if name == "host" and isinstance(value, dict) else {},
                value if name == "processes" and isinstance(value, dict) else {},
            )[name]
            if validity:
                missing_since.pop(name, None)
            else:
                missing_since.setdefault(name, now)
        if any(now - since >= cfg["safety"]["missing_sensor_s"] for since in missing_since.values()):
            reason = "required_sensor_missing"
        if reason:
            active_task.cancel()
            await asyncio.gather(active_task, return_exceptions=True)
            if coverage is not None:
                elapsed = max(0.0, clock() - started)
                coverage["planned_samples"] = coverage.get("planned_samples", 0) + max(
                    1, math.ceil(elapsed / cfg["sample_interval_s"]),
                )
            return reason
        if active_task.done():
            break
        remaining = cfg["sample_interval_s"] - (clock() - now)
        await sleep_fn(max(0.0, remaining))
    if coverage is not None:
        elapsed = max(0.0, clock() - started)
        coverage["planned_samples"] = coverage.get("planned_samples", 0) + math.ceil(
            elapsed / cfg["sample_interval_s"],
        )
    return None


def _phase_controls(
    name: str, cfg: dict, attempt: Path, calibration: dict | None, burst_rate: float | None,
) -> tuple[str, dict | None]:
    """Build one phase control mapping or select its idle duration.

    Flow: Phase name received → Select checked controls → Return run controls or idle

    Burst phases record queue rejection as a measurement.
    They do not stop at the generic request error threshold.
    """
    timing = cfg["timing"]
    if name == "ten_case_suite":
        return "idea_suite", None
    if name.startswith("recovery_") or name == "idle":
        return "idle", None
    controls = {
        "service_config": cfg["service_config"], "endpoint": "gateway",
        "mode": "closed_loop", "concurrency": 2,
        "max_outstanding": cfg["max_outstanding"], "arrival": "constant",
        "duration_s": timing["baseline_cell_s"], "max_requests": cfg["max_requests"],
        "request_timeout_s": cfg["request_timeout_s"], "warmup_requests": 2,
        "sample_interval_s": cfg["sample_interval_s"], "seed": cfg["seed"],
        "output_dir": str(attempt / "runs" / name),
        "workload": {"name": "simple", "count": 20, "max_tokens": 32},
    }
    if name.startswith("baseline_"):
        _, endpoint, concurrency = name.split("_")
        controls.update(endpoint=endpoint, concurrency=int(concurrency[1:]))
    elif name == "capacity_calibration":
        controls["duration_s"] = timing["calibration_s"]
    elif name == "conditioning":
        controls["duration_s"] = timing["condition_s"]
    elif name == "steady":
        controls.update(
            mode="open_loop", rate_rps=calibration["low_rate_rps"],
            duration_s=timing["steady_s"],
        )
    elif name.startswith("low_"):
        controls.update(mode="open_loop", rate_rps=calibration["low_rate_rps"],
                        duration_s=timing["low_s"])
    elif name.startswith("burst_"):
        controls.update(mode="open_loop", rate_rps=burst_rate or calibration["burst_rate_rps"],
                        duration_s=timing["burst_s"])
        controls["thresholds"] = {"max_error_fraction": 1.0}
    elif name == "unique_variants":
        suite = load_suite("configs/idea_benchmark.yaml")
        variants = build_stress_variants(
            suite["expanded_cases"], cfg["seed"], cfg["variant_count_per_case"],
        )
        controls.update(
            mode="open_loop", rate_rps=calibration["low_rate_rps"],
            duration_s=timing["unique_s"], workload={"cases": variants},
        )
    else:
        raise ValueError(f"unknown phase: {name}")
    return "benchmark", controls


async def _run_phase(
    name: str, kind: str, controls: dict | None, attempt: Path,
    session_number: int, cfg: dict,
) -> Path | None:
    """Run one benchmark, ten-case suite, or idle interval.

    Flow: Phase selected → Run its existing controller → Return saved path or null
    """
    if kind == "idle":
        duration = cfg["timing"]["recovery_s"] if name.startswith("recovery_") else cfg["timing"]["idle_s"]
        await asyncio.sleep(duration)
        return None
    if kind == "idea_suite":
        return await run_suite(
            "configs/idea_benchmark.yaml", label=f"idea5-session-{session_number}",
            service_config=cfg["service_config"],
            output_dir=str(attempt / "idea-suite"), repeats=1, protection=False,
        )
    if not isinstance(controls, dict):
        raise ValueError(f"phase controls are missing: {name}")
    return await run_experiment(controls)


def _new_attempt(directory: Path, session_number: int, calibration: dict | None) -> tuple[Path, dict]:
    """Create one unique attempt and save its initial session record.

    Flow: Create a numbered session folder → Create a unique attempt → Save the fixed schema → Return both values
    """
    session_dir = directory / f"session-{session_number:02d}"
    session_dir.mkdir(parents=True, exist_ok=True)
    attempt = session_dir / f"attempt-{uuid.uuid4().hex}"
    attempt.mkdir(parents=True, exist_ok=False)
    campaign = _read_json(directory / "campaign.json")
    session = {
        "schema_version": 1, "session_number": session_number, "status": "running",
        "created_utc": _utc_now(), "finished_utc": None, "stop_reason": None,
        "engine_instance_id": None,
        "phases": build_session_plan(session_number, campaign["config"], calibration),
        "safety_samples": "safety_samples.jsonl",
    }
    _save_session(attempt, session)
    return attempt, session


def _save_session(attempt: Path, session: dict) -> None:
    """Save a session mapping with the fixed root and phase schemas.

    Flow: Receive session state → Check root and phase keys → Save session.json
    """
    if set(session) != _SESSION_KEYS:
        raise ValueError("session mapping differs from the fixed schema")
    phase_keys = {"name", "kind", "status", "run_dir"}
    if any(not isinstance(phase, dict) or set(phase) != phase_keys for phase in session["phases"]):
        raise ValueError("session phase differs from the fixed schema")
    _atomic_json(attempt / "session.json", session)


def _previous_instances(directory: Path) -> set[str]:
    """Read engine instance identifiers from prior attempts.

    Flow: Session folders supplied → Read saved records → Return known engine identities
    """
    identities = set()
    for path in directory.glob("session-*/attempt-*/session.json"):
        with suppress(OSError, ValueError, json.JSONDecodeError):
            identity = _read_json(path).get("engine_instance_id")
            if isinstance(identity, str) and identity:
                identities.add(identity)
    return identities


def _next_session(directory: Path, expected: int) -> int:
    """Select the first session without a completed attempt.

    Flow: Read numbered session folders → Check saved status → Return the first open session
    """
    for number in range(1, expected + 1):
        paths = (directory / f"session-{number:02d}").glob("attempt-*/session.json")
        if not any(_read_json(path).get("status") == "completed" for path in paths):
            return number
    raise RuntimeError("all expected sessions are complete")


def _burst_has_wait_or_reject(run_dir: Path) -> bool:
    """Check whether an overload run recorded rejection or admission wait.

    Flow: Read request evidence → Check rejection and queue wait → Return the evidence result
    """
    _, rows = _load_run_records(run_dir)
    return any(
        row.get("status_code") == 429 or row.get("outcome") in ("queue_full", "intake_full")
        or (_finite(row.get("queue_wait_ms")) and row["queue_wait_ms"] > 0)
        for row in rows
    )


def _latest_run(output: Path) -> Path | None:
    """Find the newest saved normal run below one phase output folder.

    Flow: Phase output folder supplied → Find manifests → Return the newest run or null
    """
    paths = list(output.glob("*/manifest.json"))
    return max((path.parent for path in paths), key=lambda path: path.stat().st_mtime) if paths else None


def _latest_suite(output: Path) -> Path | None:
    """Find the newest saved suite below one phase output folder.

    Flow: Suite output folder supplied → Find suite records → Return the newest suite or null
    """
    paths = list(output.glob("*/suite.json"))
    return max((path.parent for path in paths), key=lambda path: path.stat().st_mtime) if paths else None


def _phase_complete(path: Path, kind: str) -> bool:
    """Check that one normal run or suite meets its saved completion status.

    Flow: Artifact path and kind supplied → Read saved status → Return whether the phase completed
    """
    if kind == "idea_suite":
        return _read_json(path / "suite.json").get("status") == "completed"
    manifest, summary = _read_json(path / "manifest.json"), _read_json(path / "summary.json")
    return manifest.get("run_status") == "completed" and summary.get("stop_reason") is None


def _safety_sample_count(attempt: Path) -> int:
    """Count saved safety records that decode as JSON mappings.

    Flow: Attempt supplied → Read its append-only sample file → Count valid records
    """
    path = attempt / "safety_samples.jsonl"
    if not path.is_file():
        return 0
    count = 0
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError:
                continue
            count += isinstance(value, dict)
    return count


def _completion_gate(
    session: dict, known_instances: set[str], coverage: dict, attempt: Path, cfg: dict,
) -> str | None:
    """Check phase completion, engine identity, and safety sample coverage.

    Flow: Check phases → Check engine identity → Compare sample counts → Return a reason or null
    """
    if any(phase.get("status") != "completed" for phase in session["phases"]):
        return "required_phase_incomplete"
    identity = session.get("engine_instance_id")
    if not isinstance(identity, str) or not identity or identity in known_instances:
        return "engine_instance_not_unique"
    planned = coverage.get("planned_samples", 0)
    saved = _safety_sample_count(attempt)
    minimum = cfg["timing"]["min_safety_sample_fraction"]
    if planned <= 0 or saved / planned < minimum:
        return "safety_sample_coverage"
    return None


async def _wait_ready(
    service: Any, processes: dict[str, asyncio.subprocess.Process],
    timeout_s: float = 300.0,
) -> str:
    """Wait for managed services and return the engine identity.

    Flow: Services started → Probe readiness until the deadline → Return identity or raise
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if any(process.returncode is not None for process in processes.values()):
            raise RuntimeError("a managed service process exited during startup")
        probe = await _probe_services(service)
        healthy, identity, _ = _probe_ok(probe, None)
        if healthy:
            return identity
        await asyncio.sleep(1.0)
    raise TimeoutError("managed service readiness timed out")


async def run_session(
    source: str | Path | dict = "configs/stress_benchmark.yaml",
    session_number: int | None = None,
) -> Path:
    """Run one locked session and save complete or incomplete evidence.

    Flow: Check controls → Lock campaign → Check gates → Start services → Run phases → Stop services → Save evidence
    """
    cfg = load_stress_config(source)
    campaign_dir = create_campaign(cfg)
    lock_path = campaign_dir / ".active-session.lock"
    with lock_path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another stress session is active") from error
        campaign_path = campaign_dir / "campaign.json"
        campaign = _read_json(campaign_path)
        number = _next_session(campaign_dir, cfg["expected_sessions"]) if session_number is None else session_number
        if type(number) is not int or not 1 <= number <= cfg["expected_sessions"]:
            raise ValueError("session_number must be from one to expected_sessions")
        calibration = campaign.get("calibration")
        if number > 1 and not isinstance(calibration, dict):
            raise RuntimeError("Session 1 calibration is not saved")
        known_instances = _previous_instances(campaign_dir)
        attempt, session = _new_attempt(campaign_dir, number, calibration)
        service = load_service_config(cfg["service_config"])
        processes: dict[str, asyncio.subprocess.Process] = {}
        baseline_swap = None
        status, stop_reason = "failed", None
        burst_rate = calibration.get("burst_rate_rps") if calibration else None
        active_task = None
        current_phase = None
        current_kind = None
        coverage = {"planned_samples": 0}
        service_start_attempted = False
        try:
            previous_shutdown = campaign.get("last_shutdown_utc")
            not_before = None
            if previous_shutdown:
                shutdown = datetime.fromisoformat(previous_shutdown)
                not_before = (shutdown + timedelta(
                    seconds=cfg["cooldown"]["minimum_gap_s"]
                )).isoformat()
            if not await wait_for_cooldown(cfg, not_before_utc=not_before):
                status, stop_reason = "stopped", "cooldown_timeout"
            else:
                checked = preflight(cfg)
                baseline_swap = checked["host"]["swap_used_mib"]
                service_start_attempted = True
                processes = await start_services(cfg, attempt, service)
                session["engine_instance_id"] = await _wait_ready(service, processes)
                if session["engine_instance_id"] in known_instances:
                    raise RuntimeError("engine instance identity was reused")
                _save_session(attempt, session)
                for phase in session["phases"]:
                    current_phase = phase
                    phase["status"] = "running"
                    _save_session(attempt, session)
                    kind, controls = _phase_controls(
                        phase["name"], cfg, attempt, calibration, burst_rate,
                    )
                    current_kind = kind
                    active_task = asyncio.create_task(_run_phase(
                        phase["name"], kind, controls, attempt, number, cfg,
                    ))
                    reason = await monitor_safety(
                        cfg, attempt, processes, phase_name=phase["name"],
                        active_task=active_task, service=service,
                        engine_instance_id=session["engine_instance_id"],
                        baseline_swap_mib=baseline_swap, coverage=coverage,
                    )
                    if reason:
                        phase["status"] = "stopped"
                        stop_reason, status = reason, "stopped"
                        if kind == "idea_suite":
                            found = _latest_suite(attempt / "idea-suite")
                        elif kind == "benchmark":
                            found = _latest_run(attempt / "runs" / phase["name"])
                        else:
                            found = None
                        if found is not None:
                            phase["run_dir"] = found.relative_to(attempt).as_posix()
                        _save_session(attempt, session)
                        break
                    result = await active_task
                    active_task = None
                    if result is not None:
                        phase["run_dir"] = result.relative_to(attempt).as_posix()
                    if result is not None and not _phase_complete(result, kind):
                        phase["status"] = "failed"
                        stop_reason, status = "phase_incomplete", "failed"
                        _save_session(attempt, session)
                        break
                    if phase["name"] == "capacity_calibration" and result is not None:
                        calibration = calibrate_rates(result, cfg)
                        campaign["calibration"] = calibration
                        _atomic_json(campaign_path, campaign)
                    phase["status"] = "completed"
                    _save_session(attempt, session)
                    current_phase = None
                    current_kind = None
                    if phase["name"] == "burst_1" and result is not None and calibration is not None:
                        if not _burst_has_wait_or_reject(result):
                            burst_rate = calibration["raised_burst_rate_rps"]
                if status == "failed" and all(item["status"] == "completed" for item in session["phases"]):
                    gate = _completion_gate(session, known_instances, coverage, attempt, cfg)
                    if gate is None:
                        status = "completed"
                    else:
                        stop_reason = gate
                        status = "failed"
        except asyncio.CancelledError:
            stop_reason, status = "session_cancelled", "stopped"
            raise
        except Exception as error:
            stop_reason = f"{type(error).__name__}: {error}"[:500]
            status = "failed"
            if current_phase is not None and current_phase["status"] == "running":
                if current_kind == "idea_suite":
                    found = _latest_suite(attempt / "idea-suite")
                elif current_kind == "benchmark":
                    found = _latest_run(attempt / "runs" / current_phase["name"])
                else:
                    found = None
                if found is not None:
                    current_phase["run_dir"] = found.relative_to(attempt).as_posix()
                current_phase["status"] = "failed"
                _save_session(attempt, session)
        finally:
            if active_task is not None and not active_task.done():
                active_task.cancel()
                await asyncio.gather(active_task, return_exceptions=True)
            try:
                await stop_services(processes)
            except Exception as error:
                stop_reason = stop_reason or f"service_stop_failed: {type(error).__name__}"
                status = "failed"
            if service_start_attempted:
                campaign["last_shutdown_utc"] = _utc_now()
                campaign["last_shutdown_cooldown_ok"] = None
                _atomic_json(campaign_path, campaign)
                try:
                    campaign["last_shutdown_cooldown_ok"] = await wait_for_cooldown(cfg)
                except Exception:
                    campaign["last_shutdown_cooldown_ok"] = False
                _atomic_json(campaign_path, campaign)
            session.update(status=status, stop_reason=stop_reason, finished_utc=_utc_now())
            _save_session(attempt, session)
        return attempt


__all__ = [
    "load_stress_config", "preflight", "create_campaign", "build_session_plan",
    "calibrate_rates", "wait_for_cooldown", "start_services", "stop_services",
    "monitor_safety", "run_session",
]

