"""Measure one fixed sequence and token capacity workload.

GPU means graphics processing unit. JSON means JavaScript Object Notation.
SHA256 means Secure Hash Algorithm with a 256-bit result.
Flow: Freeze cases → Check live identity → Sample admission → Run bounded load → Rebuild raw evidence
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import time
import uuid

import httpx
import yaml

from benchmark.idea_suite import (
    aggregate_runs,
    identity,
    load_suite,
    read_json,
    summarize_run,
)
from benchmark.metrics import throughput
from benchmark.runner import run_experiment
from benchmark.workloads import build_cases
from inference.client import EngineClient
from inference.config import ROOT, load_service_config
from telemetry.environment import capture_power_state, hash_config
from telemetry.gpu import sample_gpu

MAX_CONFIG_BYTES = 1024 * 1024
PROFILE = "capacity"
PROTOCOL = {
    "version": 1,
    "arrival": "eight closed-loop clients over four ordered case cycles",
    "cache_policy": "Warm compiler and model caches remain active for the measured run.",
    "timing": "Client send to terminal response; the run window includes final request drain.",
}
CONTROL_FIELDS = {
    "concurrency", "duration_s", "max_requests", "request_timeout_s",
    "warmup_requests", "sample_interval_s", "admission_sample_interval_s",
    "power_sample_interval_s", "health_timeout_s", "health_max_bytes", "seed",
    "thresholds",
}
FIXED_CONTROLS = {
    "concurrency": 8,
    "duration_s": 600.0,
    "max_requests": 40,
    "request_timeout_s": 90.0,
    "warmup_requests": 2,
    "sample_interval_s": 0.5,
    "admission_sample_interval_s": 1.0,
    "power_sample_interval_s": 10.0,
    "health_timeout_s": 2.0,
    "health_max_bytes": 65536,
    "seed": 42,
    "thresholds": {
        "max_error_fraction": 1.0,
        "min_error_samples": 10,
        "max_gpu_memory_fraction": 0.92,
        "max_gpu_temperature_c": 80.0,
    },
}


def _resolve(path: str | Path) -> Path:
    """Resolve one project-relative or absolute path.

    Flow: Path supplied → Join project root when required → Return resolved path
    """
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    """Check whether one resolved path remains inside a root.

    Flow: Path and root supplied → Compare path ancestry → Return containment status
    """
    return path == root or root in path.parents


def _read_yaml(path: Path) -> dict:
    """Read one bounded YAML mapping.

    Flow: Path supplied → Enforce byte limit → Decode YAML → Return mapping
    """
    raw = path.read_bytes()
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError("capacity configuration exceeds one mebibyte")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError("capacity configuration must contain a mapping")
    return value


def _write_json(path: Path, value: dict) -> None:
    """Replace one JSON file with finite encoded data.

    Flow: Mapping supplied → Write unique temporary file → Replace target
    """
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def load_capacity_workload(source: str | Path | dict) -> dict:
    """Freeze the ten source cases and check every capacity control.

    Flow: Read configuration → Check fixed controls → Expand source cases → Return self-contained workload
    """
    data = dict(source) if isinstance(source, dict) else _read_yaml(_resolve(source))
    reference_fields = {"version", "source_suite", "cycles", "controls"}
    frozen_fields = reference_fields | {"source_hash", "cases"}
    if set(data) not in (reference_fields, frozen_fields):
        raise ValueError("capacity workload must contain the required fields")
    if type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("capacity workload version must be 1")
    if type(data.get("cycles")) is not int or data["cycles"] != 4:
        raise ValueError("capacity workload requires four cycles")
    controls = data.get("controls")
    if not isinstance(controls, dict) or set(controls) != CONTROL_FIELDS:
        raise ValueError("capacity controls must contain the fixed fields")
    if json.dumps(controls, sort_keys=True) != json.dumps(FIXED_CONTROLS, sort_keys=True):
        raise ValueError("capacity controls must match the planned fixed values")
    source_suite = data.get("source_suite")
    if not isinstance(source_suite, str) or not source_suite.strip():
        raise ValueError("source_suite must contain a path")
    if "cases" in data:
        cases = build_cases({"cases": data["cases"]}, controls["seed"])
        source_hash = data.get("source_hash")
        if (not isinstance(source_hash, str) or len(source_hash) != 64
                or any(character not in "0123456789abcdef" for character in source_hash)):
            raise ValueError("frozen workload must contain a SHA256 source hash")
    else:
        suite_path = _resolve(source_suite)
        if not suite_path.is_file() or not _inside(suite_path, ROOT.resolve()):
            raise ValueError("source_suite must identify a repository file")
        suite = load_suite(suite_path)
        cases = suite["expanded_cases"]
        source_hash = hashlib.sha256(suite_path.read_bytes()).hexdigest()
        source_suite = str(suite_path)
    if len(cases) != 10 or len({case["case_id"] for case in cases}) != 10:
        raise ValueError("capacity workload requires ten unique cases")
    if controls["max_requests"] != data["cycles"] * len(cases):
        raise ValueError("capacity request count must cover four complete case cycles")
    return {
        "version": 1,
        "source_suite": source_suite,
        "source_hash": source_hash,
        "cycles": 4,
        "controls": controls,
        "cases": cases,
    }


async def _bounded_json(
    client: httpx.AsyncClient, url: str, timeout_s: float, maximum_bytes: int,
) -> dict:
    """Read one bounded local JSON response.

    Flow: Local address supplied → Stream response bytes → Enforce size limit → Decode mapping
    """
    data = bytearray()
    async with client.stream("GET", url, timeout=timeout_s) as response:
        response.raise_for_status()
        async for chunk in response.aiter_bytes(chunk_size=8192):
            data.extend(chunk)
            if len(data) > maximum_bytes:
                raise ValueError("health response exceeds the size limit")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("health response must contain a mapping")
    return value


async def _running_identity(service, timeout_s: float, maximum_bytes: int) -> dict:
    """Check current process identities and effective capacity settings.

    Flow: Service supplied → Read bounded process data → Check configured capacities → Return evidence
    """
    engine_root = service.base_url.rstrip("/").removesuffix("/v1")
    gateway_root = f"http://{service.host}:{service.port}"
    async with httpx.AsyncClient(trust_env=False) as client:
        health = await _bounded_json(client, gateway_root + "/health", timeout_s, maximum_bytes)
        ready = await _bounded_json(client, gateway_root + "/ready", timeout_s, maximum_bytes)
        engine = await _bounded_json(client, engine_root + "/_control/info", timeout_s, maximum_bytes)
    gateway_pid, engine_pid = health.get("process_id"), engine.get("process_id")
    instance = engine.get("instance_id")
    if (type(gateway_pid) is not int or gateway_pid <= 0 or type(engine_pid) is not int
            or engine_pid <= 0 or not isinstance(instance, str) or not instance):
        raise RuntimeError("running service identity is incomplete")
    admission = health.get("admission")
    recovery = health.get("recovery")
    expected_admission = {
        name: getattr(service.admission, name)
        for name in ("max_in_flight", "max_queued", "max_intake", "max_tokens_in_flight")
    }
    if not isinstance(admission, dict) or any(
        admission.get(name) != value for name, value in expected_admission.items()
    ):
        raise RuntimeError("running gateway capacity differs from the service configuration")
    if (ready.get("ready") is not True or health.get("ok") is not True
            or admission.get("in_flight") != 0 or admission.get("queued") != 0
            or admission.get("reserved_tokens_in_flight") != 0
            or health.get("abort_pending") != 0 or engine.get("active") != {}
            or not isinstance(recovery, dict) or recovery.get("worker_state") != "running"
            or recovery.get("pending") != 0 or recovery.get("retained_tokens") != 0):
        raise RuntimeError("running service must be ready, idle, and recovery-clean")
    sequence_count = await asyncio.to_thread(
        _read_engine_sequence, engine_pid, maximum_bytes)
    if sequence_count != service.model.get("max_num_seqs"):
        raise RuntimeError("running engine sequence count differs from the service configuration")
    return {
        "gateway_pid": gateway_pid,
        "engine_pid": engine_pid,
        "instance_id": instance,
        "admission": expected_admission,
        "engine_max_num_seqs": sequence_count,
        "engine_readback": f"/proc/{engine_pid}/cmdline",
    }


def _hardware_conditions() -> dict:
    """Check online power and capacity-workload GPU safety limits.

    Flow: Read power and GPU state → Check required fields and limits → Return evidence
    """
    power = capture_power_state()
    gpu = sample_gpu()
    used, total, temperature = gpu.get("used_mib"), gpu.get("total_mib"), gpu.get("temp_c")
    if power.get("line_status") != "online":
        raise RuntimeError("external power must be online before capacity load")
    numbers = (used, total, temperature)
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in numbers)
            or total <= 0 or used < 0 or temperature < 0
            or used / total >= 0.92 or temperature > 80
            or gpu.get("thermal_throttle") is not False):
        raise RuntimeError("GPU safety evidence is missing or outside capacity limits")
    return {"power": power, "gpu": gpu}


def _read_engine_sequence(process_id: int, maximum_bytes: int) -> int:
    """Read one effective vLLM sequence argument from a bounded process command line.

    Flow: Process identity supplied → Read bounded arguments → Select sequence flag → Return value
    """
    path = Path("/proc") / str(process_id) / "cmdline"
    with path.open("rb") as stream:
        raw = stream.read(maximum_bytes + 1)
    if len(raw) > maximum_bytes:
        raise ValueError("engine command line exceeds the size limit")
    arguments = [value.decode(errors="strict") for value in raw.split(b"\0") if value]
    values = []
    for index, argument in enumerate(arguments):
        if argument == "--max-num-seqs" and index + 1 < len(arguments):
            values.append(arguments[index + 1])
        elif argument.startswith("--max-num-seqs="):
            values.append(argument.partition("=")[2])
    if len(values) != 1:
        raise ValueError("engine command line must contain one max-num-seqs argument")
    try:
        value = int(values[0])
    except ValueError as error:
        raise ValueError("engine max-num-seqs argument must be an integer") from error
    if value < 1:
        raise ValueError("engine max-num-seqs argument must be positive")
    return value


async def _count_cases(service, cases: list[dict]) -> list[dict]:
    """Check every prompt against the native tokenizer before measured load.

    Flow: Cases supplied → Count native prompt tokens → Check context cost → Return counts
    """
    client = EngineClient(service)
    counts = []
    try:
        await client.open(max_connections=1)
        for case in cases:
            prompt_tokens = await client.count_prompt_tokens(
                case["prompt"], service.tokenization_timeout_s)
            total = prompt_tokens + case["max_tokens"]
            if total > service.model["max_model_len"]:
                raise ValueError(f"capacity case exceeds model context: {case['case_id']}")
            counts.append({
                "case_id": case["case_id"],
                "prompt_tokens": prompt_tokens,
                "requested_output_tokens": case["max_tokens"],
                "context_tokens": total,
            })
    finally:
        await client.close()
    return counts


async def sample_admission(
    gateway_url: str,
    expected_gateway_pid: int,
    stop: asyncio.Event,
    output_path: str | Path,
    *,
    interval_s: float = 1.0,
    power_interval_s: float = 10.0,
    timeout_s: float = 2.0,
    maximum_bytes: int = 65536,
) -> dict:
    """Sample bounded admission and power evidence until the run stops.

    Flow: Read health and power → Save sample → Signal identity or power failure → Stop cleanly
    """
    if (type(expected_gateway_pid) is not int or expected_gateway_pid <= 0
            or not isinstance(stop, asyncio.Event)):
        raise ValueError("sampler requires a process identity and stop event")
    for value, name in ((interval_s, "interval"), (power_interval_s, "power interval"),
                        (timeout_s, "timeout")):
        if type(value) not in (int, float) or value <= 0:
            raise ValueError(f"{name} must be positive")
    if type(maximum_bytes) is not int or not 1 <= maximum_bytes <= 1024 * 1024:
        raise ValueError("maximum_bytes must be from 1 to 1048576")
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    reason = None
    count = power_count = error_count = 0
    last_power = float("-inf")

    async def collect(client: httpx.AsyncClient, final: bool = False) -> None:
        """Save one bounded health sample and any due power sample.

        Flow: Read local state → Detect critical change → Append finite sample
        """
        nonlocal reason, count, power_count, error_count, last_power
        now = time.monotonic()
        record = {"time_monotonic_s": now, "final": final, "health": None,
                  "power": None, "error": None, "critical": None}
        try:
            health = await _bounded_json(client, gateway_url.rstrip("/") + "/health",
                                         timeout_s, maximum_bytes)
            record["health"] = health
            if health.get("process_id") != expected_gateway_pid:
                reason = "gateway_identity_changed"
        except (httpx.HTTPError, json.JSONDecodeError, OSError, ValueError) as error:
            record["error"] = f"{type(error).__name__}: {error}"[:512]
            error_count += 1
        if final or now - last_power >= power_interval_s:
            power = await asyncio.to_thread(capture_power_state)
            record["power"] = power
            power_count += 1
            last_power = now
            if power.get("line_status") != "online":
                reason = ("external_power_offline" if power.get("line_status") == "offline"
                          else "external_power_unknown")
        if reason is not None:
            record["critical"] = reason
            stop.set()
        with target.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, allow_nan=False) + "\n")
        count += 1

    if target.exists():
        raise FileExistsError(target)
    async with httpx.AsyncClient(trust_env=False) as client:
        while not stop.is_set():
            await collect(client)
            if stop.is_set():
                break
            try:
                await asyncio.wait_for(stop.wait(), timeout=interval_s)
            except asyncio.TimeoutError:
                pass
        if reason is None:
            await collect(client, final=True)
    return {"samples": count, "power_samples": power_count,
            "errors": error_count, "stop_reason": reason}


def _settings(service) -> dict:
    """Select stable service settings for comparison.

    Flow: Checked service supplied → Copy engine and gateway limits → Return settings
    """
    return {
        "runtime": service.runtime,
        "engine": service.model,
        "admission": asdict(service.admission),
        "timeouts": asdict(service.timeouts),
        "request": {
            "max_output_tokens": service.max_output_tokens,
            "max_body_bytes": service.max_body_bytes,
            "max_upload_s": service.max_upload_s,
            "tokenization_timeout_s": service.tokenization_timeout_s,
            "send_stall_s": service.send_stall_s,
        },
        "cleanup_timeout_s": service.cleanup_timeout_s,
        "recovery": asdict(service.recovery),
    }


def _check_service_controls(service) -> None:
    """Check fixed queue and deadline controls before a capacity run.

    Flow: Service supplied → Compare fixed experiment controls → Return or reject
    """
    admission = service.admission
    timeouts = service.timeouts
    if (admission.max_queued != 8 or admission.max_intake != 16
            or admission.max_queue_wait_s != 30.0
            or timeouts.total_budget_s != 60.0 or timeouts.max_total_s != 60.0
            or timeouts.allow_override is not True):
        raise ValueError("service queue and deadline controls must match the capacity workload")


def _read_rows(path: Path) -> list[dict]:
    """Read JSON mappings from one JSONL artifact.

    Flow: Path supplied → Decode each nonempty line → Check mappings → Return rows
    """
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON mappings in {path}")
        rows.append(value)
    return rows


def _artifact_file(directory: Path, name: str, root: Path) -> Path:
    """Resolve one required raw file and reject symbolic-link escapes.

    Flow: Raw directory and file name supplied → Resolve path → Check containment → Return file
    """
    path = (directory / name).resolve()
    if not _inside(path, root) or not path.is_file():
        raise ValueError(f"capacity raw file must remain inside the campaign: {name}")
    return path


def _safe_gpu_sample(sample: dict, *, strict_memory: bool = False) -> bool:
    """Check one GPU sample has finite required values within the workload limits.

    Flow: GPU mapping supplied → Check numeric fields and safety limits → Return validity
    """
    if not isinstance(sample, dict):
        return False
    used, total, temperature = (sample.get("used_mib"), sample.get("total_mib"),
                                sample.get("temp_c"))
    values = (used, total, temperature)
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
            or total <= 0 or used < 0 or temperature < 0
            or sample.get("thermal_throttle") is not False):
        return False
    fraction = used / total
    return fraction < 0.92 if strict_memory else fraction <= 0.92


def _safe_boundary_conditions(value: dict) -> bool:
    """Check one pre or post run power and GPU snapshot.

    Flow: Boundary snapshot supplied → Validate online power and GPU limits → Return validity
    """
    return (isinstance(value, dict)
            and isinstance(value.get("power"), dict)
            and value["power"].get("line_status") == "online"
            and _safe_gpu_sample(value.get("gpu"), strict_memory=True)
            and value["gpu"].get("temp_c") <= 80)


def _admission_summary(samples: list[dict]) -> dict:
    """Summarize sampled admission occupancy without inferring engine batches.

    Flow: Samples supplied → Select known health values → Return counts and observed maxima
    """
    health = [sample["health"] for sample in samples if isinstance(sample.get("health"), dict)]
    admission = [sample.get("admission") for sample in health
                 if isinstance(sample.get("admission"), dict)]
    powers = [sample["power"] for sample in samples if isinstance(sample.get("power"), dict)]
    return {
        "samples": len(samples),
        "health_samples": len(health),
        "power_samples": len(powers),
        "errors": sum(sample.get("error") is not None for sample in samples),
        "max_in_flight": max((item.get("in_flight", 0) for item in admission), default=None),
        "max_queued": max((item.get("queued", 0) for item in admission), default=None),
        "max_reserved_tokens": max(
            (item.get("reserved_tokens_in_flight", 0) for item in admission), default=None),
        "peak_reserved_tokens": max(
            (item.get("peak_reserved_tokens", 0) for item in admission), default=None),
        "token_head_blocked_samples": sum(item.get("token_head_blocked") is True for item in admission),
    }


def check_capacity_suite(directory: str | Path, campaign_root: str | Path) -> dict:
    """Rebuild one complete capacity suite from contained raw evidence.

    Flow: Check paths → Rebuild raw summary → Verify coverage and telemetry → Recompute rates → Return suite
    """
    root = Path(campaign_root).resolve()
    suite_dir = Path(directory).resolve()
    if not _inside(suite_dir, root) or not suite_dir.is_dir():
        raise ValueError("capacity suite must remain inside the campaign")
    suite = read_json(suite_dir / "suite.json")
    workload = load_capacity_workload(suite.get("workload", {}))
    cases = workload["cases"]
    if (type(suite.get("schema_version")) is not int or suite["schema_version"] not in (1, 2)
            or suite.get("status") != "completed" or suite.get("profile") != PROFILE
            or suite.get("case_hash") != hash_config({"cases": cases})
            or suite.get("schedule_hash") != hash_config({
                "cycles": 4, "controls": workload["controls"], "protocol": PROTOCOL,
            })):
        raise ValueError("capacity suite identity or status is invalid")
    runs = suite.get("runs")
    if not isinstance(runs, list) or len(runs) != 1 or not isinstance(runs[0], dict):
        raise ValueError("capacity suite must contain one run")
    saved = runs[0]
    raw_dir = Path(saved.get("directory", "")).resolve()
    admission_path = Path(saved.get("admission_samples", "")).resolve()
    if (not _inside(raw_dir, root) or not raw_dir.is_dir()
            or not _inside(admission_path, root) or not admission_path.is_file()):
        raise ValueError("capacity raw artifacts must remain inside the campaign")
    manifest_path = _artifact_file(raw_dir, "manifest.json", root)
    request_path = _artifact_file(raw_dir, "requests.jsonl", root)
    sample_path = _artifact_file(raw_dir, "samples.jsonl", root)
    _artifact_file(raw_dir, "summary.json", root)
    manifest = read_json(manifest_path)
    rows = _read_rows(request_path)
    measured = [row for row in rows if row.get("warmup") is not True]
    expected_counts = {case["case_id"]: 4 for case in cases}
    expected_outputs = {case["case_id"]: case["max_tokens"] for case in cases}
    expected_workload_hash = hash_config({"cases": cases})
    if (suite.get("cases") != cases or manifest.get("workload") != cases
            or manifest.get("workload_hash") != expected_workload_hash
            or saved.get("workload_hash") != expected_workload_hash
            or suite.get("identity") != identity(manifest)):
        raise ValueError("capacity raw workload or runtime identity differs from the suite")
    counted = suite.get("native_token_counts")
    if (not isinstance(counted, list) or len(counted) != 10
            or any(not isinstance(item, dict) for item in counted)
            or {item.get("case_id") for item in counted} != set(expected_counts)):
        raise ValueError("capacity native token counts are incomplete")
    native_counts = {item["case_id"]: item.get("prompt_tokens") for item in counted}
    if any(type(item.get("prompt_tokens")) is not int or item["prompt_tokens"] < 0
           or item.get("requested_output_tokens") != expected_outputs[item["case_id"]]
           or item.get("context_tokens") != item["prompt_tokens"] + item["requested_output_tokens"]
           for item in counted):
        raise ValueError("capacity native token evidence differs from the frozen cases")
    settings_max_context = suite.get("settings", {}).get("engine", {}).get("max_model_len")
    if type(settings_max_context) is not int or any(
        item["context_tokens"] > settings_max_context for item in counted
    ):
        raise ValueError("capacity native token evidence exceeds the saved model context")
    if (len(rows) - len(measured) != 2 or len(measured) != 40
            or Counter(row.get("case_id") for row in measured) != Counter(expected_counts)
            or any(row.get("outcome") != "completed" for row in measured)
            or any(row.get("response_completed") is not True for row in measured)
            or any(row.get("requested_output_tokens") != expected_outputs.get(row.get("case_id"))
                   for row in measured)
            or any(type(row.get("prompt_tokens")) is not int or row["prompt_tokens"] < 0
                   or type(row.get("completion_tokens")) is not int or row["completion_tokens"] < 0
                   for row in measured)
            or any(row["completion_tokens"] > expected_outputs[row["case_id"]]
                   for row in measured)
            or any(row.get("admission_prompt_tokens") != row.get("prompt_tokens") for row in measured)
            or any(native_counts.get(row.get("case_id")) != row.get("prompt_tokens") for row in measured)):
        raise ValueError("capacity run lacks complete case, outcome, usage, or prompt-count coverage")
    gpu_samples = _read_rows(sample_path)
    if (not gpu_samples or any(not _safe_gpu_sample(sample) for sample in gpu_samples)
            or any(sample["temp_c"] > 80 for sample in gpu_samples)):
        raise ValueError("capacity GPU safety evidence is missing or disrupted")
    summary = summarize_run(raw_dir, cases)
    if (summary["run_id"] != saved.get("run_id")
            or summary["workload_hash"] != saved.get("workload_hash")
            or summary["stop_reason"] is not None
            or summary["scheduled_count"] != 40
            or summary["context_check"]["over_capacity"]):
        raise ValueError("capacity run identity, schedule, or context evidence is invalid")
    started, finished = manifest.get("started_monotonic_s"), manifest.get("finished_monotonic_s")
    summary["throughput"] = throughput(rows, started, finished)
    raw_settings = manifest.get("settings", {})
    settings = suite.get("settings", {})
    if (raw_settings.get("engine") != settings.get("engine")
            or raw_settings.get("service") != settings.get("admission")
            or raw_settings.get("timeouts") != settings.get("timeouts")):
        raise ValueError("capacity raw settings differ from the suite snapshot")
    expected_admission = {
        name: settings.get("admission", {}).get(name)
        for name in ("max_in_flight", "max_queued", "max_intake", "max_tokens_in_flight")
    }
    live = [suite.get("running_settings_before"), suite.get("running_settings_after")]
    if (any(not isinstance(item, dict) for item in live)
            or live[0].get("gateway_pid") != live[1].get("gateway_pid")
            or live[0].get("engine_pid") != live[1].get("engine_pid")
            or live[0].get("instance_id") != live[1].get("instance_id")
            or any(item.get("admission") != expected_admission for item in live)
            or any(item.get("engine_max_num_seqs") != settings.get("engine", {}).get("max_num_seqs")
                   for item in live)):
        raise ValueError("capacity running setting evidence is missing or changed")
    conditions = [suite.get("conditions_before"), suite.get("conditions_after")]
    if suite["schema_version"] == 2 and any(
        not _safe_boundary_conditions(item) for item in conditions
    ):
        raise ValueError("capacity boundary hardware evidence is missing or disrupted")
    if suite["schema_version"] == 1 and any(item is not None for item in conditions) and any(
        not _safe_boundary_conditions(item) for item in conditions
    ):
        raise ValueError("capacity boundary hardware evidence is disrupted")
    samples = _read_rows(admission_path)
    if (not samples or any(sample.get("error") is not None for sample in samples)
            or any(sample.get("critical") is not None for sample in samples)):
        raise ValueError("capacity admission sampling is missing or disrupted")
    health = [sample.get("health") for sample in samples]
    powers = [sample.get("power") for sample in samples if sample.get("power") is not None]
    expected_gateway_pid = live[0]["gateway_pid"]
    if (not all(isinstance(item, dict) and isinstance(item.get("admission"), dict)
                and item.get("process_id") == expected_gateway_pid and item.get("ok") is True
                for item in health)
            or len(powers) < 2
            or any(not isinstance(item, dict) or item.get("line_status") != "online" for item in powers)):
        raise ValueError("capacity health or power evidence is incomplete")
    summary.update(profile=PROFILE, repeat=1,
                   admission_samples=str(admission_path), admission=_admission_summary(samples))
    suite["runs"] = [summary]
    suite["aggregate"] = aggregate_runs([summary], profiles=(PROFILE,))
    return suite


async def run_capacity_suite(
    source: str | Path | dict,
    *,
    label: str,
    service_config: str,
    output_dir: str,
) -> Path:
    """Run one fixed capacity profile and save checked raw evidence.

    Flow: Freeze workload → Check service identity → Run load with sampler → Validate evidence → Return path
    """
    workload = load_capacity_workload(source)
    if not isinstance(label, str) or not label.strip() or len(label) > 100 or any(
        char in label for char in "\r\n"
    ):
        raise ValueError("label must contain one line with at most 100 characters")
    service = load_service_config(service_config)
    _check_service_controls(service)
    if any(case["max_tokens"] > service.max_output_tokens for case in workload["cases"]):
        raise ValueError("a capacity case exceeds the service output limit")
    output = _resolve(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    directory = output / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    runs_dir = directory / "runs"
    runs_dir.mkdir()
    admission_path = directory / "admission.jsonl"
    controls = workload["controls"]
    data = {
        "schema_version": 2,
        "label": label,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running",
        "profile": PROFILE,
        "workload": workload,
        "cases": workload["cases"],
        "case_hash": hash_config({"cases": workload["cases"]}),
        "schedule_hash": hash_config({
            "cycles": workload["cycles"], "controls": controls, "protocol": PROTOCOL,
        }),
        "measurement_protocol": PROTOCOL,
        "settings": _settings(service),
        "identity": None,
        "runs": [],
        "aggregate": {},
    }
    _write_json(directory / "suite.json", data)
    try:
        data["conditions_before"] = await asyncio.to_thread(_hardware_conditions)
        identity_before = await _running_identity(
            service, controls["health_timeout_s"], controls["health_max_bytes"])
    except BaseException as error:
        data.update(status="failed", error=f"{type(error).__name__}: {error}"[:1000])
        _write_json(directory / "suite.json", data)
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"failed capacity suite saved in {directory}") from error
    data["running_settings_before"] = identity_before
    try:
        data["native_token_counts"] = await _count_cases(service, workload["cases"])
    except BaseException as error:
        data.update(status="failed", error=f"{type(error).__name__}: {error}"[:1000])
        _write_json(directory / "suite.json", data)
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"failed capacity suite saved in {directory}") from error
    _write_json(directory / "suite.json", data)
    stop = asyncio.Event()
    sampler = asyncio.create_task(sample_admission(
        f"http://{service.host}:{service.port}", identity_before["gateway_pid"], stop,
        admission_path, interval_s=controls["admission_sample_interval_s"],
        power_interval_s=controls["power_sample_interval_s"],
        timeout_s=controls["health_timeout_s"], maximum_bytes=controls["health_max_bytes"],
    ))
    runner_cfg = {
        "service_config": service_config,
        "endpoint": "gateway",
        "mode": "closed_loop",
        "concurrency": controls["concurrency"],
        "max_outstanding": controls["concurrency"],
        "duration_s": controls["duration_s"],
        "max_requests": controls["max_requests"],
        "request_timeout_s": controls["request_timeout_s"],
        "warmup_requests": controls["warmup_requests"],
        "sample_interval_s": controls["sample_interval_s"],
        "seed": controls["seed"],
        "output_dir": str(runs_dir),
        "thresholds": controls["thresholds"],
        "workload": {"cases": workload["cases"]},
    }
    run_task = asyncio.create_task(run_experiment(runner_cfg))
    try:
        done, _ = await asyncio.wait((run_task, sampler), return_when=asyncio.FIRST_COMPLETED)
        if sampler in done and not run_task.done():
            sample_result = sampler.result()
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
            raise RuntimeError(f"capacity sampler stopped the run: {sample_result['stop_reason']}")
        run_dir = await run_task
        stop.set()
        sample_result = await sampler
        if sample_result["stop_reason"] is not None:
            raise RuntimeError(f"capacity sampler stopped the run: {sample_result['stop_reason']}")
        identity_after = await _running_identity(
            service, controls["health_timeout_s"], controls["health_max_bytes"])
        data["conditions_after"] = await asyncio.to_thread(_hardware_conditions)
        if any(identity_after[name] != identity_before[name]
               for name in ("gateway_pid", "engine_pid", "instance_id")):
            raise RuntimeError("service identity changed during the capacity run")
        manifest = read_json(run_dir / "manifest.json")
        run = summarize_run(run_dir, workload["cases"])
        run.update(profile=PROFILE, repeat=1, admission_samples=str(admission_path))
        data.update(status="completed", identity=identity(manifest), runs=[run],
                    running_settings_after=identity_after)
        data["aggregate"] = aggregate_runs([run], profiles=(PROFILE,))
        _write_json(directory / "suite.json", data)
        checked = check_capacity_suite(directory, directory)
        _write_json(directory / "suite.json", checked)
        return directory
    except BaseException as error:
        stop.set()
        if not run_task.done():
            run_task.cancel()
            await asyncio.gather(run_task, return_exceptions=True)
        if not sampler.done():
            await asyncio.gather(sampler, return_exceptions=True)
        partial = [str(path) for path in runs_dir.iterdir() if path.is_dir()]
        data.update(status="failed", error=f"{type(error).__name__}: {error}"[:1000],
                    partial_run_directories=partial)
        _write_json(directory / "suite.json", data)
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"failed capacity suite saved in {directory}") from error


def main(argv: list[str] | None = None) -> int:
    """Run one capacity measurement from the command line.

    Flow: Parse bounded inputs → Run capacity suite → Print artifact path → Return status
    """
    parser = argparse.ArgumentParser(description="Run one sequence and token capacity measurement.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run")
    run.add_argument("--config", required=True)
    run.add_argument("--service-config", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--label", required=True)
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(run_capacity_suite(
            args.config, label=args.label, service_config=args.service_config,
            output_dir=args.output_dir,
        ))
        print(result)
        return 0
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
