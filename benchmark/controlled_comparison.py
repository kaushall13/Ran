"""Prepare and compare small paired inference experiments.

JSON means JavaScript Object Notation. YAML means YAML Ain't Markup Language.
GPU means graphics processing unit.
Flow: Check recipe → Snapshot campaign → Collect ordered legs → Compare saved evidence
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
import yaml

from benchmark.capacity_suite import check_capacity_suite, load_capacity_workload, run_capacity_suite
from benchmark.idea_suite import aggregate_runs, compare_suites, load_suite, read_json, run_suite, summarize_run
from benchmark.prefill_suite import (
    check_prefill_suite, load_prefill_workload, read_prefill_settings, run_prefill_suite,
)
from inference.config import ROOT, load_service_config
from runtimes.settings import build_launch_spec
from telemetry.environment import capture_power_state, hash_config
from telemetry.gpu import sample_gpu

PHASE2 = ROOT / "Ideas" / "phase2"
ARTIFACT_ROOT = PHASE2 / "artifacts"
MAX_RECIPE_BYTES = 1024 * 1024
VERSION_ONE_FIELDS = {"version", "mode", "baseline_service", "candidate_service", "suite", "pairs"}
CAPACITY_STUDIES = {"sequence_capacity", "token_budget"}
PREFILL_STUDY = "chunked_prefill_budget"
SELECTED_METRICS = {
    "sequential": ("metrics.total_ms.p50", "metrics.first_output_ms.p50"),
    "concurrent": ("throughput.output_tokens_per_s", "metrics.total_ms.p50",
                   "metrics.first_output_ms.p50"),
    "overload": ("metrics.outcomes.completed", "metrics.outcomes.failed",
                 "metrics.outcomes.unknown"),
}
DECODE_METRICS = (
    "cases.short-prefill-long-decode.total_ms.p50",
    "cases.short-prefill-long-decode.completion_tokens.sum",
)
CAPACITY_METRICS = (
    "throughput.output_tokens_per_s", "throughput.requests_per_s",
    "metrics.total_ms.p50", "metrics.total_ms.p90",
    "metrics.first_output_ms.p50", "metrics.first_output_ms.p90",
    "metrics.queue_wait_ms.p50", "metrics.queue_wait_ms.p90",
    "metrics.upstream_ms.p50", "metrics.upstream_ms.p90",
    "metrics.completion_tokens.sum", "hardware.used_mib.max",
)
PREFILL_METRICS = (
    "long_prompt_first_output_ms.p50", "long_prompt_first_output_ms.p90",
    "decode_max_chunk_gap_ms.p50", "decode_max_chunk_gap_ms.p90",
    "decode_total_ms.p50", "decode_total_ms.p90",
    "active_wave_output_tokens_per_s", "suite_wall_output_tokens_per_s", "output_tokens",
)


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _file_hash(path: Path) -> str:
    """Hash one saved input file.

    Flow: File path supplied → Read bytes → Return SHA256 digest
    """
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_yaml(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) > MAX_RECIPE_BYTES:
        raise ValueError(f"configuration exceeds one mebibyte: {path}")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must contain a mapping: {path}")
    return value


def _normal_service(path: Path) -> tuple[dict, dict, Path]:
    service = _read_yaml(path)
    if set(service) - {"service", "backend", "admission", "timeouts", "request", "recovery", "telemetry"}:
        raise ValueError(f"unknown service settings in {path}")
    backend = service.get("backend")
    if not isinstance(backend, dict) or set(backend) - {"runtime", "config", "base_url"}:
        raise ValueError("unsupported backend settings")
    if not isinstance(backend.get("config"), str) or not backend["config"].strip():
        raise ValueError("backend config must contain a path")
    engine_path = _resolve(backend["config"])
    if not engine_path.is_file() or not _inside(engine_path, ROOT.resolve()):
        raise ValueError("engine configuration must be an existing repository file")
    engine = _read_yaml(engine_path)
    if engine.get("runtime") != "vllm":
        raise ValueError("the initial controlled comparison supports vLLM")
    runtime_cfg = load_service_config(path)
    if runtime_cfg.runtime != "vllm":
        raise ValueError("the initial controlled comparison supports vLLM")
    normalized = deepcopy(service)
    normalized["backend"]["config"] = "<engine-config>"
    normalized.setdefault("telemetry", {})["path"] = "<leg-telemetry>"
    engine["model_path"] = str(_resolve(engine["model_path"]))
    for key, default in (("dtype", "bfloat16"), ("port", 8001), ("max_model_len", 4096),
                         ("max_num_seqs", 2), ("tensor_parallel_size", 1),
                         ("gpu_memory_utilization", 0.85), ("enforce_eager", True)):
        engine.setdefault(key, default)
    return normalized, engine, engine_path


def _differences(old: Any, new: Any, prefix: str = "") -> dict[str, tuple[Any, Any]]:
    if isinstance(old, dict) and isinstance(new, dict):
        result = {}
        for key in old.keys() | new.keys():
            name = f"{prefix}.{key}" if prefix else key
            result.update(_differences(old.get(key), new.get(key), name))
        return result
    return {} if old == new else {prefix: (old, new)}


def _check_treatment(version: int, mode: str, study: str | None,
                     differences: dict[str, tuple[Any, Any]], old_service: dict,
                     new_service: dict, old_engine: dict, new_engine: dict) -> None:
    """Check one exact recipe treatment without accepting unrelated changes.

    Flow: Recipe settings supplied → Select version contract → Check exact fields and coupled limits → Return or reject
    """
    if version == 2:
        for service, engine in ((old_service, old_engine), (new_service, new_engine)):
            if service.get("admission", {}).get("max_in_flight") != engine.get("max_num_seqs"):
                raise ValueError("admission slots must equal engine sequence capacity")
    if version == 3:
        if study != PREFILL_STUDY:
            raise ValueError("version 3 requires the chunked prefill budget study")
        for service, engine in ((old_service, old_engine), (new_service, new_engine)):
            admission = service.get("admission", {})
            timeouts = service.get("timeouts", {})
            request = service.get("request", {})
            if (engine.get("runtime") != "vllm" or engine.get("max_num_seqs") != 8
                    or engine.get("max_model_len") != 4096 or engine.get("dtype") != "bfloat16"
                    or engine.get("gpu_memory_utilization") != 0.85
                    or engine.get("enforce_eager") is not False
                    or type(engine.get("max_num_batched_tokens")) is not int
                    or engine["max_num_batched_tokens"] < 8
                    or engine.get("enable_chunked_prefill") is not True
                    or admission.get("max_in_flight") != 8 or admission.get("max_queued") != 8
                    or admission.get("max_intake") != 16
                    or admission.get("max_tokens_in_flight") != 32768
                    or admission.get("max_queue_wait_s") != 30.0
                    or timeouts.get("total_budget_s") != 60.0
                    or timeouts.get("max_total_s") != 60.0
                    or timeouts.get("allow_override") is not True
                    or request.get("max_output_tokens") != 512):
                raise ValueError("prefill settings must keep the fixed Idea 6 service controls")
        if mode == "control":
            if differences:
                raise ValueError("control configurations must be identical")
            return
        if set(differences) != {"engine.max_num_batched_tokens"}:
            raise ValueError("prefill treatment must change max_num_batched_tokens only")
        return
    if mode == "control":
        if differences:
            raise ValueError("control configurations must be identical")
        return
    if version == 1:
        if differences != {"engine.enforce_eager": (True, False)}:
            raise ValueError("treatment mode permits eager true to false only")
        return
    if study == "sequence_capacity":
        expected = {"engine.max_num_seqs", "admission.max_in_flight"}
        if set(differences) != expected:
            raise ValueError("sequence capacity must change engine sequences and admission slots only")
        return
    if study == "token_budget":
        if set(differences) != {"admission.max_tokens_in_flight"}:
            raise ValueError("token budget must change admission.max_tokens_in_flight only")
        return
    raise ValueError("unsupported capacity study")


def load_recipe(path: str | Path) -> dict:
    """Load one recipe and check its paths, treatment, and pair count.

    Flow: Bounded YAML read → Check fields → Resolve services → Check declared change → Return recipe
    """
    source = _resolve(path)
    recipe = _read_yaml(source)
    version = recipe.get("version")
    required = VERSION_ONE_FIELDS if version == 1 else VERSION_ONE_FIELDS | {"study"}
    if type(version) is not int or version not in (1, 2, 3) or set(recipe) != required:
        raise ValueError("recipe must contain a supported version and its required fields")
    study = recipe.get("study")
    if version == 2 and study not in CAPACITY_STUDIES:
        raise ValueError("version 2 requires a supported capacity study")
    if version == 3 and study != PREFILL_STUDY:
        raise ValueError("version 3 requires the chunked prefill budget study")
    mode, pairs = recipe["mode"], recipe["pairs"]
    if mode not in ("control", "treatment"):
        raise ValueError("mode must be control or treatment")
    expected_pairs = 1 if mode == "control" else 3
    if type(pairs) is not int or pairs != expected_pairs:
        raise ValueError(f"{mode} mode requires {expected_pairs} pair(s)")
    names = ("baseline_service", "candidate_service", "suite")
    if any(not isinstance(recipe[key], str) or not recipe[key].strip() for key in names):
        raise ValueError("service and suite paths must contain text")
    paths = {key: _resolve(recipe[key]) for key in names}
    for key, selected in paths.items():
        if not selected.is_file() or not _inside(selected, ROOT):
            raise ValueError(f"{key} must name an existing repository file")
    old_service, old_engine, old_engine_path = _normal_service(paths["baseline_service"])
    new_service, new_engine, new_engine_path = _normal_service(paths["candidate_service"])
    diffs = _differences(old_service, new_service)
    diffs.update(_differences(old_engine, new_engine, "engine"))
    _check_treatment(version, mode, study, diffs, old_service, new_service, old_engine, new_engine)
    if version == 1:
        load_suite(paths["suite"])
    elif version == 2:
        load_capacity_workload(paths["suite"])
    else:
        load_prefill_workload(paths["suite"])
    return {**recipe, "source": str(source), "paths": {key: str(value) for key, value in paths.items()},
            "old_engine_path": str(old_engine_path), "new_engine_path": str(new_engine_path),
            "differences": {key: list(value) for key, value in diffs.items()},
            "suite_hash": hashlib.sha256(paths["suite"].read_bytes()).hexdigest()}


def _condition_order(recipe: dict) -> list[tuple[int, str]]:
    if recipe["mode"] == "control":
        return [(1, "A"), (1, "B")]
    return [(1, "A"), (1, "B"), (2, "B"), (2, "A"), (3, "A"), (3, "B")]


def prepare_comparison(config_path: str | Path) -> Path:
    """Snapshot a checked recipe and build ordered, leg-owned service files.

    Flow: Check recipe → Create campaign → Copy suite and settings → Save leg plan → Return path
    """
    recipe = load_recipe(config_path)
    if not _inside(ARTIFACT_ROOT.resolve(), PHASE2.resolve()):
        raise ValueError("artifact root must remain inside Ideas/phase2")
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    folder = ARTIFACT_ROOT / f"controlled-comparison-{uuid.uuid4().hex}"
    folder.mkdir(exist_ok=False)
    (folder / "inputs").mkdir()
    suite_snapshot = folder / "inputs" / "suite.yaml"
    workload_config_snapshot = source_suite_snapshot = None
    if recipe["version"] == 1:
        suite_snapshot.write_bytes(Path(recipe["paths"]["suite"]).read_bytes())
    elif recipe["version"] == 2:
        workload = load_capacity_workload(recipe["paths"]["suite"])
        suite_snapshot.write_text(yaml.safe_dump(workload, sort_keys=False), encoding="utf-8")
    else:
        workload = load_prefill_workload(recipe["paths"]["suite"])
        workload_config_snapshot = folder / "inputs" / "workload-config.yaml"
        workload_config_snapshot.write_bytes(Path(recipe["paths"]["suite"]).read_bytes())
        source_suite = Path(workload["source_suite"]).resolve()
        if not source_suite.is_file() or not _inside(source_suite, ROOT.resolve()):
            raise ValueError("prefill source suite must remain inside the repository")
        source_suite_snapshot = folder / "inputs" / "source-suite.yaml"
        source_suite_snapshot.write_bytes(source_suite.read_bytes())
        workload["source_suite"] = str(source_suite_snapshot)
        suite_snapshot.write_text(yaml.safe_dump(workload, sort_keys=False), encoding="utf-8")
    legs = []
    for number, condition in _condition_order(recipe):
        source_service = Path(recipe["paths"]["baseline_service" if condition == "A" else "candidate_service"])
        service_data = _read_yaml(source_service)
        engine_source = Path(recipe["old_engine_path"] if condition == "A" else recipe["new_engine_path"])
        leg_id = f"pair-{number:02d}-{condition}"
        leg_dir = folder / leg_id
        leg_dir.mkdir()
        engine_target, service_target = leg_dir / "engine.yaml", leg_dir / "service.yaml"
        engine_data = _read_yaml(engine_source)
        engine_target.write_text(yaml.safe_dump(engine_data, sort_keys=False), encoding="utf-8")
        service_data["backend"]["config"] = str(engine_target)
        service_data.setdefault("telemetry", {})["path"] = str(leg_dir / "service.jsonl")
        service_target.write_text(yaml.safe_dump(service_data, sort_keys=False), encoding="utf-8")
        cfg = load_service_config(service_target)
        interpreter = ROOT / ".venv" / "bin" / "python"
        spec = build_launch_spec(cfg.runtime, dict(cfg.model), interpreter)
        (leg_dir / "launch.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        input_hashes = {
            "suite": _file_hash(suite_snapshot),
            "engine": _file_hash(engine_target),
            "service": _file_hash(service_target),
            "launch": _file_hash(leg_dir / "launch.json"),
        }
        if recipe["version"] == 3:
            input_hashes.update({
                "workload_config": _file_hash(workload_config_snapshot),
                "source_suite": _file_hash(source_suite_snapshot),
            })
        legs.append({"id": leg_id, "pair": number, "condition": condition, "status": "prepared",
                     "directory": str(leg_dir), "service_config": str(service_target),
                     "suite_snapshot": str(suite_snapshot), "launch": spec,
                     "input_hashes": input_hashes,
                     "run_directory": None, "instance_id": None})
    recipe_copy = folder / "recipe.yaml"
    recipe_copy.write_bytes(Path(recipe["source"]).read_bytes())
    campaign = {"schema_version": 2, "campaign_id": folder.name,
                "created_utc": datetime.now(timezone.utc).isoformat(), "status": "prepared",
                "recipe_version": recipe["version"], "study": recipe.get("study"),
                "mode": recipe["mode"], "recipe": str(recipe_copy), "recipe_hash": hash_config(recipe),
                "recipe_file_hash": _file_hash(recipe_copy),
                "source_suite_hash": (_file_hash(source_suite_snapshot)
                                      if source_suite_snapshot else recipe["suite_hash"]),
                "suite_hash": _file_hash(suite_snapshot),
                "workload_config_snapshot": (str(workload_config_snapshot)
                                              if workload_config_snapshot else None),
                "source_suite_snapshot": (str(source_suite_snapshot) if source_suite_snapshot else None),
                "workload_config_hash": (_file_hash(workload_config_snapshot)
                                         if workload_config_snapshot else None),
                "differences": recipe["differences"],
                "legs": legs, "comparisons": None}
    _atomic_json(folder / "manifest.json", campaign)
    return folder


@contextmanager
def _campaign_lock(folder: Path):
    stream = (folder / ".collector.lock").open("a+")
    try:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another collector owns this campaign") from error
        yield
    finally:
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _verify_recipe_snapshot(campaign: dict, folder: Path) -> None:
    if campaign.get("recipe_version", 1) == 1:
        return
    recipe_path = Path(campaign.get("recipe", "")).resolve()
    if (not _inside(recipe_path, folder.resolve()) or not recipe_path.is_file()
            or _file_hash(recipe_path) != campaign.get("recipe_file_hash")):
        raise ValueError("campaign recipe snapshot is missing or changed")


def _verify_leg_inputs(campaign: dict, leg: dict, folder: Path) -> None:
    """Verify frozen campaign files before collection or comparison.

    Flow: Campaign leg supplied → Resolve four saved files → Compare SHA256 hashes → Return or reject
    """
    hashes = leg.get("input_hashes")
    paths = {
        "suite": Path(leg.get("suite_snapshot", "")).resolve(),
        "engine": (Path(leg.get("directory", "")) / "engine.yaml").resolve(),
        "service": Path(leg.get("service_config", "")).resolve(),
        "launch": (Path(leg.get("directory", "")) / "launch.json").resolve(),
    }
    if campaign.get("recipe_version") == 3:
        paths.update({
            "workload_config": Path(campaign.get("workload_config_snapshot", "")).resolve(),
            "source_suite": Path(campaign.get("source_suite_snapshot", "")).resolve(),
        })
    if (not isinstance(hashes, dict) or set(hashes) != set(paths)
            or any(not _inside(path, folder.resolve()) or not path.is_file() for path in paths.values())
            or any(_file_hash(path) != hashes[name] for name, path in paths.items())
            or hashes["suite"] != campaign.get("suite_hash")):
        raise ValueError("campaign input snapshot is missing or changed")
    if campaign.get("recipe_version") == 3 and (
        hashes["workload_config"] != campaign.get("workload_config_hash")
        or hashes["source_suite"] != campaign.get("source_suite_hash")
    ):
        raise ValueError("campaign workload source snapshot is missing or changed")


def _engine_sequence_count(process_id: int, proc_root: Path = Path("/proc")) -> int:
    """Read the effective sequence argument from one bounded process command line.

    Flow: Engine process supplied → Read at most 64 KiB → Parse one native argument → Return its positive value
    """
    if type(process_id) is not int or process_id <= 0:
        raise ValueError("engine process identity must be a positive integer")
    with (proc_root / str(process_id) / "cmdline").open("rb") as stream:
        raw = stream.read(65537)
    if len(raw) > 65536:
        raise ValueError("engine command line exceeds 64 KiB")
    arguments = [item.decode(errors="strict") for item in raw.split(b"\0") if item]
    values = []
    for index, argument in enumerate(arguments):
        if argument == "--max-num-seqs" and index + 1 < len(arguments):
            values.append(arguments[index + 1])
        elif argument.startswith("--max-num-seqs="):
            values.append(argument.partition("=")[2])
    if len(values) != 1:
        raise ValueError("engine command line must contain one --max-num-seqs value")
    try:
        value = int(values[0])
    except ValueError as error:
        raise ValueError("engine --max-num-seqs value must be an integer") from error
    if value <= 0:
        raise ValueError("engine --max-num-seqs value must be positive")
    return value


def _bounded_response_json(client: httpx.Client, url: str) -> dict:
    """Read one local JSON response without buffering an unbounded body.

    Flow: Local address supplied → Stream at most 64 KiB → Decode mapping → Return data
    """
    body = bytearray()
    with client.stream("GET", url) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes(chunk_size=8192):
            body.extend(chunk)
            if len(body) > 65536:
                raise RuntimeError("service observation exceeds 64 KiB")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise RuntimeError("service observation must contain a mapping")
    return value


def _service_observations(cfg, expected_version: str) -> dict:
    """Check the running gateway and engine identity before and after a leg.

    Flow: Service config supplied → Read health, readiness, and engine info → Check idle state → Return observations
    """
    engine_root = f"http://127.0.0.1:{cfg.model.get('port', 8001)}"
    with httpx.Client(timeout=2.0) as client:
        h = _bounded_response_json(client, f"http://{cfg.host}:{cfg.port}/health")
        r = _bounded_response_json(client, f"http://{cfg.host}:{cfg.port}/ready")
        e = _bounded_response_json(client, engine_root + "/_control/info")
    admission = h.get("admission", {})
    expected_admission = {
        "max_in_flight": cfg.admission.max_in_flight,
        "max_queued": cfg.admission.max_queued,
        "max_intake": cfg.admission.max_intake,
        "max_tokens_in_flight": cfg.admission.max_tokens_in_flight,
    }
    observed_admission = {key: admission.get(key) for key in expected_admission}
    engine_pid = e.get("process_id")
    engine_sequences = _engine_sequence_count(engine_pid)
    prefill_settings = (read_prefill_settings(cfg, engine_pid)
                       if "max_num_batched_tokens" in cfg.model
                       or "enable_chunked_prefill" in cfg.model else None)
    idle = (r.get("ready") is True and h.get("ok") is True
            and admission.get("in_flight") == 0 and admission.get("queued") == 0
            and admission.get("reserved_tokens_in_flight") == 0
            and h.get("abort_pending") == 0 and not any(e.get("active", {}).values()))
    if (not idle or e.get("runtime") != cfg.runtime or not e.get("instance_id")
            or e.get("engine_version") != expected_version
            or h.get("model") != cfg.model.get("logical_name")
            or observed_admission != expected_admission
            or engine_sequences != cfg.model.get("max_num_seqs", 2)):
        raise RuntimeError("gateway or engine is not ready, idle, or identity-matched")
    result = {"gateway_pid": h.get("process_id"), "engine_pid": engine_pid,
              "runtime": e.get("runtime"), "engine_version": e.get("engine_version"),
              "instance_id": e.get("instance_id"), "idle": idle,
              "admission": observed_admission, "engine_max_num_seqs": engine_sequences,
              "readback": {"admission": "gateway /health",
                           "engine_max_num_seqs": f"/proc/{engine_pid}/cmdline"}}
    if prefill_settings is not None:
        result["engine_prefill_settings"] = prefill_settings
        result["readback"]["engine_prefill_settings"] = f"/proc/{engine_pid}/cmdline"
    return result


def _leg_instance_id(leg: dict) -> str | None:
    """Read an engine identity from current or historical leg evidence.

    Flow: Completed leg supplied → Prefer its pre-run observation → Fall back to its legacy field → Return identity
    """
    observed = leg.get("service_before")
    if isinstance(observed, dict) and isinstance(observed.get("instance_id"), str):
        return observed["instance_id"]
    value = leg.get("instance_id")
    return value if isinstance(value, str) else None


def _require_fresh_service(campaign: dict, before: dict) -> None:
    """Require a new engine instance and gateway process for each leg.

    Flow: Prior completed legs and current service supplied → Compare process identities → Return or reject
    """
    if not isinstance(before.get("instance_id"), str) or not before["instance_id"]:
        raise ValueError("service observation has no engine instance identity")
    if type(before.get("gateway_pid")) is not int or before["gateway_pid"] <= 0:
        raise ValueError("service observation has no gateway process identity")
    if type(before.get("engine_pid")) is not int or before["engine_pid"] <= 0:
        raise ValueError("service observation has no engine process identity")
    for old in campaign["legs"]:
        if old.get("status") != "completed":
            continue
        if _leg_instance_id(old) == before["instance_id"]:
            raise ValueError("restart the engine before collecting another leg")
        old_after = old.get("service_after") or {}
        if old_after.get("gateway_pid") == before["gateway_pid"]:
            raise ValueError("restart the gateway before collecting another leg")


def _conditions() -> dict:
    power, gpu = capture_power_state(), sample_gpu()
    if power.get("line_status") != "online":
        raise RuntimeError("external power must be online before collection")
    used, total, temperature = gpu.get("used_mib"), gpu.get("total_mib"), gpu.get("temp_c")
    values = (used, total, temperature)
    if (any(type(value) not in (int, float) or not math.isfinite(value) for value in values)
            or total <= 0 or used < 0 or temperature < 0):
        raise RuntimeError("GPU temperature and memory observations are required")
    if used / total >= 0.92:
        raise RuntimeError("GPU memory use exceeds the collection limit")
    if gpu["temp_c"] > 80:
        raise RuntimeError("GPU temperature exceeds the collection limit")
    if gpu.get("thermal_throttle") is not False:
        raise RuntimeError("GPU thermal-throttle evidence is missing or active")
    return {"power": power, "gpu": gpu}


def collect_leg(campaign_dir: str | Path, leg_id: str) -> Path:
    """Collect the next prepared leg from an operator-started idle service.

    Flow: Lock campaign → Check next leg and conditions → Mark active → Run suite → Check final identity → Save status
    On error: Preserve completed subruns and mark the leg failed
    """
    folder = _resolve(campaign_dir)
    if not _inside(folder, PHASE2.resolve()) or not folder.is_dir():
        raise ValueError("campaign must be inside Ideas/phase2")
    with _campaign_lock(folder):
        manifest_path = folder / "manifest.json"
        campaign = read_json(manifest_path)
        pending = next((leg for leg in campaign["legs"] if leg["status"] != "completed"), None)
        if pending is None or pending["id"] != leg_id or pending["status"] != "prepared":
            raise ValueError("collect legs in the saved order, once each")
        leg = pending
        if campaign.get("recipe_version", 1) >= 2:
            _verify_leg_inputs(campaign, leg, folder)
        if campaign.get("recipe_version", 1) == 3:
            _verify_recipe_snapshot(campaign, folder)
        cfg = load_service_config(leg["service_config"])
        conditions, before = _conditions(), _service_observations(cfg, leg["launch"]["engine_version"])
        _require_fresh_service(campaign, before)
        previous = next((old for old in reversed(campaign["legs"])
                         if old["status"] == "completed"), None)
        if previous:
            previous_temp = previous["conditions_after"]["gpu"].get("temp_c")
            current_temp = conditions["gpu"].get("temp_c")
            if previous_temp is not None and current_temp is not None and abs(previous_temp - current_temp) > 3:
                raise ValueError("wait for comparable GPU temperature before the next leg")
        leg.update(status="running", conditions_before=conditions, service_before=before,
                   instance_id=before["instance_id"])
        campaign["status"] = "running"
        _atomic_json(manifest_path, campaign)
        try:
            if campaign.get("recipe_version", 1) == 2:
                run_dir = asyncio.run(run_capacity_suite(
                    leg["suite_snapshot"], label=leg_id, service_config=leg["service_config"],
                    output_dir=str(Path(leg["directory"]) / "benchmark")))
            elif campaign.get("recipe_version", 1) == 3:
                run_dir = asyncio.run(run_prefill_suite(
                    leg["suite_snapshot"], label=leg_id, service_config=leg["service_config"],
                    output_dir=str(Path(leg["directory"]) / "benchmark")))
                check_prefill_suite(run_dir, folder)
            else:
                run_dir = asyncio.run(run_suite(
                    leg["suite_snapshot"], label=leg_id, service_config=leg["service_config"],
                    output_dir=str(Path(leg["directory"]) / "benchmark"), repeats=1))
            suite = read_json(run_dir / "suite.json")
            leg.update(run_directory=str(run_dir), suite_status=suite["status"])
            _atomic_json(manifest_path, campaign)
            after = _service_observations(cfg, leg["launch"]["engine_version"])
            conditions_after = _conditions()
            if before["instance_id"] != after["instance_id"]:
                raise RuntimeError("engine instance changed during collection")
            if before["gateway_pid"] != after["gateway_pid"]:
                raise RuntimeError("gateway process changed during collection")
            if before.get("engine_pid") != after.get("engine_pid"):
                raise RuntimeError("engine process changed during collection")
            leg.update(status="completed", run_directory=str(run_dir), suite_status=suite["status"],
                       service_after=after, conditions_after=conditions_after)
        except BaseException as error:
            leg.update(status="failed", failure=f"{type(error).__name__}: {error}"[:512])
            campaign["status"] = "incomplete"
            _atomic_json(manifest_path, campaign)
            raise
        campaign["status"] = "completed" if all(item["status"] == "completed" for item in campaign["legs"]) else "running"
        _atomic_json(manifest_path, campaign)
        return Path(leg["run_directory"])


def _checked_suite(run_dir: Path, campaign_dir: Path) -> dict:
    """Rebuild suite measurements from campaign-contained raw run files.

    Flow: Suite directory supplied → Check every raw path → Recompute run evidence → Return verified suite
    """
    run_dir = run_dir.resolve()
    if not _inside(run_dir, campaign_dir.resolve()) or not run_dir.is_dir():
        raise ValueError("suite artifacts must remain inside the campaign directory")
    suite = read_json(run_dir / "suite.json")
    if suite.get("status") != "completed" or suite.get("planned_repeats") != 1:
        raise ValueError("suite is incomplete or does not use one planned repeat")
    cases = suite.get("cases")
    if not isinstance(cases, list) or len(cases) != 10:
        raise ValueError("suite must preserve all ten workload cases")
    expected_case_ids = {case.get("case_id") for case in cases if isinstance(case, dict)}
    if len(expected_case_ids) != 10 or None in expected_case_ids:
        raise ValueError("suite case identifiers are invalid")
    recorded = suite.get("runs")
    if not isinstance(recorded, list) or len(recorded) != 3 or not all(isinstance(item, dict) for item in recorded):
        raise ValueError("suite must contain one run for each profile")
    if {(item.get("profile"), item.get("repeat")) for item in recorded} != {
        ("sequential", 1), ("concurrent", 1), ("overload", 1)
    }:
        raise ValueError("suite profiles or repeat numbers are invalid")
    rebuilt = []
    for item in recorded:
        raw_dir = Path(item.get("directory", "")).resolve()
        if not _inside(raw_dir, campaign_dir.resolve()) or not raw_dir.is_dir():
            raise ValueError("raw run files must remain inside the campaign directory")
        summary = summarize_run(raw_dir, cases)
        if (summary["run_id"] != item.get("run_id")
                or summary["workload_hash"] != item.get("workload_hash")):
            raise ValueError("saved suite run identity differs from raw evidence")
        if summary["stop_reason"] is not None or summary["context_check"]["over_capacity"]:
            raise ValueError("raw run stopped early or exceeded model context")
        if item["profile"] in ("sequential", "concurrent"):
            if summary["case_counts"] != {case_id: 1 for case_id in expected_case_ids}:
                raise ValueError("normal profile does not contain each case exactly once")
            metrics = summary["metrics"]
            if (metrics["outcomes"]["completed"] != 10
                    or metrics["prompt_tokens"]["known_requests"] != 10
                    or metrics["completion_tokens"]["known_requests"] != 10):
                raise ValueError("normal profile has incomplete outcomes or token usage")
            parity = metrics["admission_parity"]
            if parity["missing_pairs"] != 0 or parity["mismatches"] != 0:
                raise ValueError("normal profile has missing or mismatched prompt-token evidence")
        rebuilt.append({**summary, "profile": item["profile"], "repeat": item["repeat"]})
    suite["runs"] = rebuilt
    suite["aggregate"] = aggregate_runs(rebuilt)
    return suite


def _selected_values(suite: dict) -> dict[str, float | int | None]:
    values = {}
    if "prefill" in suite.get("aggregate", {}):
        metrics = suite["aggregate"]["prefill"]
        for name in PREFILL_METRICS:
            stat = metrics.get(name, {})
            value = stat.get("median") if isinstance(stat, dict) else None
            values[f"prefill.{name}"] = value if type(value) in (int, float) else None
        return values
    if "capacity" in suite.get("aggregate", {}):
        metrics = suite["aggregate"]["capacity"]
        for name in CAPACITY_METRICS:
            stat = metrics.get(name, {})
            value = stat.get("median") if isinstance(stat, dict) else None
            values[f"capacity.{name}"] = value if type(value) in (int, float) else None
        return values
    for profile, paths in SELECTED_METRICS.items():
        metrics = suite["aggregate"].get(profile, {})
        for name in paths:
            stat = metrics.get(name, {})
            value = stat.get("median") if isinstance(stat, dict) else None
            values[f"{profile}.{name}"] = value if type(value) in (int, float) else None
        if profile == "overload":
            for name, stat in metrics.items():
                if name.startswith("metrics.outcomes.counts."):
                    value = stat.get("median") if isinstance(stat, dict) else None
                    values[f"{profile}.{name}"] = value if type(value) in (int, float) else None
    for profile in ("sequential", "concurrent"):
        metrics = suite["aggregate"].get(profile, {})
        for name in DECODE_METRICS:
            stat = metrics.get(name, {})
            value = stat.get("median") if isinstance(stat, dict) else None
            values[f"{profile}.{name}"] = value if type(value) in (int, float) else None
    return values


def _paired_summary(pairs: list[dict]) -> dict:
    """Summarize selected changes across paired conditions.

    Flow: Paired values supplied → Calculate absolute and relative changes → Return medians and observed ranges
    """
    names = sorted(set().union(*(pair.get("metrics", {}).keys() for pair in pairs)))
    summary = {}
    for name in names:
        changes = [pair.get("metrics", {}).get(name, {}).get("relative_change_pct") for pair in pairs]
        known = [value for value in changes if type(value) in (int, float)]
        summary[name] = {
            "pair_changes_pct": changes,
            "known_pairs": len(known),
            "median_change_pct": statistics.median(known) if known else None,
            "min_change_pct": min(known) if known else None,
            "max_change_pct": max(known) if known else None,
        }
    return summary


def _identity_reasons(legs: list[dict]) -> list[str]:
    reasons = []
    seen_instances, seen_gateways = set(), set()
    for leg in legs:
        before, after = leg.get("service_before") or {}, leg.get("service_after") or {}
        instance = before.get("instance_id") or leg.get("instance_id")
        gateway = before.get("gateway_pid")
        if not instance or not gateway:
            reasons.append(f"{leg.get('id')} has missing process identity evidence")
            continue
        if instance in seen_instances or gateway in seen_gateways:
            reasons.append(f"{leg.get('id')} reused an engine or gateway identity")
        seen_instances.add(instance)
        seen_gateways.add(gateway)
        if (instance != after.get("instance_id") or gateway != after.get("gateway_pid")
                or before.get("engine_pid") != after.get("engine_pid")):
            reasons.append(f"{leg.get('id')} changed service identity during collection")
    return reasons


def _checked_setting_changes(campaign: dict, legs: dict[str, dict]) -> dict[str, dict]:
    """Recheck treatment settings from saved leg-owned configuration snapshots.

    Flow: Pair snapshots supplied → Normalize both settings → Check declared treatment → Return exact changes
    """
    old_service, old_engine, _ = _normal_service(Path(legs["A"]["service_config"]))
    new_service, new_engine, _ = _normal_service(Path(legs["B"]["service_config"]))
    differences = _differences(old_service, new_service)
    differences.update(_differences(old_engine, new_engine, "engine"))
    _check_treatment(campaign.get("recipe_version", 1), campaign["mode"], campaign.get("study"),
                     differences, old_service, new_service, old_engine, new_engine)
    recorded = campaign.get("differences")
    if recorded != {key: list(value) for key, value in differences.items()}:
        raise ValueError("campaign differences do not match saved treatment snapshots")
    return {key: {"before": value[0], "after": value[1]}
            for key, value in differences.items()}


def compare_campaign(campaign_dir: str | Path) -> dict:
    """Compare complete saved legs and retain a compact verified metric set.

    Flow: Read campaign → Rebuild raw evidence → Check identities and settings → Save paired summary
    """
    folder = _resolve(campaign_dir)
    if not _inside(folder, PHASE2.resolve()):
        raise ValueError("campaign must be inside Ideas/phase2")
    path = folder / "manifest.json"
    campaign = read_json(path)
    if campaign.get("mode") not in ("control", "treatment") or not isinstance(campaign.get("legs"), list):
        raise ValueError("campaign manifest has an invalid mode or leg list")
    version = campaign.get("recipe_version", 1)
    if (type(version) is not int or version not in (1, 2, 3)
            or (version == 2 and campaign.get("study") not in CAPACITY_STUDIES)):
        raise ValueError("campaign manifest has an invalid recipe version or study")
    if version == 3 and campaign.get("study") != PREFILL_STUDY:
        raise ValueError("campaign manifest has an invalid recipe version or study")
    expected = _condition_order({"mode": campaign.get("mode")})
    actual = [(leg.get("pair"), leg.get("condition")) for leg in campaign.get("legs", [])]
    if actual != expected or any(leg.get("status") != "completed" for leg in campaign["legs"]):
        raise ValueError("campaign has incomplete legs")
    identity_errors = _identity_reasons(campaign["legs"])
    if version >= 2:
        _verify_recipe_snapshot(campaign, folder)
        for leg in campaign["legs"]:
            _verify_leg_inputs(campaign, leg, folder)
    pairs = []
    for number in sorted({leg["pair"] for leg in campaign["legs"]}):
        legs = {leg["condition"]: leg for leg in campaign["legs"] if leg["pair"] == number}
        reasons = [reason for reason in identity_errors
                   if any(leg["id"] in reason for leg in legs.values())]
        pair = {"pair": number, "compatible": False, "reasons": reasons,
                "setting_changes": {}, "metrics": {}}
        try:
            if campaign.get("recipe_version", 1) == 2:
                a = check_capacity_suite(Path(legs["A"]["run_directory"]), folder)
                b = check_capacity_suite(Path(legs["B"]["run_directory"]), folder)
            elif campaign.get("recipe_version", 1) == 3:
                a = check_prefill_suite(Path(legs["A"]["run_directory"]), folder)
                b = check_prefill_suite(Path(legs["B"]["run_directory"]), folder)
            else:
                a = _checked_suite(Path(legs["A"]["run_directory"]), folder)
                b = _checked_suite(Path(legs["B"]["run_directory"]), folder)
            result = compare_suites(a, b)
            changes = result["setting_changes"]
            expected_changes = _checked_setting_changes(campaign, legs)
            if changes != expected_changes:
                result["reasons"].append("measured settings differ from saved treatment snapshots")
            pair.update(compatible=result["compatible"] and not result["reasons"],
                        reasons=sorted(set(pair["reasons"] + result["reasons"])), setting_changes=changes)
            old_values, new_values = _selected_values(a), _selected_values(b)
            for name in sorted(old_values.keys() | new_values.keys()):
                before, after = old_values.get(name), new_values.get(name)
                absolute = after - before if before is not None and after is not None else None
                relative = (absolute / before * 100
                            if absolute is not None and before not in (None, 0) else None)
                pair["metrics"][name] = {"before": before, "after": after,
                                         "absolute_change": absolute, "relative_change_pct": relative}
        except (OSError, AttributeError, KeyError, TypeError, ValueError) as error:
            pair["reasons"] = sorted(set(pair["reasons"] + [f"raw evidence check failed: {error}"[:512]]))
        if any(leg["id"] in reason for reason in identity_errors for leg in legs.values()):
            pair["compatible"] = False
        pairs.append(pair)
    output = {"campaign_id": campaign["campaign_id"], "mode": campaign["mode"],
              "recipe_version": campaign.get("recipe_version", 1), "study": campaign.get("study"),
              "valid": all(pair["compatible"] for pair in pairs), "pairs": pairs,
              "summary": _paired_summary(pairs),
              "interpretation": "Exploratory observations. A valid comparison does not require a speedup."}
    campaign["comparisons"] = output
    _atomic_json(path, campaign)
    _atomic_json(folder / "comparison.json", output)
    return output


def main(argv: list[str] | None = None) -> int:
    """Prepare, collect, or compare one campaign from the command line.

    Flow: Parse command → Run bounded operation → Print result → Return status
    """
    parser = argparse.ArgumentParser(description="Collect and compare controlled inference runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", default="Ideas/phase2/controlled-comparison.yaml")
    collect = commands.add_parser("collect")
    collect.add_argument("--campaign", required=True)
    collect.add_argument("--leg", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--campaign", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            print(prepare_comparison(args.config))
            return 0
        if args.command == "collect":
            print(collect_leg(args.campaign, args.leg))
            return 0
        comparison = compare_campaign(args.campaign)
        print(json.dumps(comparison, indent=2, allow_nan=False))
        return 0 if comparison["valid"] else 1
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, httpx.HTTPError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
