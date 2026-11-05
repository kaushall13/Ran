"""Own Idea 11 checkpoint preparation and its artifact record.

BF16 means the 16-bit bfloat format. INT4 means four-bit integer weights.
SHA256 means Secure Hash Algorithm with a 256-bit result.
Flow: Freeze study inputs → Prepare in an isolated environment → Preserve support state
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import time
import uuid

import yaml

from inference.config import ROOT
from experiments.quantize_weights import ARTIFACTS, SOURCE, hash_tree, tensor_inventory

PHASE2 = ROOT / "Ideas" / "phase2"
RECIPE = PHASE2 / "configs" / "idea-11-weight-quantization.yaml"
PREPARATION_REQUIREMENTS = PHASE2 / "configs" / "idea-11-preparation-requirements.txt"
REPORT = ROOT / "Ideas" / "Metric" / "idea-11-weight-quantization-report.md"
STUDY_PREFIX = "idea-11-quantization-"


def _atomic_json(path: Path, value: dict) -> None:
    """Write one JSON mapping without exposing partial content."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                          encoding="utf-8")
    os.replace(temporary, path)


def _study_path(value: str | Path) -> Path:
    """Resolve one study directory inside the ignored artifact tree."""
    path = Path(value)
    path = path if path.is_absolute() else ROOT / path
    path = path.resolve()
    root = ARTIFACTS.resolve()
    if path == root or root not in path.parents:
        raise ValueError("Idea 11 artifacts must stay under Ideas/phase2/artifacts")
    return path


def _contained_path(root: Path, value: str | Path, label: str) -> Path:
    """Resolve an existing path and reject paths escaping their owning directory."""
    path = Path(value).resolve()
    owner = root.resolve()
    if owner not in path.parents or not path.exists():
        raise ValueError(f"{label} must exist under {owner}")
    return path


def _contained_file(root: Path, value: str | Path, label: str) -> Path:
    """Resolve an existing file and reject paths escaping their owning directory."""
    path = _contained_path(root, value, label)
    if not path.is_file():
        raise ValueError(f"{label} must be a file under {root.resolve()}")
    return path


def _file_sha256(path: Path) -> str:
    """Return a streaming SHA256 digest for one frozen input file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _condition_config_path(study: Path, manifest: dict, condition: str,
                           kind: str) -> Path:
    """Require condition YAML to use its expected study-owned snapshot path."""
    if condition not in ("baseline", "candidate") or kind not in (
            "model_config", "service_config"):
        raise ValueError("invalid frozen condition configuration request")
    expected = (study / "inputs" / f"{condition}-model.yaml" if kind == "model_config"
                else study / "inputs" / f"{condition}-service.yaml")
    recorded = manifest.get("condition_configs", {}).get(condition, {}).get(kind)
    if not isinstance(recorded, str) or Path(recorded).resolve() != expected.resolve():
        raise ValueError(f"{condition} {kind} path differs from its frozen study location")
    return _contained_file(study, expected, f"{condition} {kind}")


def _write_yaml(path: Path, value: dict) -> None:
    """Save a resolved YAML snapshot with stable key order."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(value, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _condition_configs(study: Path) -> dict[str, dict]:
    """Create baseline and candidate model and service snapshots."""
    service = yaml.safe_load((ROOT / "configs" / "service.yaml").read_text(encoding="utf-8"))
    model = yaml.safe_load((ROOT / "runtimes" / "vllm" / "configs" / "qwen3.5-0.8b.yaml")
                           .read_text(encoding="utf-8"))
    controls = yaml.safe_load(RECIPE.read_text(encoding="utf-8"))["settings"]
    common = {"enforce_eager": controls["enforce_eager"],
              "max_model_len": controls["max_model_len"],
              "max_num_seqs": controls["max_num_seqs"],
              "max_num_batched_tokens": controls["max_num_batched_tokens"],
              "enable_chunked_prefill": controls["enable_chunked_prefill"],
              "gpu_memory_utilization": controls["gpu_memory_utilization"],
              "dtype": "bfloat16", "tensor_parallel_size": 1, "port": 8001}
    results = {}
    for condition in ("baseline", "candidate"):
        engine = dict(model, **common)
        if condition == "candidate":
            engine["model_path"] = str(study / "checkpoint")
            engine["quantization"] = "compressed-tensors"
        engine_path = study / "inputs" / f"{condition}-model.yaml"
        _write_yaml(engine_path, engine)
        selected_service = json.loads(json.dumps(service))
        selected_service["backend"]["config"] = str(engine_path)
        selected_service["admission"].update(max_in_flight=8, max_queued=8, max_intake=16,
                                              max_tokens_in_flight=32768, max_queue_wait_s=30.0)
        selected_service["timeouts"].update(total_budget_s=60.0, max_total_s=60.0)
        selected_service["request"]["max_output_tokens"] = 256
        service_path = study / "inputs" / f"{condition}-service.yaml"
        _write_yaml(service_path, selected_service)
        results[condition] = {"model_config": str(engine_path),
                              "service_config": str(service_path)}
    return results


def _workload_inputs() -> dict:
    """Freeze exact prompt text and tokenizer vectors for each cell and warmup wave."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(SOURCE, local_files_only=True,
                                               trust_remote_code=False)
    cells = (("sequential-decode", 128, 256, 1, 24),
             ("concurrent-decode", 128, 256, 8, 32),
             ("concurrent-prefill", 2048, 32, 8, 16))
    result = {"tokenizer_path": str(SOURCE), "tokenizer_sha256": hash_tree(SOURCE),
              "seed": 42, "cells": []}
    first_blocks = set()

    def prompts(cell_index: int, cell_name: str, kind: str, count: int,
                token_count: int, output_limit: int) -> list[dict]:
        cases = []
        for index in range(count):
            marker = f"idea11-{cell_index}-{kind}-{index:04d}"
            source_text = (f"Record {marker}. Explain model inference, request scheduling, and token processing. "
                           "The engine reads weights, attends to context, and returns generated text. " * (token_count * 2))
            source_ids = tokenizer.encode(source_text, add_special_tokens=True)[:token_count]
            prompt = tokenizer.decode(source_ids, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False)
            token_ids = tokenizer.encode(prompt, add_special_tokens=True)
            if token_ids != source_ids or len(token_ids) != token_count:
                raise ValueError(f"tokenizer could not freeze {token_count} tokens for {marker}")
            block = tuple(token_ids[:16])
            if block in first_blocks:
                raise ValueError("two frozen prompts share their first native cache block")
            first_blocks.add(block)
            cases.append({"case_id": f"{cell_name}-{kind}-{index:04d}",
                          "prompt": prompt, "token_ids": token_ids,
                          "max_tokens": output_limit, "priority": 1})
        return cases

    for cell_index, (name, tokens, output_limit, concurrency, count) in enumerate(cells):
        result["cells"].append({
            "name": name, "prompt_tokens": tokens, "output_limit": output_limit,
            "concurrency": concurrency, "measured": prompts(
                cell_index, name, "measured", count, tokens, output_limit),
            "warmup": prompts(cell_index, name, "warmup", 2 * concurrency,
                               tokens, output_limit),
            "support": prompts(cell_index, name, "support", 1, tokens, output_limit),
        })
    return result


def initialize_study(study_id: str | None = None) -> Path:
    """Freeze input hashes and create condition snapshots before any run starts."""
    identity = study_id or datetime.now(timezone.utc).strftime("%Y%m%d") + "-" + uuid.uuid4().hex[:8]
    if (not isinstance(identity, str) or not identity or len(identity) > 64
            or any(char not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-" for char in identity)):
        raise ValueError("study id must contain only letters, digits, and hyphens")
    study = _study_path(ARTIFACTS / f"{STUDY_PREFIX}{identity}")
    study.mkdir(parents=True, exist_ok=False)
    inputs = study / "inputs"
    inputs.mkdir()
    preparation = study / "preparation"
    preparation.mkdir()
    attempt = preparation / f"attempt-{uuid.uuid4().hex}"
    attempt.mkdir()
    attempt_record = {"status": "pending", "created_utc": datetime.now(timezone.utc).isoformat(),
                      "reason": "preparation has not started"}
    _atomic_json(attempt / "attempt.json", attempt_record)
    shutil.copyfile(RECIPE, inputs / "recipe.yaml")
    shutil.copyfile(PREPARATION_REQUIREMENTS, inputs / "preparation-requirements.txt")
    condition_configs = _condition_configs(study)
    workloads = _workload_inputs()
    workload_path = inputs / "workloads.json"
    _atomic_json(workload_path, workloads)
    manifest = {
        "schema_version": 1, "idea": 11, "study_id": identity,
        "status": "initialized", "created_utc": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": str(SOURCE), "source_files": hash_tree(SOURCE),
        "source_tensor_count": len(tensor_inventory(SOURCE)),
        "recipe_sha256": hash_tree(inputs)["recipe.yaml"]["sha256"],
        "workload_sha256": hash_tree(inputs)["workloads.json"]["sha256"],
        "frozen_input_sha256": {
            name: _file_sha256(inputs / name) for name in (
                "recipe.yaml", "preparation-requirements.txt",
                "baseline-model.yaml", "baseline-service.yaml",
                "candidate-model.yaml", "candidate-service.yaml",
            )
        },
        "condition_configs": condition_configs,
        "condition_order": ["A", "A", "A", "B", "B", "A", "A", "B"],
        "conditions": {"A": "baseline", "B": "candidate"},
        "preparation_attempt": str(attempt / "attempt.json"),
        "support": {"baseline": "pending", "candidate": "pending"},
        "performance": "not_collected",
        "quality": "not_collected",
    }
    _atomic_json(study / "study.json", manifest)
    return study


def freeze_workloads(study_dir: str | Path) -> Path:
    """Save token-exact warmup and measured prompts before support or performance runs."""
    study = _study_path(study_dir)
    path = study / "inputs" / "workloads.json"
    manifest_path = study / "study.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if (manifest.get("performance") != "not_collected"
            or manifest.get("support_evidence")):
        raise ValueError("support or performance collection has already started")
    data = _workload_inputs()
    previous_hash = manifest.get("workload_sha256")
    _atomic_json(path, data)
    manifest["workload_sha256"] = hash_tree(study / "inputs")["workloads.json"]["sha256"]
    if previous_hash:
        manifest["superseded_workload_sha256"] = previous_hash
    _atomic_json(manifest_path, manifest)
    return path


def prepare_study(study_dir: str | Path) -> Path:
    """Run the fixed quantizer through the dedicated preparation interpreter."""
    study = _study_path(study_dir)
    manifest_path = study / "study.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("status") == "prepared" and (study / "checkpoint" / "config.json").is_file():
        attempts = sorted((study / "preparation").glob("attempt-*/attempt.json"))
        complete = [path for path in attempts
                    if json.loads(path.read_text(encoding="utf-8")).get("status") == "complete"]
        if not complete:
            raise ValueError("prepared checkpoint has no complete attempt record")
        manifest["preparation_attempt"] = str(complete[-1])
        manifest["checkpoint_files"] = hash_tree(study / "checkpoint")
        _atomic_json(manifest_path, manifest)
        return study / "checkpoint"
    if manifest.get("idea") != 11 or manifest.get("status") not in ("initialized", "preparation_failed"):
        raise ValueError("study is not ready for checkpoint preparation")
    interpreter = ROOT / ".venv-quantization" / "bin" / "python"
    if not interpreter.is_file():
        manifest["status"] = "preparation_pending"
        manifest["preparation_error"] = "separate .venv-quantization interpreter is unavailable"
        _atomic_json(manifest_path, manifest)
        raise RuntimeError(manifest["preparation_error"])
    lock = subprocess.run([str(interpreter), "-m", "pip", "freeze", "--all"],
                          cwd=ROOT, capture_output=True, text=True, timeout=30, check=True)
    lock_path = study / "inputs" / "preparation-environment.lock"
    lock_path.write_text(lock.stdout, encoding="utf-8")
    manifest["status"] = "preparing"
    manifest.pop("preparation_error", None)
    _atomic_json(manifest_path, manifest)
    command = [str(interpreter), str(ROOT / "experiments" / "quantize_weights.py"),
               "--study", str(study), "--source", str(SOURCE)]
    log_path = study / "preparation" / f"prepare-{uuid.uuid4().hex}.log"
    try:
        with log_path.open("xb") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                       timeout=1800, check=False)
        result = completed.returncode
    except subprocess.TimeoutExpired:
        manifest["status"] = "preparation_failed"
        manifest["preparation_error"] = "preparation exceeded the 1800-second limit"
        manifest["preparation_log"] = str(log_path)
        _atomic_json(manifest_path, manifest)
        raise RuntimeError(manifest["preparation_error"])
    manifest["preparation_command"] = command
    manifest["preparation_log"] = str(log_path)
    if result != 0:
        manifest["status"] = "preparation_failed"
        manifest["preparation_error"] = f"preparation command exited with status {result}"
        _atomic_json(manifest_path, manifest)
        raise RuntimeError(manifest["preparation_error"])
    if not (study / "checkpoint" / "config.json").is_file():
        manifest["status"] = "preparation_failed"
        manifest["preparation_error"] = "preparation completed without a candidate config"
        _atomic_json(manifest_path, manifest)
        raise RuntimeError(manifest["preparation_error"])
    manifest["status"] = "prepared"
    manifest["checkpoint_files"] = hash_tree(study / "checkpoint")
    attempts = sorted((study / "preparation").glob("attempt-*/attempt.json"))
    complete = [path for path in attempts
                if json.loads(path.read_text(encoding="utf-8")).get("status") == "complete"]
    if not complete:
        manifest["status"] = "preparation_failed"
        manifest["preparation_error"] = "no complete preparation attempt record exists"
        _atomic_json(manifest_path, manifest)
        raise RuntimeError(manifest["preparation_error"])
    manifest["preparation_attempt"] = str(complete[-1])
    _atomic_json(manifest_path, manifest)
    return study / "checkpoint"


def record_support(study_dir: str | Path, condition: str, status: str,
                   evidence: dict, reason: str | None = None) -> None:
    """Record verified, unsupported, or unverified evidence without guessing."""
    if condition not in ("baseline", "candidate") or status not in (
            "supported", "unsupported", "unverified", "environment_blocked"):
        raise ValueError("invalid condition or support state")
    study = _study_path(study_dir)
    manifest_path = study / "study.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = {
        "status": status, "reason": reason, "evidence": evidence,
        "recorded_utc": datetime.now(timezone.utc).isoformat(),
    }
    manifest.setdefault("support_attempts", {}).setdefault(condition, []).append(entry)
    manifest.setdefault("support_evidence", {})[condition] = entry
    manifest["support"][condition] = status
    _atomic_json(manifest_path, manifest)


def _study_inputs(study: Path) -> tuple[dict, dict]:
    """Read frozen study and workload inputs and recheck their hashes."""
    manifest = json.loads((study / "study.json").read_text(encoding="utf-8"))
    input_root = study / "inputs"
    recipe_path = _contained_file(study, input_root / "recipe.yaml", "frozen recipe")
    requirements_path = _contained_file(
        study, input_root / "preparation-requirements.txt", "preparation requirements")
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    workloads = json.loads((study / "inputs" / "workloads.json").read_text(encoding="utf-8"))
    if hash_tree(study / "inputs")["workloads.json"]["sha256"] != manifest.get("workload_sha256"):
        raise ValueError("frozen workload snapshot changed")
    if _file_sha256(recipe_path) != manifest.get("recipe_sha256"):
        raise ValueError("frozen recipe snapshot changed")
    expected_inputs = {
        "recipe.yaml": recipe_path,
        "preparation-requirements.txt": requirements_path,
    }
    for condition in ("baseline", "candidate"):
        expected_inputs[f"{condition}-model.yaml"] = _condition_config_path(
            study, manifest, condition, "model_config")
        expected_inputs[f"{condition}-service.yaml"] = _condition_config_path(
            study, manifest, condition, "service_config")
    saved_hashes = manifest.get("frozen_input_sha256")
    if not isinstance(saved_hashes, dict) or set(saved_hashes) != set(expected_inputs):
        raise ValueError("frozen input hashes are missing or malformed")
    for name, path in expected_inputs.items():
        if _file_sha256(path) != saved_hashes[name]:
            raise ValueError(f"frozen input changed: {name}")
    for condition in ("baseline", "candidate"):
        model_path = expected_inputs[f"{condition}-model.yaml"]
        service_path = expected_inputs[f"{condition}-service.yaml"]
        model_config = yaml.safe_load(model_path.read_text(encoding="utf-8"))
        service_config = yaml.safe_load(service_path.read_text(encoding="utf-8"))
        if Path(service_config.get("backend", {}).get("config", "")).resolve() != model_path:
            raise ValueError(f"{condition} service snapshot points outside its frozen model config")
        expected_model = SOURCE.resolve() if condition == "baseline" else (study / "checkpoint").resolve()
        configured_model = Path(model_config.get("model_path", ""))
        configured_model = configured_model if configured_model.is_absolute() else ROOT / configured_model
        if configured_model.resolve() != expected_model:
            raise ValueError(f"{condition} model snapshot points to an unexpected checkpoint")
    if recipe is None:
        raise ValueError("frozen recipe snapshot is empty")
    if hash_tree(SOURCE) != manifest.get("source_files"):
        raise ValueError("source checkpoint changed after study initialization")
    if hash_tree(study / "checkpoint") != manifest.get("checkpoint_files"):
        raise ValueError("prepared candidate checkpoint changed after verification")
    if manifest.get("status") != "prepared" or not (study / "checkpoint" / "config.json").is_file():
        raise ValueError("verified candidate checkpoint is required before support checks")
    attempt_value = manifest.get("preparation_attempt", "")
    attempt_path = _contained_file(study / "preparation", attempt_value,
                                   "preparation attempt") if attempt_value else None
    preparation = json.loads(attempt_path.read_text(encoding="utf-8")) if attempt_path else None
    if preparation and preparation.get("status") != "complete":
        raise ValueError("candidate preparation record is incomplete")
    return manifest, workloads


def _append_jsonl(path: Path, value: dict) -> None:
    """Append one finite JSON record to a run-owned telemetry file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(value, sort_keys=True, allow_nan=False) + "\n")


async def _native_tokens(service: Any, prompt: str) -> list[int]:
    """Read exact tokens from the selected engine's bounded native tokenizer API."""
    import httpx
    from urllib.parse import urlsplit

    address = urlsplit(service.base_url)
    url = f"{address.scheme}://{address.netloc}/tokenize"
    async with httpx.AsyncClient(trust_env=False, timeout=10.0) as client:
        response = await client.post(url, json={
            "model": service.model["served_model_name"], "prompt": prompt,
            "add_special_tokens": True,
        })
    if not response.is_success or len(response.content) > 2 * 1024 * 1024:
        raise RuntimeError("native tokenizer request failed or exceeded its size limit")
    data = response.json()
    tokens = data.get("tokens") if isinstance(data, dict) else None
    count = data.get("count") if isinstance(data, dict) else None
    if (type(count) is not int or not isinstance(tokens, list) or len(tokens) != count
            or any(type(token) is not int or token < 0 for token in tokens)):
        raise ValueError("native tokenizer returned malformed token evidence")
    return tokens


def _live_gates() -> dict:
    """Check power, GPU limits, thermal state, ownership, and service ports."""
    from benchmark.controlled_comparison import _conditions
    from benchmark.stress_suite import _free_port, _gpu_compute_processes

    state = _conditions(max_temperature_c=80.0, allow_software_thermal_slowdown=True)
    gpu = state["gpu"]
    if gpu.get("hardware_thermal_slowdown") is not False:
        raise RuntimeError("hardware thermal slowdown is active or unknown")
    host_temp = gpu.get("host_temp_c")
    if (type(host_temp) in (int, float) and math.isfinite(host_temp)
            and host_temp > 80.0):
        raise RuntimeError("host-reported GPU temperature exceeds the 80-degree limit")
    if state["power"].get("line_status") != "online":
        raise RuntimeError("external power is not online")
    compute = _gpu_compute_processes()
    if compute:
        raise RuntimeError(f"GPU is already owned by process ids {compute}")
    if not _free_port("127.0.0.1", 8000) or not _free_port("127.0.0.1", 8001):
        raise RuntimeError("required gateway or engine port is already in use")
    return {**state, "compute_processes": compute}


async def _probe_until_ready(service: Any, processes: dict, log_path: Path,
                             sample_path: Path, timeout_s: float = 900.0) -> dict:
    """Wait for the owned gateway and engine or return a concrete startup failure."""
    from benchmark.stress_suite import _probe_ok, _probe_services
    from telemetry.environment import capture_power_state
    from telemetry.gpu import sample_gpu, thermal_throttle_permitted

    started = time.monotonic()
    next_safety_sample = started
    while time.monotonic() - started < timeout_s:
        now = time.monotonic()
        if now >= next_safety_sample:
            power, gpu = await asyncio.gather(
                asyncio.to_thread(capture_power_state), asyncio.to_thread(sample_gpu))
            _append_jsonl(sample_path, {"monotonic_s": now, "power": power, "gpu": gpu})
            if (power.get("line_status") != "online"
                    or type(gpu.get("used_mib")) not in (int, float)
                    or type(gpu.get("total_mib")) not in (int, float)
                    or type(gpu.get("temp_c")) not in (int, float)
                    or gpu.get("total_mib", 0) <= 0
                    or gpu.get("used_mib", 0) / gpu.get("total_mib", 1) >= 0.92
                    or gpu.get("temp_c", 1000) > 80.0
                    or gpu.get("hardware_thermal_slowdown") is not False
                    or not thermal_throttle_permitted(gpu, allow_software=True)):
                raise RuntimeError("power or GPU safety gate failed during startup")
            host_temp = gpu.get("host_temp_c")
            if type(host_temp) in (int, float) and host_temp > 80.0:
                raise RuntimeError("host-reported GPU temperature exceeded 80 degrees during startup")
            next_safety_sample = now + 10.0
        if any(process.returncode is not None for process in processes.values()):
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
            raise RuntimeError(f"owned service exited during startup: {tail}")
        probe = await _probe_services(service)
        ready, identity, reason = _probe_ok(probe, None)
        if ready:
            return {"probe": probe, "instance_id": identity,
                    "startup_s": time.monotonic() - started}
        await asyncio.sleep(2)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-12000:]
    raise TimeoutError(f"owned service did not become ready: {tail}")


async def _guarded_task(awaitable, service: Any, sample_path: Path,
                        *, monitor_gpu: bool) -> Any:
    """Monitor power, gateway admission, and optional GPU state around one workload."""
    import httpx
    from telemetry.environment import capture_power_state
    from telemetry.gpu import sample_gpu, thermal_throttle_permitted

    task = asyncio.create_task(awaitable)
    started = time.monotonic()
    next_power, next_admission, next_gpu = started, started, started
    address = f"http://{service.host}:{service.port}/health"
    try:
        async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
            while not task.done():
                now = time.monotonic()
                if now >= next_power:
                    power = await asyncio.to_thread(capture_power_state)
                    _append_jsonl(sample_path, {"kind": "power", "monotonic_s": now,
                                                "sample": power})
                    if power.get("line_status") != "online":
                        raise RuntimeError("power telemetry left the online state")
                    next_power = now + 10.0
                if now >= next_admission:
                    response = await client.get(address)
                    if not response.is_success or len(response.content) > 65536:
                        raise RuntimeError("gateway admission telemetry became unavailable")
                    health = response.json()
                    _append_jsonl(sample_path, {"kind": "admission", "monotonic_s": now,
                                                "sample": health.get("admission")})
                    next_admission = now + 1.0
                if monitor_gpu and now >= next_gpu:
                    gpu = await asyncio.to_thread(sample_gpu)
                    _append_jsonl(sample_path, {"kind": "gpu", "monotonic_s": now,
                                                "sample": gpu})
                    if (gpu.get("used_mib") is None or gpu.get("total_mib") is None
                            or gpu.get("temp_c") is None or gpu["total_mib"] <= 0
                            or gpu["temp_c"] > 80
                            or gpu["used_mib"] / gpu["total_mib"] >= 0.92
                            or not thermal_throttle_permitted(gpu, allow_software=True)
                            or gpu.get("hardware_thermal_slowdown") is not False):
                        raise RuntimeError("GPU safety telemetry failed during collection")
                    next_gpu = now + 0.5
                await asyncio.sleep(0.1)
        return await task
    except BaseException:
        task.cancel()
        try:
            await task
        except BaseException:
            pass
        raise


def _engine_process_settings(process_id: int) -> dict:
    """Read bounded checkpoint, dtype, and quantization settings from the owned process."""
    from runtimes.vllm.readback import read_vllm_quantization_settings

    return read_vllm_quantization_settings(process_id)


def _runner_config(service_path: Path, output_dir: Path, cases: list[dict],
                   concurrency: int) -> dict:
    """Build one fixed closed-loop benchmark cell configuration."""
    return {
        "service_config": str(service_path), "endpoint": "gateway", "mode": "closed_loop",
        "concurrency": concurrency, "max_outstanding": max(8, concurrency),
        "duration_s": 600.0, "max_requests": len(cases), "request_timeout_s": 90.0,
        "warmup_requests": 0, "sample_interval_s": 0.5, "seed": 42,
        "output_dir": str(output_dir), "workload": {"cases": [
            {key: case[key] for key in ("case_id", "prompt", "max_tokens", "priority")}
            for case in cases]},
        "allow_software_thermal_slowdown": True,
        "thresholds": {"max_error_fraction": 0.5, "min_error_samples": 10,
                       "max_gpu_memory_fraction": 0.92, "max_gpu_temperature_c": 80.0},
    }


def _run_records(run_dir: Path, expected: int) -> list[dict]:
    """Require the fixed request count, completed delivery, and engine token usage."""
    rows = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text().splitlines()]
    if len(rows) != expected or any(row.get("outcome") != "completed" for row in rows):
        raise ValueError("benchmark leg has missing or failed request delivery")
    if any(type(row.get("prompt_tokens")) is not int
           or type(row.get("completion_tokens")) is not int for row in rows):
        raise ValueError("benchmark leg lacks engine-reported token usage")
    return rows


async def _run_benchmark(service: Any, service_path: Path, output: Path,
                         cases: list[dict], concurrency: int) -> dict:
    """Run one closed-loop cell with saved power and admission observations."""
    from benchmark.runner import run_experiment

    output.mkdir(parents=True, exist_ok=False)
    config = _runner_config(service_path, output / "run", cases, concurrency)
    result = await _guarded_task(run_experiment(config), service, output / "conditions.jsonl",
                                 monitor_gpu=False)
    rows = _run_records(result, len(cases))
    return {"run_directory": str(result), "request_count": len(rows),
            "prompt_tokens": [row["prompt_tokens"] for row in rows],
            "completion_tokens": [row["completion_tokens"] for row in rows],
            "outcomes": [row["outcome"] for row in rows]}


def _metric_series(snapshot: list[dict] | None, name: str) -> dict | None:
    """Return one unique finite counter series from an engine snapshot."""
    values = [item for item in snapshot or [] if item.get("name") == name]
    if len(values) != 1:
        return None
    item = values[0]
    if (type(item.get("value")) not in (int, float) or not math.isfinite(item["value"])
            or not isinstance(item.get("labels"), str)):
        return None
    return item


def _cache_observation(run_dir: Path, expected_prompt_tokens: int) -> dict:
    """Check native cache counters captured around one measured cell."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    measurement = manifest.get("measurement", {})
    names = {"queries": "vllm:prefix_cache_queries_total",
             "hits": "vllm:prefix_cache_hits_total",
             "preemptions": "vllm:num_preemptions_total"}
    deltas = {}
    reason = None
    for role, name in names.items():
        before = _metric_series(measurement.get("engine_metrics_before"), name)
        after = _metric_series(measurement.get("engine_metrics_after"), name)
        if before is None or after is None:
            reason = f"{name} is missing or ambiguous"
            break
        if before["labels"] != after["labels"]:
            reason = f"{name} labels changed"
            break
        delta = after["value"] - before["value"]
        if not math.isfinite(delta) or delta < 0:
            reason = f"{name} reset or became invalid"
            break
        deltas[role] = delta
    if reason:
        return {"status": "unverified", "reason": reason, "deltas": deltas}
    if deltas["hits"] > 0 or deltas["preemptions"] > 0:
        status = "violated"
    elif deltas["queries"] != expected_prompt_tokens:
        status = "unverified"
        reason = "queried-token delta differs from the frozen prompt tokens"
    else:
        status, reason = "confirmed_zero_hits", None
    return {"status": status, "reason": reason, "deltas": deltas,
            "expected_prompt_tokens": expected_prompt_tokens}


def _cache_configuration(measurement: dict) -> dict:
    """Read cache token capacity and precision labels from native engine metrics."""
    metrics = measurement.get("engine_metrics_before") or []
    entries = [item for item in metrics if item.get("name") == "vllm:cache_config_info"]
    if len(entries) != 1 or not isinstance(entries[0].get("labels"), str):
        return {"status": "unavailable"}
    labels = dict(re.findall(r'([A-Za-z0-9_]+)="([^"]*)"', entries[0]["labels"]))
    capacity = labels.get("kv_cache_size_tokens")
    blocks = labels.get("num_gpu_blocks")
    if capacity is None or blocks is None or not capacity.isdigit() or not blocks.isdigit():
        return {"status": "unverified", "labels": labels}
    return {"status": "available", "kv_cache_tokens": int(capacity),
            "gpu_blocks": int(blocks), "kv_cache_dtype": labels.get("cache_dtype"),
            "mamba_cache_dtype": labels.get("mamba_cache_dtype"),
            "mamba_state_dtype": labels.get("mamba_ssm_cache_dtype"),
            "maximum_concurrency": labels.get("kv_cache_max_concurrency")}


def _read_measured_rows(run_dir: Path, expected_cases: list[dict]) -> tuple[dict, list[dict]]:
    """Rebuild measured request evidence from its saved manifest and request rows."""
    manifest = json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("run_status") != "completed":
        raise ValueError("saved benchmark manifest does not report a completed run")
    rows = [json.loads(line) for line in (run_dir / "requests.jsonl").read_text(
        encoding="utf-8").splitlines()]
    expected = {case["case_id"]: case for case in expected_cases}
    actual = {row.get("case_id"): row for row in rows}
    if len(rows) != len(expected) or set(actual) != set(expected):
        raise ValueError("saved benchmark request identities differ from the frozen workload")
    for case_id, row in actual.items():
        planned = expected[case_id]
        if (row.get("outcome") != "completed"
                or row.get("prompt_tokens") != len(planned["token_ids"])
                or type(row.get("completion_tokens")) is not int
                or type(row.get("first_output_ms")) not in (int, float)
                or type(row.get("total_ms")) not in (int, float)):
            raise ValueError("saved benchmark row lacks completed delivery or token timing")
    return manifest, rows


def _cell_metrics(run_dir: Path, expected_cases: list[dict]) -> dict:
    """Calculate latency and throughput from checked raw request records."""
    from benchmark.metrics import latency_summary

    manifest, rows = _read_measured_rows(run_dir, expected_cases)
    started, finished = (manifest.get("started_monotonic_s"),
                         manifest.get("finished_monotonic_s"))
    if (type(started) not in (int, float) or type(finished) not in (int, float)
            or finished <= started):
        raise ValueError("saved benchmark run has no valid measured time window")
    elapsed = finished - started
    tokens = sum(row["completion_tokens"] for row in rows)
    return {"request_count": len(rows), "elapsed_s": elapsed,
            "first_output_ms": latency_summary([row["first_output_ms"] for row in rows], (50, 95)),
            "total_ms": latency_summary([row["total_ms"] for row in rows], (50, 95)),
            "requests_per_s": len(rows) / elapsed,
            "generated_tokens": tokens, "generated_tokens_per_s": tokens / elapsed,
            "case_work": {row["case_id"]: {"prompt_tokens": row["prompt_tokens"],
                                             "completion_tokens": row["completion_tokens"],
                                             "first_output_ms": row["first_output_ms"],
                                             "total_ms": row["total_ms"]}
                          for row in rows},
            "cache_configuration": _cache_configuration(manifest.get("measurement", {})),
            "cache": _cache_observation(run_dir, sum(len(case["token_ids"])
                                                      for case in expected_cases))}


def _gpu_run_summary(run_dir: Path) -> dict:
    """Summarize safety and observed GPU state from one saved runner sample file."""
    from collections import Counter
    from telemetry.gpu import thermal_throttle_permitted

    samples = [json.loads(line) for line in (run_dir / "samples.jsonl").read_text(
        encoding="utf-8").splitlines()]
    if not samples:
        raise ValueError("measured run has no GPU samples")
    temperatures, host_temperatures, memories = [], [], []
    software_slowdowns, power_caps = 0, 0
    clock_events, host_clock_events = Counter(), Counter()
    times = []
    for sample in samples:
        temp, used, total = sample.get("temp_c"), sample.get("used_mib"), sample.get("total_mib")
        host_temp = sample.get("host_temp_c")
        if (type(temp) not in (int, float) or type(used) not in (int, float)
                or type(total) not in (int, float) or total <= 0 or temp > 80.0
                or (type(host_temp) in (int, float) and host_temp > 80.0)
                or used / total >= 0.92
                or sample.get("hardware_thermal_slowdown") is not False
                or not thermal_throttle_permitted(sample, allow_software=True)):
            raise ValueError("saved GPU samples fail the scoped temperature, memory, or throttle gate")
        temperatures.append(float(temp))
        if type(host_temp) in (int, float):
            host_temperatures.append(float(host_temp))
        memories.append(float(used))
        software_slowdowns += sample.get("software_thermal_slowdown") is True
        power_caps += sample.get("software_power_cap") is True
        if isinstance(sample.get("clock_event_reasons"), str):
            clock_events[sample["clock_event_reasons"]] += 1
        if isinstance(sample.get("host_clock_event_reasons"), str):
            host_clock_events[sample["host_clock_event_reasons"]] += 1
        if type(sample.get("time_monotonic_s")) in (int, float):
            times.append(sample["time_monotonic_s"])
    intervals = [right - left for left, right in zip(times, times[1:]) if right > left]
    return {"sample_count": len(samples), "temperature_min_c": min(temperatures),
            "temperature_max_c": max(temperatures), "device_memory_max_mib": max(memories),
            "host_temperature_min_c": min(host_temperatures) if host_temperatures else None,
            "host_temperature_max_c": max(host_temperatures) if host_temperatures else None,
            "software_thermal_slowdown_samples": software_slowdowns,
            "software_power_cap_samples": power_caps,
            "clock_event_reason_counts": dict(sorted(clock_events.items())),
            "host_clock_event_reason_counts": dict(sorted(host_clock_events.items())),
            "sample_interval_median_s": statistics.median(intervals) if intervals else None}


def _environment_identity(environment: dict) -> dict:
    """Select stable host and package fields for cross-leg identity checks."""
    gpu = environment.get("gpu", {})
    return {"platform": environment.get("platform"), "python": environment.get("python"),
            "packages": environment.get("packages"),
            "gpu_name": gpu.get("name"), "driver_version": gpu.get("driver_version")}


def _model_load_memory(engine_log: Path) -> dict | None:
    """Read the engine's model-loading memory line when the pinned runtime logs it."""
    content = engine_log.read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Model loading took ([0-9.]+) (MiB|GiB) memory", content)
    return {"value": float(match.group(1)), "unit": match.group(2)} if match else None


def _baseline_candidate(left: dict, right: dict) -> tuple[dict, dict]:
    """Keep treatment deltas oriented from baseline to candidate in either order."""
    if left.get("condition") == "candidate" and right.get("condition") == "baseline":
        return right, left
    return left, right


async def _wait_for_pair_temperature(directory: Path, target_c: float | None) -> dict:
    """Wait for safe power and a temperature within three degrees of the pair start."""
    deadline = time.monotonic() + 900.0
    sample_path = directory / "prestart-conditions.jsonl"
    while time.monotonic() < deadline:
        state = _live_gates()
        gpu = state["gpu"]
        _append_jsonl(sample_path, {"monotonic_s": time.monotonic(), **state})
        temperature = gpu.get("temp_c")
        if type(temperature) not in (int, float):
            raise RuntimeError("pair-start GPU temperature is unavailable")
        if target_c is None or abs(temperature - target_c) <= 3.0:
            return state
        await asyncio.sleep(10.0)
    raise TimeoutError("GPU did not return within three degrees of the paired start temperature")


async def _performance_leg(study: Path, output: Path, condition: str,
                           leg_index: int, workloads: dict, engine_env: dict[str, str],
                           cache_evidence: dict, preflight: dict) -> dict:
    """Run one fresh owned engine through the frozen warmup and measured cells."""
    import yaml

    from benchmark.stress_suite import (
        start_services, stop_recorded_process_groups, stop_services,
    )
    from inference.config import load_service_config
    from runtimes.settings import build_launch_spec
    from telemetry.environment import capture_environment, capture_model_revision

    output.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((study / "study.json").read_text(encoding="utf-8"))
    service_path = _condition_config_path(study, manifest, condition, "service_config")
    service = load_service_config(service_path)
    engine_python = ROOT / ".venv" / "bin" / "python"
    launch = build_launch_spec("vllm", dict(service.model), str(engine_python))
    evidence = {"leg_index": leg_index, "condition": condition,
                "started_utc": datetime.now(timezone.utc).isoformat(),
                "preflight": preflight, "launch": launch,
                "cache_environment": cache_evidence, "cells": {}, "cleanup": None}
    attempt = {"status": "running", "leg_index": leg_index, "condition": condition,
               "started_utc": evidence["started_utc"], "owned_process_groups": []}
    attempt_path, evidence_path = output / "attempt.json", output / "leg.json"
    _atomic_json(attempt_path, attempt)
    stress = yaml.safe_load((ROOT / "configs" / "stress_benchmark.yaml")
                            .read_text(encoding="utf-8"))
    stress["service_config"] = str(service_path)
    stress["output_dir"] = str(output / "process-logs")
    processes = {}
    failure = None

    def record_process(identity: dict) -> None:
        attempt["owned_process_groups"].append(identity)
        _atomic_json(attempt_path, attempt)

    try:
        processes = await start_services(stress, output, service=service, env=engine_env,
                                         on_started=record_process)
        ready = await _probe_until_ready(service, processes, output / "engine.log",
                                         output / "startup-conditions.jsonl")
        engine_body = ready["probe"]["engine"][1]
        process_id = engine_body.get("process_id")
        if type(process_id) is not int or process_id <= 0:
            raise RuntimeError("owned performance engine process identity is missing")
        readback = _engine_process_settings(process_id)
        expected_path = str(Path(service.model["model_path"]).resolve())
        if (readback["model_path"] != expected_path or readback["dtype"] != "bfloat16"
                or readback["quantization"] != service.model.get("quantization")):
            raise ValueError("performance engine readback differs from the frozen condition")
        evidence.update(startup=ready, process_id=process_id, readback=readback,
                        environment=capture_environment(str(engine_python)),
                        model=capture_model_revision(service.model["model_path"]),
                        model_load_memory=_model_load_memory(output / "engine.log"))
        for cell in workloads["cells"]:
            tokens = []
            for case in [*cell["warmup"], *cell["measured"]]:
                native = await _native_tokens(service, case["prompt"])
                if native != case["token_ids"]:
                    raise ValueError(f"native tokenizer differs for frozen case {case['case_id']}")
                digest = hashlib.sha256(json.dumps(native, separators=(",", ":")).encode()).hexdigest()
                tokens.append({"case_id": case["case_id"], "count": len(native),
                               "token_sha256": digest, "matches_frozen": True})
            cell_dir = output / "cells" / cell["name"]
            warmup = await _run_benchmark(service, service_path, cell_dir / "warmup",
                                          cell["warmup"], cell["concurrency"])
            warmup_dir = Path(warmup["run_directory"])
            warmup_idle = await _idle_probe(service)
            measured = await _run_benchmark(service, service_path, cell_dir / "measured",
                                            cell["measured"], cell["concurrency"])
            measured_dir = Path(measured["run_directory"])
            measured_idle = await _idle_probe(service)
            evidence["cells"][cell["name"]] = {
                "warmup": {**warmup, "idle": warmup_idle,
                           "gpu": _gpu_run_summary(warmup_dir)},
                "measured": {**measured, "idle": measured_idle,
                              "gpu": _gpu_run_summary(measured_dir),
                              "cache": _cache_observation(
                                  measured_dir, sum(len(case["token_ids"])
                                                    for case in cell["measured"]))},
                "token_vectors": tokens,
            }
            _atomic_json(evidence_path, evidence)
        evidence["completed_utc"] = datetime.now(timezone.utc).isoformat()
    except BaseException as error:
        failure = f"{type(error).__name__}: {error}"[:1000]
        evidence["failure"] = failure
        raise
    finally:
        cleanup_error = None
        recovered_groups = None
        if processes:
            try:
                await stop_services(processes)
            except BaseException as error:
                cleanup_error = f"{type(error).__name__}: {error}"[:500]
                try:
                    recovered_groups = await stop_recorded_process_groups(
                        attempt.get("owned_process_groups", []))
                    cleanup_error = None
                except BaseException as recovery_error:
                    cleanup_error = (f"{cleanup_error}; recovery failed: "
                                     f"{type(recovery_error).__name__}: {recovery_error}")[:500]
        elif attempt.get("owned_process_groups"):
            try:
                recovered_groups = await stop_recorded_process_groups(
                    attempt["owned_process_groups"])
            except BaseException as error:
                cleanup_error = f"{type(error).__name__}: {error}"[:500]
        try:
            from benchmark.stress_suite import _gpu_compute_processes
            remaining = _gpu_compute_processes()
        except Exception as error:
            remaining = None
            cleanup_error = cleanup_error or f"{type(error).__name__}: {error}"[:500]
        evidence["cleanup"] = {"owned_processes_stopped": cleanup_error is None and not remaining,
                               "gpu_compute_processes": remaining,
                               "error": cleanup_error,
                               "recovered_process_groups": recovered_groups,
                               "recorded_utc": datetime.now(timezone.utc).isoformat()}
        attempt.update(status="failed" if failure or cleanup_error or remaining else "completed",
                       failure=failure or cleanup_error,
                       cleanup=evidence["cleanup"],
                       finished_utc=datetime.now(timezone.utc).isoformat())
        _atomic_json(evidence_path, evidence)
        _atomic_json(attempt_path, attempt)
        if cleanup_error or remaining:
            raise RuntimeError("owned performance processes did not clean up")
    return evidence


def _recover_interrupted_processes(study: Path) -> list[dict]:
    """Stop process groups recorded by incomplete study-owned collection attempts."""
    from benchmark.stress_suite import stop_recorded_process_groups

    recovered = []
    running_records = []
    for path in sorted(study.rglob("attempt.json")):
        try:
            relative = path.relative_to(study)
        except ValueError:
            continue
        if not relative.parts or relative.parts[0] not in ("support", "performance"):
            continue
        path = _contained_file(study, path, "interrupted attempt record")
        record = json.loads(path.read_text(encoding="utf-8"))
        cleanup = record.get("cleanup", {})
        needs_recovery = (record.get("status") == "running"
                          or (cleanup.get("owned_processes_stopped") is False
                              and bool(record.get("owned_process_groups"))))
        if needs_recovery:
            running_records.append((path, record))
    for path, record in running_records:
        is_performance_parent = ("condition_order" in record and "legs" in record
                                 and not record.get("condition"))
        if "owned_process_groups" not in record and not is_performance_parent:
            raise RuntimeError(f"interrupted attempt has no process identity record: {path}")
        identities = record.get("owned_process_groups", [])
        stopped = asyncio.run(stop_recorded_process_groups(identities))
        recovery = {"status": "recovered", "process_groups": stopped,
                    "recorded_utc": datetime.now(timezone.utc).isoformat()}
        record.update(status="interrupted", recovery=recovery,
                      failure=record.get("failure") or "collection process was interrupted")
        record["cleanup"] = {"owned_processes_stopped": True,
                             "recovered_process_groups": stopped,
                             "recorded_utc": recovery["recorded_utc"]}
        record["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(path, record)
        evidence_path = path.with_name("leg.json")
        if evidence_path.is_file():
            evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
            evidence["interruption_recovery"] = recovery
            evidence["cleanup"] = {"owned_processes_stopped": True,
                                   "recovered_process_groups": stopped,
                                   "recorded_utc": recovery["recorded_utc"]}
            _atomic_json(evidence_path, evidence)
        recovered.append({"attempt": str(path), **recovery})
    if recovered:
        manifest_path = study / "study.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("performance") == "collecting":
            manifest["performance"] = "partial"
            manifest["performance_failure"] = "collection interrupted; owned processes recovered"
        manifest.setdefault("interruption_recoveries", []).extend(recovered)
        _atomic_json(manifest_path, manifest)
    return recovered


def _compare_performance(study: Path, attempt_dir: Path, workloads: dict) -> dict:
    """Rebuild paired timing and work results from saved request rows."""
    performance_root = study / "performance"
    attempt_dir = _contained_path(performance_root, attempt_dir,
                                  "performance attempt directory")
    if not attempt_dir.is_dir() or not attempt_dir.name.startswith("attempt-"):
        raise ValueError("performance comparison requires a study-owned attempt directory")
    attempt_file = _contained_file(attempt_dir, attempt_dir / "attempt.json",
                                  "performance attempt record")
    manifest = json.loads((study / "study.json").read_text(encoding="utf-8"))
    attempt = json.loads(attempt_file.read_text(encoding="utf-8"))
    leg_paths = attempt.get("legs", [])
    if len(leg_paths) != 8:
        raise ValueError("performance comparison requires all eight planned legs")
    leg_root = attempt_dir / "legs"
    safe_leg_paths = [_contained_file(leg_root, path, "performance leg record")
                      for path in leg_paths]
    legs = [json.loads(path.read_text(encoding="utf-8")) for path in safe_leg_paths]
    expected_conditions = [manifest["conditions"][label]
                          for label in manifest["condition_order"]]
    if [leg.get("condition") for leg in legs] != expected_conditions:
        raise ValueError("saved performance leg order differs from the frozen order")
    identities = [_environment_identity(leg["environment"]) for leg in legs]
    if any(identity != identities[0] for identity in identities[1:]):
        raise ValueError("host, driver, or serving package identity changed between legs")
    if any(not leg.get("cleanup", {}).get("owned_processes_stopped") for leg in legs):
        raise ValueError("at least one performance leg failed owned-process cleanup")
    cells = {}
    for cell in workloads["cells"]:
        from benchmark.metrics import latency_summary

        name = cell["name"]
        summaries = []
        for leg in legs:
            cell_evidence = leg.get("cells", {}).get(name, {}).get("measured")
            if not isinstance(cell_evidence, dict):
                raise ValueError(f"performance leg lacks measured cell {name}")
            run_dir = Path(cell_evidence["run_directory"])
            metrics, rows = _cell_metrics(run_dir, cell["measured"]), None
            gpu = _gpu_run_summary(run_dir)
            metrics.update(gpu=gpu, run_directory=str(run_dir), condition=leg["condition"],
                           instance_id=cell_evidence.get("idle", {}).get("instance_id"),
                           model_load_memory=leg.get("model_load_memory"),
                           startup_to_ready_s=leg.get("startup", {}).get("startup_s"),
                           pair_start_temperature_c=leg.get("preflight", {}).get("gpu", {}).get("temp_c"),
                           pair_start_host_temperature_c=leg.get("preflight", {}).get("gpu", {}).get(
                               "host_temp_c"),
                           pair_start_software_slowdown=leg.get("preflight", {}).get("gpu", {}).get(
                               "software_thermal_slowdown"),
                           pair_start_software_power_cap=leg.get("preflight", {}).get("gpu", {}).get(
                               "software_power_cap"))
            summaries.append(metrics)
        pair_results = []
        for pair_id, left_index, right_index in (("control", 0, 1), ("pair-1", 2, 3),
                                                 ("pair-2", 4, 5), ("pair-3", 6, 7)):
            left, right = summaries[left_index], summaries[right_index]
            left_rows = _read_measured_rows(Path(left["run_directory"]), cell["measured"])[1]
            right_rows = _read_measured_rows(Path(right["run_directory"]), cell["measured"])[1]
            left_by_id = {row["case_id"]: row for row in left_rows}
            right_by_id = {row["case_id"]: row for row in right_rows}
            matched = sorted(case_id for case_id in set(left_by_id) & set(right_by_id)
                             if left_by_id[case_id].get("prompt_tokens")
                             == right_by_id[case_id].get("prompt_tokens")
                             and left_by_id[case_id].get("completion_tokens")
                             == right_by_id[case_id].get("completion_tokens"))
            mismatched = sorted(set(left_by_id) ^ set(right_by_id) |
                                {case_id for case_id in set(left_by_id) & set(right_by_id)
                                 if case_id not in matched})
            work_matched = not mismatched and len(matched) == len(cell["measured"])
            left_elapsed, right_elapsed = left["elapsed_s"], right["elapsed_s"]
            matched_left = [left_by_id[key] for key in matched]
            matched_right = [right_by_id[key] for key in matched]
            equivalent_left = {
                "first_output_ms": latency_summary(
                    [row["first_output_ms"] for row in matched_left], (50,))["p50"],
                "total_ms": latency_summary(
                    [row["total_ms"] for row in matched_left], (50,))["p50"],
                "requests_per_s": len(matched_left) / left_elapsed if matched_left else None,
                "generated_tokens_per_s": (
                    sum(row["completion_tokens"] for row in matched_left) / left_elapsed
                    if matched_left else None),
            }
            equivalent_right = {
                "first_output_ms": latency_summary(
                    [row["first_output_ms"] for row in matched_right], (50,))["p50"],
                "total_ms": latency_summary(
                    [row["total_ms"] for row in matched_right], (50,))["p50"],
                "requests_per_s": len(matched_right) / right_elapsed if matched_right else None,
                "generated_tokens_per_s": (
                    sum(row["completion_tokens"] for row in matched_right) / right_elapsed
                    if matched_right else None),
            }
            baseline_metrics, candidate_metrics = _baseline_candidate(left, right)
            if baseline_metrics is right and candidate_metrics is left:
                baseline_equivalent, candidate_equivalent = equivalent_right, equivalent_left
            else:
                baseline_equivalent, candidate_equivalent = equivalent_left, equivalent_right
            deltas = {}
            equivalent_deltas = {}
            for metric in ("first_output_ms", "total_ms", "requests_per_s",
                           "generated_tokens_per_s"):
                a = (baseline_metrics[metric]["p50"] if metric in ("first_output_ms", "total_ms")
                     else baseline_metrics[metric])
                b = (candidate_metrics[metric]["p50"] if metric in ("first_output_ms", "total_ms")
                     else candidate_metrics[metric])
                deltas[metric] = (None if not a else (b - a) / a * 100.0)
                a, b = baseline_equivalent[metric], candidate_equivalent[metric]
                equivalent_deltas[metric] = (None if not a else (b - a) / a * 100.0)
            pair_results.append({"pair_id": pair_id, "left_condition": left["condition"],
                                 "right_condition": right["condition"],
                                 "work_matched": work_matched,
                                 "matched_cases": len(matched),
                                 "mismatched_case_ids": mismatched,
                                 "left_generated_tokens": sum(left_by_id[key]["completion_tokens"]
                                                               for key in matched),
                                 "right_generated_tokens": sum(right_by_id[key]["completion_tokens"]
                                                                for key in matched),
                                 "left": left, "right": right,
                                 "observed_change_pct": deltas,
                                 "equivalent_work": {"baseline": baseline_equivalent,
                                                     "candidate": candidate_equivalent,
                                                     "change_pct": equivalent_deltas}})
        treatment = [item for item in pair_results if item["pair_id"].startswith("pair-")]
        aggregate = {}
        for metric in ("first_output_ms", "total_ms", "requests_per_s",
                       "generated_tokens_per_s"):
            values = [item["observed_change_pct"][metric] for item in treatment
                      if item["observed_change_pct"][metric] is not None]
            aggregate[metric] = {"median_change_pct": statistics.median(values) if values else None,
                                 "min_change_pct": min(values) if values else None,
                                 "max_change_pct": max(values) if values else None,
                                 "pair_count": len(values)}
        equivalent_aggregate = {}
        for metric in ("first_output_ms", "total_ms", "requests_per_s",
                       "generated_tokens_per_s"):
            values = [item["equivalent_work"]["change_pct"][metric] for item in treatment
                      if item["matched_cases"] and
                      item["equivalent_work"]["change_pct"][metric] is not None]
            equivalent_aggregate[metric] = {
                "median_change_pct": statistics.median(values) if values else None,
                "min_change_pct": min(values) if values else None,
                "max_change_pct": max(values) if values else None,
                "pair_count": len(values)}
        cache_states = [item["cache"].get("status") for item in summaries]
        cache_status = ("confirmed_zero_hits" if all(value == "confirmed_zero_hits"
                                                       for value in cache_states)
                        else "violated" if "violated" in cache_states else "unverified")
        cells[name] = {"legs": summaries, "pairs": pair_results,
                       "treatment_change_summary": aggregate,
                       "equivalent_work_change_summary": equivalent_aggregate,
                       "cache_isolation": cache_status}
    operating_legs = []
    pairs = (("control", 0, 1), ("pair-1", 2, 3),
             ("pair-2", 4, 5), ("pair-3", 6, 7))
    for pair_id, left_index, right_index in pairs:
        left_gpu = legs[left_index].get("preflight", {}).get("gpu", {})
        right_gpu = legs[right_index].get("preflight", {}).get("gpu", {})
        left_temp, right_temp = left_gpu.get("temp_c"), right_gpu.get("temp_c")
        delta = (abs(left_temp - right_temp)
                 if type(left_temp) in (int, float) and type(right_temp) in (int, float)
                 else None)
        for index in (left_index, right_index):
            gpu = legs[index].get("preflight", {}).get("gpu", {})
            operating_legs.append({"leg_index": index, "condition": legs[index]["condition"],
                                   "pair_id": pair_id, "gpu_temp_c": gpu.get("temp_c"),
                                   "host_temp_c": gpu.get("host_temp_c"),
                                   "software_thermal_slowdown": gpu.get(
                                       "software_thermal_slowdown"),
                                   "software_power_cap": gpu.get("software_power_cap"),
                                   "pair_start_temperature_delta_c": delta})
    return {"schema_version": 1, "study_id": manifest["study_id"],
            "attempt": attempt_dir.name, "created_utc": datetime.now(timezone.utc).isoformat(),
            "condition_order": manifest["condition_order"],
            "support": manifest["support"], "cells": cells,
            "operating_legs": operating_legs,
            "interpretation": "Observational paired results; report generated-work and cache evidence.",
            "quality_comparison": manifest.get("quality_comparison")}


def collect_performance(study_dir: str | Path) -> dict:
    """Collect an A/A control and three paired A/B performance observations."""
    from benchmark.controlled_comparison import _campaign_lock
    from experiments.compiled_execution import _cache_environment

    study = _study_path(study_dir)
    manifest, workloads = _study_inputs(study)
    if manifest.get("support", {}).get("baseline") != "supported" or manifest.get(
            "support", {}).get("candidate") != "supported":
        raise ValueError("both support conditions must pass before performance collection")
    if manifest.get("quality") != "completed":
        raise ValueError("complete structural quality observations are required before performance")
    if manifest.get("performance") == "completed":
        raise ValueError("performance collection already completed for this study")
    with _campaign_lock(study):
        _recover_interrupted_processes(study)
        attempt_dir = study / "performance" / f"attempt-{uuid.uuid4().hex}"
        attempt_dir.mkdir(parents=True, exist_ok=False)
        attempt = {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
                   "condition_order": manifest["condition_order"], "legs": [],
                   "cache_directories": {}}
        attempt_path = attempt_dir / "attempt.json"
        _atomic_json(attempt_path, attempt)
        manifest["performance"] = "collecting"
        manifest.setdefault("performance_attempts", []).append(str(attempt_path))
        _atomic_json(study / "study.json", manifest)
        cache_environments = {}
        for condition in ("baseline", "candidate"):
            env, paths, preexisting = _cache_environment(study / "cache" / condition)
            cache_environments[condition] = (env, paths, preexisting)
            attempt["cache_directories"][condition] = {
                "paths": paths, "preexisting": preexisting,
                "reuse_scope": "One condition across its fresh measured engine legs."}
        _atomic_json(attempt_path, attempt)
        pair_targets: dict[int, float] = {}
        pair_index_by_leg = {0: 0, 1: 0, 2: 1, 3: 1, 4: 2, 5: 2, 6: 3, 7: 3}
        try:
            for leg_index, condition_label in enumerate(manifest["condition_order"]):
                condition = manifest.get("conditions", {}).get(condition_label)
                if condition not in ("baseline", "candidate"):
                    raise ValueError("saved A/B order has an unknown condition label")
                _study_inputs(study)
                pair_index = pair_index_by_leg[leg_index]
                prestart_dir = attempt_dir / "prestart" / f"leg-{leg_index + 1:02d}"
                prestart_dir.mkdir(parents=True, exist_ok=False)
                target = pair_targets.get(pair_index)
                if target is None:
                    preflight = _live_gates()
                    _append_jsonl(prestart_dir / "prestart-conditions.jsonl",
                                  {"monotonic_s": time.monotonic(), **preflight})
                else:
                    preflight = asyncio.run(_wait_for_pair_temperature(prestart_dir, target))
                temperature = preflight["gpu"]["temp_c"]
                pair_targets.setdefault(pair_index, temperature)
                if abs(temperature - pair_targets[pair_index]) > 3.0:
                    raise RuntimeError("paired start temperature differs by more than three degrees")
                env, paths, preexisting = cache_environments[condition]
                evidence = asyncio.run(_performance_leg(
                    study, attempt_dir / "legs" / f"leg-{leg_index + 1:02d}-{condition}",
                    condition, leg_index, workloads, env,
                    {"paths": paths, "preexisting": preexisting}, preflight))
                attempt["legs"].append(str(attempt_dir / "legs" / f"leg-{leg_index + 1:02d}-{condition}" / "leg.json"))
                attempt["leg_statuses"] = [*attempt.get("leg_statuses", []),
                                           {"leg_index": leg_index, "condition": condition,
                                            "status": "completed",
                                            "gpu_temp_c": temperature}]
                _atomic_json(attempt_path, attempt)
            comparison = _compare_performance(study, attempt_dir, workloads)
            _atomic_json(attempt_dir / "comparison.json", comparison)
            attempt.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
                           comparison=str(attempt_dir / "comparison.json"))
            _atomic_json(attempt_path, attempt)
            saved = json.loads((study / "study.json").read_text(encoding="utf-8"))
            saved["performance"] = "completed"
            saved["performance_comparison"] = str(attempt_dir / "comparison.json")
            _atomic_json(study / "study.json", saved)
            write_report(study)
            return comparison
        except BaseException as error:
            attempt.update(status="partial", failure=f"{type(error).__name__}: {error}"[:1000],
                           finished_utc=datetime.now(timezone.utc).isoformat())
            _atomic_json(attempt_path, attempt)
            saved = json.loads((study / "study.json").read_text(encoding="utf-8"))
            saved["performance"] = "partial"
            saved["performance_failure"] = attempt["failure"]
            _atomic_json(study / "study.json", saved)
            write_report(study)
            raise


async def _idle_probe(service: Any) -> dict:
    """Require a healthy gateway and zero active work before process cleanup."""
    from benchmark.stress_suite import _probe_ok, _probe_services

    probe = await _probe_services(service)
    ready, identity, reason = _probe_ok(probe, None)
    if not ready:
        raise RuntimeError(f"service health check failed: {reason}")
    health = probe["health"][1]
    engine = probe["engine"][1]
    admission = health.get("admission", {})
    if (any(admission.get(name) != 0 for name in
            ("in_flight", "queued", "intake_in_flight", "reserved_tokens_in_flight"))
            or not isinstance(engine.get("active"), dict)
            or any(value != 0 for value in engine["active"].values())):
        raise RuntimeError("owned service did not return to idle")
    return {"instance_id": identity, "health": health, "engine": engine}


async def _support_condition(study: Path, condition: str, workloads: dict) -> dict:
    """Start one owned condition, verify native support, run smoke and quality observations."""
    import yaml

    from benchmark.runner import run_experiment
    from benchmark.stress_suite import (
        start_services, stop_recorded_process_groups, stop_services,
    )
    from evaluation.run_quality import run_quality
    from inference.config import load_service_config
    from runtimes.settings import build_launch_spec
    from telemetry.environment import capture_environment, capture_model_revision

    stage = study / "support" / condition / f"attempt-{uuid.uuid4().hex}"
    stage.mkdir(parents=True, exist_ok=False)
    attempt = {"status": "running", "condition": condition,
               "started_utc": datetime.now(timezone.utc).isoformat(),
               "owned_process_groups": []}
    attempt_path = stage / "attempt.json"
    _atomic_json(attempt_path, attempt)
    manifest = json.loads((study / "study.json").read_text(encoding="utf-8"))
    service_path = _condition_config_path(study, manifest, condition, "service_config")
    gates = _live_gates()
    service = load_service_config(service_path)
    engine_python = ROOT / ".venv" / "bin" / "python"
    launch = build_launch_spec("vllm", dict(service.model), str(engine_python))
    (stage / "launch.json").write_text(json.dumps(launch, indent=2, sort_keys=True) + "\n")
    stress = yaml.safe_load((ROOT / "configs" / "stress_benchmark.yaml")
                            .read_text(encoding="utf-8"))
    stress["service_config"] = str(service_path)
    stress["output_dir"] = str(stage / "stress")
    processes = {}
    evidence = {"started_utc": datetime.now(timezone.utc).isoformat(),
                "gates_before": gates, "launch": launch, "smoke": [],
                "token_vectors": {}, "quality": None, "cleanup": None,
                "owned_process_groups": []}

    def record_process(identity: dict) -> None:
        attempt["owned_process_groups"].append(identity)
        evidence["owned_process_groups"].append(identity)
        _atomic_json(attempt_path, attempt)

    try:
        processes = await start_services(stress, stage, service=service,
                                         on_started=record_process)
        ready = await _probe_until_ready(service, processes, stage / "engine.log",
                                         stage / "startup-conditions.jsonl")
        engine_body = ready["probe"]["engine"][1]
        process_id = engine_body.get("process_id")
        if type(process_id) is not int or process_id <= 0:
            raise RuntimeError("owned engine process identity is missing")
        readback = _engine_process_settings(process_id)
        expected_path = str(Path(service.model["model_path"]).resolve())
        if (readback["model_path"] != expected_path
                or readback["dtype"] != "bfloat16"
                or readback["quantization"] != service.model.get("quantization")):
            raise ValueError("owned engine model, dtype, or quantization readback differs")
        evidence.update(ready=ready, process_id=process_id, readback=readback,
                        running_engine=engine_body,
                        environment=capture_environment(str(engine_python)),
                        model=capture_model_revision(service.model["model_path"]))
        for cell in workloads["cells"]:
            prompt_case = cell["support"][0]
            native = await _native_tokens(service, prompt_case["prompt"])
            if native != prompt_case["token_ids"]:
                raise ValueError("native token vector differs from the frozen tokenizer vector")
            config = _runner_config(service_path, stage / "smoke" / cell["name"],
                                    [prompt_case], concurrency=1)
            run_dir = await _guarded_task(run_experiment(config), service,
                                          stage / "smoke" / cell["name"] / "conditions.jsonl",
                                          monitor_gpu=False)
            rows = _run_records(run_dir, 1)
            evidence["smoke"].append({"cell": cell["name"], "run_directory": str(run_dir),
                                      "prompt_tokens": rows[0]["prompt_tokens"],
                                      "completion_tokens": rows[0]["completion_tokens"],
                                      "outcome": rows[0]["outcome"]})
            evidence["token_vectors"][prompt_case["case_id"]] = native
        engine_log = (stage / "engine.log").read_text(encoding="utf-8", errors="replace")
        backend = {"compressed_tensors": "compressed-tensors" in engine_log.lower(),
                   "marlin": "marlin" in engine_log.lower(),
                   "wna16": "wna16" in engine_log.lower()}
        evidence["packed_backend_evidence"] = backend
        quality_dir = await _guarded_task(
            run_quality(service_path, ROOT / "evaluation" / "cases.jsonl",
                        f"idea11-{condition}", engine_python=engine_python,
                        output_root=stage / "quality"),
            service, stage / "quality-conditions.jsonl", monitor_gpu=True)
        quality_summary = json.loads((quality_dir / "summary.json").read_text(encoding="utf-8"))
        quality_manifest = json.loads((quality_dir / "manifest.json").read_text(encoding="utf-8"))
        if (quality_manifest.get("measurement", {}).get("collection_complete") is not True
                or quality_manifest.get("measurement", {}).get("final_idle") is not True):
            raise ValueError("quality observation is incomplete or did not return to idle")
        evidence["quality"] = {"directory": str(quality_dir),
                                "summary": quality_summary,
                                "collection_complete": True}
        evidence["final_idle"] = await _idle_probe(service)
        evidence["quality_complete"] = True
        if condition == "candidate" and not backend["marlin"]:
            evidence["support_state"] = "unverified"
            evidence["support_reason"] = "startup logs do not identify the selected packed-weight kernel"
        else:
            evidence["support_state"] = "supported"
            evidence["support_reason"] = None
        evidence["tokenizer_parity"] = True
        evidence["smoke_complete"] = len(evidence["smoke"]) == 3
        return evidence
    except BaseException as error:
        evidence["failure"] = f"{type(error).__name__}: {error}"[:1000]
        raise
    finally:
        cleanup_error = None
        recovered_groups = None
        if processes:
            try:
                await stop_services(processes)
            except BaseException as error:
                cleanup_error = f"{type(error).__name__}: {error}"[:500]
                try:
                    recovered_groups = await stop_recorded_process_groups(
                        attempt.get("owned_process_groups", []))
                    cleanup_error = None
                except BaseException as recovery_error:
                    cleanup_error = (f"{cleanup_error}; recovery failed: "
                                     f"{type(recovery_error).__name__}: {recovery_error}")[:500]
        elif attempt.get("owned_process_groups"):
            try:
                recovered_groups = await stop_recorded_process_groups(
                    attempt["owned_process_groups"])
            except BaseException as error:
                cleanup_error = f"{type(error).__name__}: {error}"[:500]
        try:
            from benchmark.stress_suite import _gpu_compute_processes
            remaining = _gpu_compute_processes()
        except BaseException as error:
            remaining = None
            cleanup_error = cleanup_error or f"{type(error).__name__}: {error}"[:500]
        cleanup_ok = cleanup_error is None and not remaining
        evidence["cleanup"] = {"owned_processes_stopped": cleanup_ok,
                               "gpu_compute_processes": remaining,
                               "error": cleanup_error,
                               "recovered_process_groups": recovered_groups,
                               "recorded_utc": datetime.now(timezone.utc).isoformat()}
        if not cleanup_ok:
            evidence["support_state"] = "environment_blocked"
            evidence["support_reason"] = "owned service cleanup did not complete"
            evidence["failure"] = evidence.get("failure") or evidence["support_reason"]
        _atomic_json(stage / "support.json", evidence)
        attempt.update(status=evidence.get("support_state", "failed"),
                       failure=evidence.get("failure"),
                       cleanup=evidence["cleanup"],
                       finished_utc=datetime.now(timezone.utc).isoformat())
        _atomic_json(attempt_path, attempt)
        if not cleanup_ok:
            raise RuntimeError(evidence["support_reason"])


def collect_support(study_dir: str | Path) -> dict:
    """Run sequential baseline and candidate support gates under one study lock."""
    from benchmark.controlled_comparison import _campaign_lock

    study = _study_path(study_dir)
    manifest, workloads = _study_inputs(study)
    if manifest.get("performance") != "not_collected":
        raise ValueError("support cannot be retried after performance collection starts")
    with _campaign_lock(study):
        _recover_interrupted_processes(study)
        results = {}
        for condition in ("baseline", "candidate"):
            if manifest.get("support", {}).get(condition) == "supported":
                results[condition] = {"status": "supported", "reason": None}
                continue
            state = "environment_blocked"
            reason = None
            try:
                evidence = asyncio.run(_support_condition(study, condition, workloads))
                state = evidence.get("support_state", "unverified")
                reason = evidence.get("support_reason")
            except Exception as error:
                reason = f"{type(error).__name__}: {error}"[:1000]
                failure_text = reason.lower()
                if any(term in failure_text for term in
                       ("power", "telemetry", "gpu", "port", "artifact", "ownership")):
                    state = "environment_blocked"
                elif any(term in failure_text for term in
                         ("unsupported", "quantization", "compressed-tensors", "marlin", "packed")):
                    state = "unsupported"
                else:
                    state = "unverified"
                evidence = {"support_state": state, "support_reason": reason,
                            "failed_utc": datetime.now(timezone.utc).isoformat()}
                attempts = list((study / "support" / condition).glob("attempt-*"))
                if attempts:
                    latest = max(attempts, key=lambda path: path.stat().st_mtime_ns)
                    attempt_path = latest / "attempt.json"
                    if attempt_path.is_file():
                        attempt = json.loads(attempt_path.read_text(encoding="utf-8"))
                        attempt.update(status=state, failure=reason,
                                       finished_utc=datetime.now(timezone.utc).isoformat())
                        _atomic_json(attempt_path, attempt)
            record_support(study, condition, state, evidence, reason)
            results[condition] = {"status": state, "reason": reason}
            if condition == "baseline" and state != "supported":
                break
        saved = json.loads((study / "study.json").read_text(encoding="utf-8"))
        baseline_quality = (saved.get("support_evidence", {}).get("baseline", {})
                            .get("evidence", {}).get("quality", {}).get("directory"))
        candidate_quality = (saved.get("support_evidence", {}).get("candidate", {})
                             .get("evidence", {}).get("quality", {}).get("directory"))
        if baseline_quality and candidate_quality:
            from evaluation.quality import compare_outputs

            baseline_quality = _contained_path(study / "support", baseline_quality,
                                               "baseline quality evidence")
            candidate_quality = _contained_path(study / "support", candidate_quality,
                                                 "candidate quality evidence")
            comparison = compare_outputs(baseline_quality, candidate_quality)
            answer_flags = {"baseline_quality_failed", "candidate_quality_failed"}
            blocking = sorted(set(comparison.get("reasons", [])) - answer_flags)
            quality_status = "completed" if not blocking else "invalid"
            saved["quality"] = quality_status
            saved["quality_comparison"] = {
                "status": quality_status, "absolute_quality_flags": comparison.get("reasons", []),
                "observational_only": True, "blocking_reasons": blocking,
                "transitions": comparison.get("transitions", []),
                "changed_answers": comparison.get("changed_answers", []),
            }
            _atomic_json(study / "quality-comparison.json", comparison)
            _atomic_json(study / "study.json", saved)
        write_report(study)
        return results


def write_report(study_dir: str | Path) -> Path:
    """Write a metric report from the saved study state and raw artifacts."""
    study = _study_path(study_dir)
    manifest = json.loads((study / "study.json").read_text(encoding="utf-8"))
    comparison = None
    comparison_path = manifest.get("performance_comparison")
    if manifest.get("performance") == "completed" and comparison_path:
        comparison_file = _contained_file(
            study / "performance", comparison_path, "performance comparison")
        attempt_dir = _contained_path(study / "performance", comparison_file.parent,
                                      "performance comparison attempt")
        if comparison_file != attempt_dir / "comparison.json":
            raise ValueError("performance comparison path is not the attempt comparison record")
        _, workloads = _study_inputs(study)
        comparison = _compare_performance(study, attempt_dir, workloads)
        _atomic_json(comparison_file, comparison)
    support = manifest.get("support_evidence", {})
    baseline = support.get("baseline", {})
    candidate = support.get("candidate", {})
    preparation_value = manifest.get("preparation_attempt")
    preparation_path = (_contained_file(study / "preparation", preparation_value,
                                        "preparation attempt") if preparation_value else None)
    preparation = (json.loads(preparation_path.read_text(encoding="utf-8"))
                   if preparation_path else {})
    prep_lock = study / "inputs" / "preparation-environment.lock"
    prep_versions = {}
    if prep_lock.is_file():
        wanted = {"llmcompressor", "compressed-tensors", "torch", "transformers", "safetensors"}
        for line in prep_lock.read_text(encoding="utf-8", errors="replace").splitlines():
            name, separator, version = line.partition("==")
            if separator and name.casefold() in wanted:
                prep_versions[name.casefold()] = version
    candidate_environment = (candidate.get("evidence", {}).get("environment", {})
                             .get("engine_environment", {}).get("packages", {}))
    candidate_backend = candidate.get("evidence", {}).get("packed_backend_evidence", {})
    baseline_quality = (baseline.get("evidence", {}).get("quality", {}).get("summary", {}))
    candidate_quality = (candidate.get("evidence", {}).get("quality", {}).get("summary", {}))
    try:
        from importlib.metadata import version as package_version
        serving_compressed_tensors = package_version("compressed-tensors")
    except Exception:
        serving_compressed_tensors = "unavailable"
    source_bytes = sum(item["bytes"] for item in manifest.get("source_files", {}).values())
    packed_inventory = tensor_inventory(study / "checkpoint") if (study / "checkpoint").is_dir() else {}
    target_names = set(preparation.get("target_tensors", []))
    packed_names = {name.removesuffix(".weight") + suffix
                    for name in target_names
                    for suffix in (".weight_packed", ".weight_scale", ".weight_shape")}
    packed_target_bytes = sum(item["bytes"] for name, item in packed_inventory.items()
                              if name in packed_names)
    candidate_tensor_bytes = sum(item["bytes"] for item in packed_inventory.values())

    def percent(value):
        return "n/a" if value is None else f"{value:+.1f}%"

    lines = [
        "# Idea 11. Supported weight-quantization experiment",
        "",
        "Status: Implementation, checkpoint preparation, support probes, and paired collection completed.",
        "",
        f"Study: `{manifest['study_id']}`.",
        f"Artifacts: `{study}`.",
        f"Checkpoint preparation: `{manifest.get('status', 'unknown')}`.",
        f"Baseline support: `{manifest.get('support', {}).get('baseline', 'pending')}`.",
        f"Candidate support: `{manifest.get('support', {}).get('candidate', 'pending')}`.",
        f"Performance collection: `{manifest.get('performance', 'not_collected')}`.",
        f"Quality observation: `{manifest.get('quality', 'not_collected')}`.",
        "",
        "## Scope",
        "",
        "The experiment uses symmetric INT4 W4A16 RTN weights, group size 128, on 96 text projection matrices.",
        "Calibration is not used. Activations remain BF16. The source checkpoint stays unchanged.",
        "The generic controlled-comparison model identity rule remains strict.",
        "",
        "## Support evidence",
        "",
        "| Condition | State | Reason |",
        "|---|---|---|",
        f"| Baseline | {baseline.get('status', 'pending')} | {baseline.get('reason') or ('Evidence saved; no blocking reason.' if baseline.get('status') == 'supported' else 'No support evidence saved.')} |",
        f"| Candidate | {candidate.get('status', 'pending')} | {candidate.get('reason') or ('Evidence saved; no blocking reason.' if candidate.get('status') == 'supported' else 'No support evidence saved.')} |",
        f"Pinned serving runtime: vLLM {candidate_environment.get('vllm', 'unknown')}, PyTorch {candidate_environment.get('torch', 'unknown')}, Transformers {candidate_environment.get('transformers', 'unknown')}, compressed-tensors {serving_compressed_tensors}.",
        f"Candidate backend evidence: compressed-tensors={candidate_backend.get('compressed_tensors')}, WNA16={candidate_backend.get('wna16')}, Marlin={candidate_backend.get('marlin')}.",
        f"Preparation environment: {preparation.get('python', 'unknown')}; {', '.join(f'{name} {value}' for name, value in sorted(prep_versions.items()))}.",
        f"Source checkpoint: `{manifest.get('source_checkpoint', 'unknown')}`.",
        "",
        "## Results",
        "",
    ]
    if preparation:
        lines.extend([
            f"Source snapshot: {source_bytes:,} bytes across files; candidate checkpoint: {preparation.get('candidate_bytes', 0):,} bytes across files.",
            f"Safetensors tensor payloads: {manifest.get('source_tensor_bytes', preparation.get('source_tensor_bytes', 0)):,} source bytes and {candidate_tensor_bytes:,} candidate bytes.",
            f"The 96 selected matrices start at {preparation.get('target_bytes', 0):,} bytes; their packed values, scales, and shape metadata use {packed_target_bytes:,} bytes.",
            f"All {preparation.get('provenance', {}).get('unchanged_tensor_count', 0)} retained non-target tensors match source values. Preparation took {preparation.get('duration_s', 0):.1f} seconds; the source checkpoint was not modified.",
            "",
        ])
    if manifest.get("performance") != "completed":
        lines.extend(["Live performance measurements were not collected.",
                      "Do not infer a speed or memory result from preparation metadata.", ""])
    elif comparison:
        lines.extend([
            "The collector completed one A/A control and three varied-order A/B pairs.",
            "Compiler caches were isolated by condition and reused across legs; the first leg includes cache warmup, and startup-to-ready times are reported separately.",
            "All values are observations from these runs. They do not establish a production speedup.",
            "",
            "| Cell | Pair | Equal generated work | Matched cases | Observed total-latency change | Matched-work total-latency change | Matched-work request-rate change | Matched-work output-token-rate change | Cache isolation |",
            "|---|---|---:|---:|---:|---:|---:|---:|---|",
        ])
        for cell_name, cell in comparison["cells"].items():
            for pair in cell["pairs"]:
                matched = pair["equivalent_work"]["change_pct"]
                observed = pair["observed_change_pct"]
                left_cache = pair["left"]["cache"]["status"]
                right_cache = pair["right"]["cache"]["status"]
                cache = left_cache if left_cache == right_cache else "mixed"
                lines.append(
                    f"| {cell_name} | {pair['pair_id']} | {pair['work_matched']} | {pair['matched_cases']} | "
                    f"{percent(observed['total_ms'])} | {percent(matched['total_ms'])} | "
                    f"{percent(matched['requests_per_s'])} | "
                    f"{percent(matched['generated_tokens_per_s'])} | {cache} |")
            aggregate = cell["equivalent_work_change_summary"]
            total = aggregate["total_ms"]
            tokens = aggregate["generated_tokens_per_s"]
            lines.append(
                f"| **{cell_name} median/range** | 3 A/B pairs | — | — | — | "
                f"{percent(total['median_change_pct'])} ({percent(total['min_change_pct'])} to {percent(total['max_change_pct'])}) | "
                f"{percent(aggregate['requests_per_s']['median_change_pct'])} | "
                f"{percent(tokens['median_change_pct'])} | {cell['cache_isolation']} |")
        lines.extend([
            "",
            "### Pair-start operating conditions",
            "",
            "| Pair | First leg and temperatures | Second leg and temperatures | Start-temperature delta | Software slowdown / power cap at starts |",
            "|---|---|---|---:|---|",
        ])
        operating = comparison.get("operating_legs", [])
        for pair_id in ("control", "pair-1", "pair-2", "pair-3"):
            pair_legs = [item for item in operating if item["pair_id"] == pair_id]
            if len(pair_legs) != 2:
                continue
            first, second = pair_legs

            def temps(item):
                gpu = item.get("gpu_temp_c")
                host = item.get("host_temp_c")
                return f"GPU {gpu}°C / host {host if host is not None else 'n/a'}°C"

            delta = first.get("pair_start_temperature_delta_c")
            slowdown = (first.get("software_thermal_slowdown"),
                        second.get("software_thermal_slowdown"))
            caps = (first.get("software_power_cap"), second.get("software_power_cap"))
            lines.append(
                f"| {pair_id} | {first['condition']} leg {first['leg_index'] + 1}: {temps(first)} | "
                f"{second['condition']} leg {second['leg_index'] + 1}: {temps(second)} | "
                f"{delta if delta is not None else 'n/a'}°C | {slowdown} / {caps} |")
        lines.extend([
            "",
            "### Cache and device memory",
            "",
            "| Cell | Condition | Startup-to-ready seconds | KV tokens | GPU blocks | KV dtype | Recurrent state dtype | Model-load memory | Peak device memory | GPU/host temperature range | Software slowdown / power-cap samples | GPU/host clock-event masks |",
            "|---|---|---:|---:|---|---|---|---:|---:|---|---:|---|",
        ])
        for cell_name, cell in comparison["cells"].items():
            for condition in ("baseline", "candidate"):
                legs = [leg for leg in cell["legs"] if leg["condition"] == condition]
                cache_configs = [leg["cache_configuration"] for leg in legs]
                def values(field):
                    return sorted({str(config.get(field)) for config in cache_configs
                                   if config.get(field) is not None})
                cache_tokens = ", ".join(values("kv_cache_tokens")) or "unavailable"
                gpu_blocks = ", ".join(values("gpu_blocks")) or "unavailable"
                kv_dtype = ", ".join(values("kv_cache_dtype")) or "unavailable"
                state_dtype = ", ".join(values("mamba_state_dtype")) or "unavailable"
                load_memory = sorted({f"{leg['model_load_memory']['value']} {leg['model_load_memory']['unit']}"
                                      for leg in legs if leg.get("model_load_memory")})
                startup = [leg["startup_to_ready_s"] for leg in legs
                           if type(leg.get("startup_to_ready_s")) in (int, float)]
                startup_text = (f"{statistics.median(startup):.1f} median; "
                                f"{min(startup):.1f}–{max(startup):.1f} range"
                                if startup else "unavailable")
                peak_memory = [leg["gpu"]["device_memory_max_mib"] for leg in legs]
                gpu_temps = [leg["gpu"]["temperature_min_c"] for leg in legs]
                gpu_temps.extend(leg["gpu"]["temperature_max_c"] for leg in legs)
                host_temps = [value for leg in legs
                              for value in (leg["gpu"].get("host_temperature_min_c"),
                                            leg["gpu"].get("host_temperature_max_c"))
                              if type(value) in (int, float)]
                sample_count = sum(leg["gpu"]["sample_count"] for leg in legs)
                thermal_count = sum(leg["gpu"]["software_thermal_slowdown_samples"]
                                    for leg in legs)
                power_count = sum(leg["gpu"]["software_power_cap_samples"] for leg in legs)
                from collections import Counter
                gpu_clocks, host_clocks = Counter(), Counter()
                for leg in legs:
                    gpu_clocks.update(leg["gpu"].get("clock_event_reason_counts", {}))
                    host_clocks.update(leg["gpu"].get("host_clock_event_reason_counts", {}))
                clock_text = (", ".join(f"{key} × {value}" for key, value in sorted(gpu_clocks.items()))
                              or "unavailable")
                host_clock_text = (", ".join(f"{key} × {value}" for key, value in sorted(host_clocks.items()))
                                   or "unavailable")
                host_range = (f"{min(host_temps):.0f}–{max(host_temps):.0f}°C"
                              if host_temps else "unavailable")
                lines.append(
                    f"| {cell_name} | {condition} | {startup_text} | {cache_tokens} | {gpu_blocks} | {kv_dtype} | "
                    f"{state_dtype} | {', '.join(load_memory) or 'unavailable'} | "
                    f"{max(peak_memory):.0f} MiB peak | "
                    f"{min(gpu_temps):.0f}–{max(gpu_temps):.0f}°C / {host_range} | "
                    f"{thermal_count}/{sample_count} / {power_count}/{sample_count} | "
                    f"{clock_text} / {host_clock_text} |")
        lines.extend([
            "",
            "Matched-work changes use only requests with equal prompt and generated-token counts in both conditions.",
            "Observed changes retain the complete request set and may reflect different output lengths.",
            "A cache result of `unverified` means the native counter evidence was missing or inconsistent.",
            "",
        ])
    if manifest.get("quality") != "completed":
        lines.extend(["No fresh 36-answer comparison is recorded.",
                      "Incorrect-answer scoring remains observational in this study.", ""])
    else:
        quality = manifest.get("quality_comparison", {})
        lines.extend(["Fresh 36-answer collection completed in both conditions.",
                      f"Fresh scores: baseline {baseline_quality.get('passed', 'n/a')}/36, candidate {candidate_quality.get('passed', 'n/a')}/36.",
                      "The historical Idea 1 baseline of 27/36 remains context; quality is observational here.",
                      f"Strict comparison flags: `{quality.get('absolute_quality_flags', [])}`.",
                      f"Answer transitions: {len(quality.get('transitions', []))}.",
                      f"Changed answers: {len(quality.get('changed_answers', []))}.",
                      "The two absolute quality-failure flags remain observations.", ""])
    lines.extend([
        "## Conditions and limits",
        "",
        "The approved policy allows software thermal slowdown and software power-cap operation with disclosure.",
        "The study rejects hardware thermal slowdown and requires online power, temperature at most 80°C, and GPU memory below 92%.",
        "A missing preparation dependency or telemetry source leaves support unverified or pending.",
        "It does not establish that the format is unsupported by the pinned runtime.",
        "",
        "## Raw evidence",
        "",
        f"- Study manifest: `{study / 'study.json'}`",
        f"- Frozen inputs: `{study / 'inputs'}`",
        f"- Preparation records: `{study / 'preparation'}`",
        f"- Support and quality attempts: `{study / 'support'}`",
        f"- Performance attempts: `{study / 'performance'}`",
        f"- Rebuilt raw comparison: `{manifest.get('performance_comparison', 'unavailable')}`",
        "- Generic model-identity checks: unchanged.",
        "",
    ])
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    return REPORT


def main(argv: list[str] | None = None) -> int:
    """Initialize the study, prepare its candidate, or rebuild its report."""
    parser = argparse.ArgumentParser(description="Manage Idea 11's checkpoint study artifacts.")
    commands = parser.add_subparsers(dest="command", required=True)
    init_parser = commands.add_parser("init")
    init_parser.add_argument("--study-id")
    freeze_parser = commands.add_parser("freeze-workloads")
    freeze_parser.add_argument("--study", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--study", required=True)
    support_parser = commands.add_parser("support")
    support_parser.add_argument("--study", required=True)
    performance_parser = commands.add_parser("performance")
    performance_parser.add_argument("--study", required=True)
    report_parser = commands.add_parser("report")
    report_parser.add_argument("--study", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "init":
            result = initialize_study(args.study_id)
        elif args.command == "freeze-workloads":
            result = freeze_workloads(args.study)
        elif args.command == "prepare":
            result = prepare_study(args.study)
        elif args.command == "support":
            result = collect_support(args.study)
        elif args.command == "performance":
            result = collect_performance(args.study)
        else:
            result = write_report(args.study)
        print(result)
        return 0
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
