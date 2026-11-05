"""Measure controlled reuse of the native vLLM prefix cache.

JSON means JavaScript Object Notation. YAML means YAML Ain't Markup Language.
GPU means graphics processing unit. MiB means mebibyte.
Flow: Check prior gates → Verify cache support → Freeze native tokens → Run isolated legs → Rebuild comparisons
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import suppress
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

import httpx
import yaml

from benchmark.capacity_suite import (
    _hardware_conditions, _running_identity, _safe_gpu_sample, sample_admission,
)
from benchmark.controlled_comparison import _campaign_lock
from benchmark.idea_suite import load_suite, read_json, summarize_run, run_suite
from benchmark.metrics import latency_summary
from benchmark.runner import load_experiment_config, run_experiment
from benchmark.stress_suite import (
    _free_port, _gpu_compute_processes, _service_ports, _wait_ready,
    load_stress_config, start_services, stop_services,
)
from experiments.compiled_execution import measure_startup, _cache_environment
from inference.config import ROOT, load_service_config
from runtimes.vllm.readback import read_vllm_scheduler_settings
from telemetry.environment import hash_config

PHASE2 = ROOT / "Ideas" / "phase2"
ARTIFACT_ROOT = PHASE2 / "artifacts"
METRIC_ROOT = ROOT / "Ideas" / "Metric"
MAX_CONFIG_BYTES = 1024 * 1024
MAX_TOKENIZER_BYTES = 65536
MAX_METRICS_BYTES = 1024 * 1024
METRIC_NAMES = {
    "queries": "vllm:prefix_cache_queries_total",
    "hits": "vllm:prefix_cache_hits_total",
    "preemptions": "vllm:num_preemptions_total",
}
CONDITIONS = ("cold", "warm", "divergence")
TRIPLET_ORDERS = (
    ("cold", "warm", "divergence"),
    ("warm", "divergence", "cold"),
    ("divergence", "cold", "warm"),
)
FIXED_CONTROLS = {
    "logical_name": "qwen3.5-0.8b",
    "runtime": "vllm",
    "dtype": "bfloat16",
    "gpu_memory_utilization": 0.85,
    "max_model_len": 4096,
    "max_num_seqs": 8,
    "max_num_batched_tokens": 2048,
    "enable_chunked_prefill": True,
    "max_in_flight": 8,
    "max_queued": 8,
    "max_intake": 16,
    "max_tokens_in_flight": 32768,
    "max_queue_wait_s": 30.0,
    "total_budget_s": 60.0,
    "request_timeout_s": 90.0,
    "leg_timeout_s": 600.0,
    "warmup_requests": 2,
    "families": 10,
    "pilot_families": 2,
    "output_tokens": 32,
    "sample_interval_s": 0.5,
    "admission_sample_interval_s": 1.0,
    "power_sample_interval_s": 10.0,
    "health_timeout_s": 2.0,
    "health_max_bytes": 65536,
    "max_gpu_temperature_c": 85.0,
    "max_gpu_memory_fraction": 0.92,
    "between_leg_temp_delta_c": 3.0,
    "allow_software_thermal_slowdown": True,
}


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_yaml(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError("prefix study configuration exceeds one mebibyte")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError("prefix study configuration must contain a mapping")
    return value


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _read_rows(path: Path) -> list[dict]:
    if not path.is_file():
        raise ValueError(f"required evidence file is missing: {path.name}")
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON mappings in {path.name}")
        rows.append(value)
    return rows


def load_prefix_study(source: str | Path | dict) -> dict:
    """Check the fixed Idea 8 configuration and repository-contained sources."""
    data = dict(source) if isinstance(source, dict) else _read_yaml(_resolve(source))
    required = {
        "version", "source_suite", "service_source", "engine_source",
        "prior_gate_status", "prior_gate_evidence", "controls",
    }
    if set(data) != required or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("prefix study must use the version 1 schema")
    if data["controls"] != FIXED_CONTROLS:
        raise ValueError("prefix study controls must match the fixed Idea 8 values")
    gate = data["prior_gate_status"]
    if gate not in ("pending", "complete", "scope_decision"):
        raise ValueError("prior_gate_status must be pending, complete, or scope_decision")
    evidence = data["prior_gate_evidence"]
    if not isinstance(evidence, str) or not evidence.strip() or len(evidence) > 512:
        raise ValueError("prior gate evidence must contain at most 512 characters")
    if gate == "complete":
        prior_report = ROOT / "Ideas" / "phase2" / "idea-chunked-prefill-budget-report.md"
        status = next((line for line in prior_report.read_text(encoding="utf-8").splitlines()
                       if line.startswith("Status:")), "")
        if "complete" not in status.casefold() or "blocked" in status.casefold():
            raise ValueError("Idea 7 report does not record completed live gates")
    sources = {}
    for name in ("source_suite", "service_source", "engine_source"):
        value = data[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must identify a repository file")
        path = _resolve(value)
        if not path.is_file() or not _inside(path, ROOT.resolve()):
            raise ValueError(f"{name} must identify a repository file")
        sources[name] = path
    suite = load_suite(sources["source_suite"])
    by_id = {case["case_id"] for case in suite["expanded_cases"]}
    if not {"shared-prefix-a", "shared-prefix-b", "unique-prefix-control"} <= by_id:
        raise ValueError("source suite must contain the coastal shared-prefix cases")
    source_data = _read_yaml(sources["source_suite"])
    source_cases = {item.get("case_id"): item for item in source_data.get("cases", [])
                    if isinstance(item, dict)}
    shared = source_cases.get("shared-prefix-a")
    if (not isinstance(shared, dict) or not isinstance(shared.get("prefix"), str)
            or type(shared.get("prefix_repeat")) is not int
            or shared.get("prefix_group") != "coastal-shared"):
        raise ValueError("source suite does not define the required coastal shared prefix")
    _read_yaml(sources["service_source"])
    _read_yaml(sources["engine_source"])
    return {
        **data,
        "_paths": sources,
        "_source_hashes": {name: _sha256(path) for name, path in sources.items()},
        "_source_cases": source_cases,
    }


def _write_inputs(study_dir: Path, config: dict) -> dict:
    inputs = study_dir / "inputs"
    inputs.mkdir()
    source_copies = {}
    for name, path in config["_paths"].items():
        destination = inputs / {
            "source_suite": "source-suite.yaml",
            "service_source": "service-source.yaml",
            "engine_source": "engine-source.yaml",
        }[name]
        shutil.copyfile(path, destination)
        source_copies[name] = str(destination)
    controls = config["controls"]
    engine = _read_yaml(config["_paths"]["engine_source"])
    engine.update({
        "logical_name": controls["logical_name"],
        "runtime": controls["runtime"],
        "dtype": controls["dtype"],
        "gpu_memory_utilization": controls["gpu_memory_utilization"],
        "max_model_len": controls["max_model_len"],
        "max_num_seqs": controls["max_num_seqs"],
        "max_num_batched_tokens": controls["max_num_batched_tokens"],
        "enable_chunked_prefill": controls["enable_chunked_prefill"],
        "enforce_eager": False,
    })
    if engine.get("model_path") is None:
        raise ValueError("engine source must identify the pinned Qwen model")
    engine_path = inputs / "engine.yaml"
    engine_path.write_text(yaml.safe_dump(engine, sort_keys=False), encoding="utf-8")
    service_data = _read_yaml(config["_paths"]["service_source"])
    service_data["backend"]["config"] = str(engine_path.relative_to(ROOT))
    service_data.setdefault("admission", {}).update({
        "max_in_flight": controls["max_in_flight"],
        "max_queued": controls["max_queued"],
        "max_intake": controls["max_intake"],
        "max_tokens_in_flight": controls["max_tokens_in_flight"],
        "max_queue_wait_s": controls["max_queue_wait_s"],
    })
    service_data.setdefault("timeouts", {}).update({
        "total_budget_s": controls["total_budget_s"],
        "max_total_s": controls["total_budget_s"],
    })
    service_data.setdefault("telemetry", {})["path"] = str(study_dir / "telemetry.jsonl")
    service_path = inputs / "service.yaml"
    service_path.write_text(yaml.safe_dump(service_data, sort_keys=False), encoding="utf-8")
    config_copy = inputs / "config.yaml"
    config_copy.write_text(
        yaml.safe_dump({key: value for key, value in config.items() if not key.startswith("_")},
                       sort_keys=False), encoding="utf-8")
    return {
        **source_copies,
        "config": str(config_copy),
        "engine": str(engine_path),
        "service": str(service_path),
        "source_hashes": config["_source_hashes"],
        "config_hash": _sha256(config_copy),
        "engine_hash": _sha256(engine_path),
        "service_hash": _sha256(service_path),
    }


def _cache_resolver(engine: dict, interpreter: Path) -> dict:
    script = r'''
import json
import sys
from importlib.metadata import version
from pathlib import Path
import vllm
from vllm.engine.arg_utils import EngineArgs

if version("vllm") != "0.30.0":
    raise RuntimeError("prefix support resolver requires vLLM 0.30.0")
cfg = json.loads(sys.argv[1])
args = EngineArgs(
    model=cfg["model_path"], dtype=cfg["dtype"],
    gpu_memory_utilization=cfg["gpu_memory_utilization"],
    max_model_len=cfg["max_model_len"], tensor_parallel_size=cfg["tensor_parallel_size"],
    max_num_seqs=cfg["max_num_seqs"],
    max_num_batched_tokens=cfg["max_num_batched_tokens"],
    enable_chunked_prefill=cfg["enable_chunked_prefill"],
    trust_remote_code=True,
)
resolved = args.create_engine_config()
cache = resolved.cache_config
print(json.dumps({
    "version": version("vllm"),
    "package_root": str(Path(vllm.__file__).resolve().parent),
    "enable_prefix_caching": cache.enable_prefix_caching,
    "prefix_match_unit": cache.prefix_match_unit,
    "prefix_caching_hash_algo": cache.prefix_caching_hash_algo,
    "prefix_cache_retention_interval": cache.prefix_cache_retention_interval,
    "block_size": cache.block_size,
    "max_num_seqs": resolved.scheduler_config.max_num_seqs,
    "max_num_batched_tokens": resolved.scheduler_config.max_num_batched_tokens,
    "enable_chunked_prefill": resolved.scheduler_config.enable_chunked_prefill,
}, allow_nan=False))
'''
    command = [str(interpreter), "-I", "-c", script,
               json.dumps(engine, allow_nan=False, separators=(",", ":"))]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90, check=True)
    if len(result.stdout) > 65536:
        raise ValueError("native prefix resolver output exceeds 64 KiB")
    try:
        value = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        raise ValueError("native prefix resolver did not return JSON") from error
    if (not isinstance(value, dict) or value.get("version") != "0.30.0"
            or type(value.get("enable_prefix_caching")) is not bool
            or type(value.get("max_num_seqs")) is not int
            or type(value.get("max_num_batched_tokens")) is not int
            or type(value.get("enable_chunked_prefill")) is not bool):
        raise ValueError("native prefix resolver returned incomplete settings")
    return value


def _parse_support_log(text: str, resolved: dict, source_hashes: dict) -> dict:
    group_matches = re.findall(r"kv cache group sizes \[([0-9, ]+)\]", text)
    lcm_matches = re.findall(r"kv lcm block sizes ([0-9]+)", text)
    if len(set(group_matches)) != 1 or len(set(lcm_matches)) != 1:
        raise RuntimeError("startup log does not prove one native hybrid cache layout")
    group_sizes = [int(value.strip()) for value in group_matches[0].split(",") if value.strip()]
    if not group_sizes or any(value < 1 for value in group_sizes):
        raise RuntimeError("native cache group sizes are invalid")
    resume_alignment = math.lcm(*group_sizes)
    if int(lcm_matches[0]) != resume_alignment:
        raise RuntimeError("native cache group alignment differs from its group sizes")
    if len(set(group_sizes)) != 1 and resolved.get("prefix_match_unit") is None:
        raise RuntimeError("mixed cache groups need an observed native hash granularity")
    hash_granularity = resolved.get("prefix_match_unit") or math.gcd(*group_sizes)
    if type(hash_granularity) is not int or hash_granularity < 1 or resume_alignment % hash_granularity:
        raise RuntimeError("native prefix hash granularity does not align with cache groups")
    if resolved.get("enable_prefix_caching") is not True:
        raise RuntimeError("pinned native resolver does not enable prefix caching")
    if not re.search(r"enable_prefix_caching=True", text):
        raise RuntimeError("startup log does not prove prefix caching is enabled")
    if not re.search(r"Mamba cache mode is set to 'align'", text):
        raise RuntimeError("startup log does not prove Mamba align cache mode")
    block_count = min(4, (4096 - 64 - 32) // resume_alignment)
    if block_count < 2 or 64 + 32 >= resume_alignment:
        raise RuntimeError("native cache boundaries cannot fit the fixed prefix workload")
    shared_tokens = block_count * resume_alignment
    return {
        "version": resolved["version"],
        "cache_enabled": True,
        "mamba_cache_mode": "align",
        "group_sizes": group_sizes,
        "resume_alignment": resume_alignment,
        "hash_granularity": hash_granularity,
        "shared_prefix_tokens": shared_tokens,
        "prompt_tokens": shared_tokens + 64,
        "output_tokens": 32,
        "prefix_match_unit": resolved.get("prefix_match_unit"),
        "hash_algorithm": resolved.get("prefix_caching_hash_algo"),
        "retention_interval": resolved.get("prefix_cache_retention_interval"),
        "resolved_settings": resolved,
        "native_source_hashes": source_hashes,
    }


def inspect_prefix_support(
    engine_config: dict, startup: dict, interpreter: str | Path,
) -> dict:
    """Resolve pinned cache defaults and match them to owned startup logs."""
    if not isinstance(startup, dict) or startup.get("status") != "completed":
        raise RuntimeError("owned startup probe did not complete")
    output = Path(startup.get("output_dir", "")).resolve()
    logs = Path(startup.get("logs_dir", "")).resolve()
    log_path = logs / "engine.log"
    if not _inside(log_path.resolve(), output) or not log_path.is_file():
        raise ValueError("startup engine log must remain inside its owned output")
    resolved = _cache_resolver(engine_config, Path(interpreter))
    source_root = Path(resolved["package_root"]).resolve()
    source_names = (
        "config/cache.py",
        "v1/core/kv_cache_utils.py",
        "v1/core/kv_cache_manager.py",
        "v1/core/single_type_kv_cache_manager.py",
        "v1/metrics/loggers.py",
        "v1/metrics/stats.py",
    )
    source_hashes = {}
    for name in source_names:
        path = source_root / name
        if not path.is_file():
            raise RuntimeError(f"pinned cache source is missing: {name}")
        source_hashes[name] = _sha256(path)
    text = log_path.read_text(encoding="utf-8", errors="replace")
    support = _parse_support_log(text, resolved, source_hashes)
    cleanup = startup.get("cleanup")
    owned = cleanup.get("owned_processes", {}) if isinstance(cleanup, dict) else {}
    pids = {value.get("pid") for value in owned.values() if isinstance(value, dict)}
    ready = startup.get("ready_identity")
    if (not isinstance(ready, str) or not ready
            or not any(type(pid) is int and f"pid={pid}" in text for pid in pids)
            or cleanup.get("status") != "completed"):
        raise RuntimeError("startup log is not bound to its owned engine process")
    support["startup_identity"] = ready
    support["startup_logs"] = str(log_path)
    return support


def _load_local_tokenizer(model_path: str | Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise RuntimeError("the pinned model tokenizer package is unavailable") from error
    return AutoTokenizer.from_pretrained(
        str(model_path), trust_remote_code=True, local_files_only=True,
    )


def _encode(tokenizer, text: str) -> list[int]:
    values = tokenizer.encode(text, add_special_tokens=True)
    if not isinstance(values, list) or any(type(value) is not int for value in values):
        raise ValueError("local tokenizer returned invalid token identifiers")
    return values


def _pad_body(tokenizer, marker: str, body: str, target: int) -> str:
    prefix = marker.rstrip() + "\n"
    body = body.strip() + "\n"
    while len(_encode(tokenizer, prefix + body)) <= target:
        prefix += body
    if len(_encode(tokenizer, prefix)) > target:
        raise ValueError("source prefix is larger than the native target")
    lo, hi = 0, target - len(_encode(tokenizer, prefix)) + 8
    while lo <= hi:
        middle = (lo + hi) // 2
        candidate = prefix + (" x" * middle)
        count = len(_encode(tokenizer, candidate))
        if count == target:
            return candidate
        if count < target:
            lo = middle + 1
        else:
            hi = middle - 1
    for count in range(max(0, hi - 8), min(target, lo + 8) + 1):
        candidate = prefix + (" x" * count)
        if len(_encode(tokenizer, candidate)) == target:
            return candidate
    raise ValueError("local tokenizer could not form the exact prefix")


def _fit_prompt(tokenizer, prefix: str, suffix: str, target: int) -> tuple[str, list[int]]:
    base = prefix.rstrip() + " " + suffix
    lo, hi = 0, max(0, target - len(_encode(tokenizer, base)) + 8)
    while lo <= hi:
        adjustment = (lo + hi) // 2
        prompt = base + (" x" * adjustment) + "."
        tokens = _encode(tokenizer, prompt)
        if len(tokens) == target:
            return prompt, tokens
        if len(tokens) < target:
            lo = adjustment + 1
        else:
            hi = adjustment - 1
    for adjustment in range(max(0, hi - 8), min(target, lo + 8) + 1):
        prompt = base + (" x" * adjustment) + "."
        tokens = _encode(tokenizer, prompt)
        if len(tokens) == target:
            return prompt, tokens
    raise ValueError("local tokenizer could not fit the prompt to the exact target")


def prepare_prefix_workload(config: dict, support: dict, tokenizer) -> dict:
    """Build deterministic family prompts and provisional local token vectors."""
    controls = config["controls"]
    prefix_tokens = support["shared_prefix_tokens"]
    prompt_tokens = support["prompt_tokens"]
    source = config["_source_cases"]["shared-prefix-a"]["prefix"]
    body = "\n".join(source.splitlines()[1:]).strip()
    measured, pilots = [], []
    for index in range(controls["families"] + controls["pilot_families"]):
        pilot = index < controls["pilot_families"]
        name = f"pilot-{index + 1:02d}" if pilot else f"family-{index - controls['pilot_families'] + 1:02d}"
        marker = f"Record family {index + 1:02d}."
        shared = _pad_body(tokenizer, marker, body, prefix_tokens)
        suffix_a = f"Primer note amber {index + 1:02d}"
        suffix_b = f"Probe note birch {index + 1:02d}"
        prompt_a, tokens_a = _fit_prompt(tokenizer, shared, suffix_a, prompt_tokens)
        prompt_b, tokens_b = _fit_prompt(tokenizer, shared, suffix_b, prompt_tokens)
        neutral_prefix = _pad_body(
            tokenizer, f"Neutral control {index + 1:02d}.", body, prompt_tokens - 64)
        diverging_prefix = _pad_body(
            tokenizer, f"Diverging control {index + 1:02d}.", body, prompt_tokens - 64)
        prompt_z, tokens_z = _fit_prompt(tokenizer, neutral_prefix, suffix_a, prompt_tokens)
        prompt_d, tokens_d = _fit_prompt(tokenizer, diverging_prefix, suffix_b, prompt_tokens)
        family = {
            "family_id": name,
            "pilot": pilot,
            "prompts": {
                "A": {"prompt": prompt_a, "local_tokens": tokens_a, "max_tokens": 32},
                "B": {"prompt": prompt_b, "local_tokens": tokens_b, "max_tokens": 32},
                "Z": {"prompt": prompt_z, "local_tokens": tokens_z, "max_tokens": 32},
                "D": {"prompt": prompt_d, "local_tokens": tokens_d, "max_tokens": 32},
            },
        }
        (pilots if pilot else measured).append(family)
    warmups = []
    for index in range(controls["warmup_requests"]):
        warmup_prefix = _pad_body(
            tokenizer, f"Disjoint warmup {index + 1:02d}.", body, prompt_tokens - 64)
        prompt, tokens = _fit_prompt(
            tokenizer, warmup_prefix, f"Warmup result {index + 1:02d}", prompt_tokens)
        warmups.append({
            "case_id": f"warmup-{index + 1:02d}",
            "prompt": prompt,
            "local_tokens": tokens,
            "max_tokens": 32,
        })
    return {
        "schema_version": 1,
        "support_hash": hash_config(support),
        "hash_granularity": support["hash_granularity"],
        "resume_alignment": support["resume_alignment"],
        "shared_prefix_tokens": prefix_tokens,
        "prompt_tokens": prompt_tokens,
        "output_tokens": 32,
        "source_case_ids": ["shared-prefix-a", "shared-prefix-b", "unique-prefix-control"],
        "families": measured,
        "pilot_families": pilots,
        "warmup_cases": warmups,
    }


async def tokenize_prefix_cases(service, cases: list[dict]) -> list[dict]:
    """Read bounded complete token vectors from the existing native endpoint."""
    if service.runtime != "vllm" or len(cases) > 128:
        raise ValueError("native tokenization requires vLLM and at most 128 prompts")
    root = service.base_url.rstrip("/").removesuffix("/v1")
    result = []
    async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
        for case in cases:
            payload = {
                "model": service.model["served_model_name"],
                "prompt": case["prompt"],
                "add_special_tokens": True,
            }
            data = bytearray()
            async with client.stream(
                "POST", root + "/tokenize", json=payload,
                headers={"Accept-Encoding": "identity"}, timeout=2.0,
            ) as response:
                response.raise_for_status()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    raise ValueError("tokenizer endpoint must use identity encoding")
                async for chunk in response.aiter_bytes(chunk_size=8192):
                    data.extend(chunk)
                    if len(data) > MAX_TOKENIZER_BYTES:
                        raise ValueError("tokenizer response exceeds 64 KiB")
            try:
                decoded = json.loads(data)
            except (ValueError, UnicodeDecodeError) as error:
                raise ValueError("tokenizer response is not valid JSON") from error
            if not isinstance(decoded, dict):
                raise ValueError("tokenizer response must contain a mapping")
            tokens, count = decoded.get("tokens"), decoded.get("count")
            if (type(count) is not int or count < 0 or not isinstance(tokens, list)
                    or len(tokens) != count
                    or any(type(token) is not int or token < 0 for token in tokens)):
                raise ValueError("native tokenizer returned invalid token identifiers")
            result.append({
                "case_id": case["case_id"],
                "prompt": case["prompt"],
                "native_tokens": tokens,
                "native_count": count,
                "local_tokens": case.get("local_tokens"),
                "max_tokens": case["max_tokens"],
            })
    return result


def _lcp(left: list[int], right: list[int]) -> int:
    return next((index for index, (a, b) in enumerate(zip(left, right)) if a != b),
                min(len(left), len(right)))


def _check_workload_vectors(workload: dict) -> dict:
    prefix = workload["shared_prefix_tokens"]
    prompt_tokens = workload["prompt_tokens"]
    granularity = workload["hash_granularity"]
    all_families = [*workload["pilot_families"], *workload["families"]]
    vectors = {}
    for family in all_families:
        prompts = family["prompts"]
        for role, case in prompts.items():
            tokens = case.get("native_tokens")
            if (not isinstance(tokens, list) or len(tokens) != prompt_tokens
                    or case.get("native_count") != prompt_tokens
                    or case.get("local_tokens") != tokens
                    or case.get("max_tokens") != 32):
                raise ValueError(f"native token parity failed for {family['family_id']} {role}")
            vectors[(family["family_id"], role)] = tokens
        if _lcp(prompts["A"]["native_tokens"], prompts["B"]["native_tokens"]) != prefix:
            raise ValueError(f"shared token prefix differs from {prefix} for {family['family_id']}")
        if _lcp(prompts["B"]["native_tokens"], prompts["Z"]["native_tokens"]) >= granularity:
            raise ValueError(f"neutral primer shares a native hash block for {family['family_id']}")
        if _lcp(prompts["A"]["native_tokens"], prompts["D"]["native_tokens"]) >= granularity:
            raise ValueError(f"diverging probe shares a native hash block for {family['family_id']}")
    for case in workload["warmup_cases"]:
        tokens = case.get("native_tokens")
        if (not isinstance(tokens, list) or len(tokens) != prompt_tokens
                or case.get("native_count") != prompt_tokens
                or case.get("local_tokens") != tokens or case.get("max_tokens") != 32):
            raise ValueError(f"native token parity failed for {case['case_id']}")
        vectors[(case["case_id"], "warmup")] = tokens
    entries = list(vectors.items())
    for index, (left_key, left) in enumerate(entries):
        for right_key, right in entries[index + 1:]:
            same_shared_pair = left_key[0] == right_key[0] and {left_key[1], right_key[1]} == {"A", "B"}
            if not same_shared_pair and _lcp(left, right) >= granularity:
                raise ValueError("unrelated prompts share a native hash block")
    return {
        "prompt_count": len(vectors),
        "prompt_tokens": prompt_tokens,
        "shared_prefix_tokens": prefix,
        "hash_granularity": granularity,
        "all_relationships_verified": True,
    }


def _parse_metrics(text: str) -> dict:
    wanted = set(METRIC_NAMES.values())
    result = {}
    for line in text.splitlines():
        match = re.fullmatch(
            r"([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^{}]*\})?\s+([^\s]+)(?:\s+[^\s]+)?",
            line.strip(),
        )
        if not match or match.group(1) not in wanted:
            continue
        labels, raw = match.group(2) or "{}", match.group(3)
        try:
            value = float(raw)
        except ValueError as error:
            raise ValueError("native cache metric is not numeric") from error
        if not math.isfinite(value) or value < 0:
            raise ValueError("native cache metric must be finite and nonnegative")
        key = (match.group(1), labels)
        if key in result:
            raise ValueError("native cache metric series is duplicated")
        result[key] = value
    names = {name for name, _ in result}
    if names != wanted or len(result) != len(wanted):
        raise ValueError("required local native cache counters are incomplete or ambiguous")
    labels = {label for _, label in result}
    if len(labels) != 1:
        raise ValueError("native cache counters have mismatched engine or model labels")
    label = next(iter(labels))
    if label == "{}" or "model_name=" not in label or "engine=" not in label:
        raise ValueError("native cache counters lack full engine and model labels")
    return {
        role: {"name": name, "labels": label, "value": result[(name, label)]}
        for role, name in METRIC_NAMES.items()
    }


async def read_prefix_counters(client: httpx.AsyncClient, metrics_url: str) -> dict:
    """Read one bounded set of exact local cache counters and labels."""
    data = bytearray()
    async with client.stream(
        "GET", metrics_url, timeout=2.0, headers={"Accept-Encoding": "identity"},
    ) as response:
        response.raise_for_status()
        if response.headers.get("content-encoding", "identity").lower() != "identity":
            raise ValueError("engine metrics must use identity encoding")
        async for chunk in response.aiter_bytes(chunk_size=16384):
            data.extend(chunk)
            if len(data) > MAX_METRICS_BYTES:
                raise ValueError("engine metrics exceed one mebibyte")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("engine metrics are not UTF-8") from error
    snapshot = _parse_metrics(text)
    snapshot["time_monotonic_s"] = time.monotonic()
    return snapshot


def _counter_values(snapshot: dict, role: str) -> tuple[str, str, float]:
    item = snapshot.get(role) if isinstance(snapshot, dict) else None
    if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
            or not isinstance(item.get("labels"), str)
            or type(item.get("value")) not in (int, float)
            or not math.isfinite(item["value"]) or item["value"] < 0):
        raise ValueError("native cache counter snapshot is invalid")
    return item["name"], item["labels"], item["value"]


def check_prefix_delta(
    before: dict, after: dict, prompt_tokens: int, condition: str,
    shared_prefix_tokens: int, resume_alignment: int,
) -> dict:
    """Check query coverage, hit treatment, counter continuity, and preemptions."""
    if condition not in ("primer", "warm", "cold", "divergence", "warmup"):
        raise ValueError("unknown prefix cache condition")
    deltas = {}
    for role in METRIC_NAMES:
        left = _counter_values(before, role)
        right = _counter_values(after, role)
        if left[:2] != right[:2]:
            raise ValueError("native cache counter identity changed")
        delta = right[2] - left[2]
        if not math.isfinite(delta) or delta < 0:
            raise ValueError("native cache counter reset or became invalid")
        deltas[role] = delta
    if deltas["queries"] != prompt_tokens:
        raise ValueError("native queried-token delta differs from the prompt length")
    if deltas["hits"] > prompt_tokens:
        raise ValueError("native cached-token delta exceeds the prompt length")
    if deltas["preemptions"] != 0:
        raise ValueError("native preemption counter changed during an isolated request")
    if condition in ("primer", "cold", "divergence", "warmup") and deltas["hits"] != 0:
        raise ValueError("cold or unrelated request reused prefix tokens")
    if condition == "warm":
        if deltas["hits"] < resume_alignment:
            raise ValueError("warm probe did not reuse one complete resume block")
        if deltas["hits"] > shared_prefix_tokens or deltas["hits"] % resume_alignment:
            raise ValueError("warm probe hits exceed or misalign with the shared prefix")
    return {
        "queries": deltas["queries"],
        "hits": deltas["hits"],
        "preemptions": deltas["preemptions"],
        "hit_fraction": deltas["hits"] / deltas["queries"] if deltas["queries"] else None,
        "prompt_work_proxy_tokens": prompt_tokens - deltas["hits"],
        "condition": condition,
    }


def _same_counter_values(left: dict, right: dict) -> bool:
    return all(_counter_values(left, role) == _counter_values(right, role)
               for role in METRIC_NAMES)


async def _settled_delta(
    client: httpx.AsyncClient, metrics_url: str, before: dict, prompt_tokens: int,
    deadline: float,
) -> dict:
    previous = None
    stop = min(deadline, time.monotonic() + 10.0)
    while time.monotonic() < stop:
        current = await read_prefix_counters(client, metrics_url)
        for role in METRIC_NAMES:
            if _counter_values(current, role)[:2] != _counter_values(before, role)[:2]:
                raise ValueError("native cache metric labels changed during the request")
            delta = _counter_values(current, role)[2] - _counter_values(before, role)[2]
            if not math.isfinite(delta) or delta < 0:
                raise ValueError("native cache counters reset during the request")
        query_delta = current["queries"]["value"] - before["queries"]["value"]
        if query_delta > prompt_tokens:
            raise ValueError("native cache query delta contains another request")
        if query_delta == prompt_tokens and previous is not None and _same_counter_values(current, previous):
            return current
        previous = current
        await asyncio.sleep(0.25)
    raise TimeoutError("native cache counters did not settle within ten seconds")


def _plain_case(case_id: str, prompt: dict) -> dict:
    return {
        "case_id": case_id,
        "prompt": prompt["prompt"],
        "max_tokens": 32,
        "priority": 1,
        "prefix_group": None,
    }


def _family_prompt(family: dict, role: str) -> dict:
    return _plain_case(f"{family['family_id']}-{role}", family["prompts"][role])


def _runner_config(service_config: str, output_dir: Path, case: dict, controls: dict) -> dict:
    return load_experiment_config({
        "service_config": service_config,
        "endpoint": "gateway",
        "mode": "closed_loop",
        "concurrency": 1,
        "duration_s": 600.0,
        "max_requests": 1,
        "request_timeout_s": controls["request_timeout_s"],
        "warmup_requests": 0,
        "sample_interval_s": controls["sample_interval_s"],
        "seed": 42,
        "output_dir": str(output_dir),
        "allow_software_thermal_slowdown": controls["allow_software_thermal_slowdown"],
        "thresholds": {
            "max_error_fraction": 1.0,
            "min_error_samples": 1,
            "max_gpu_memory_fraction": controls["max_gpu_memory_fraction"],
            "max_gpu_temperature_c": controls["max_gpu_temperature_c"],
        },
        "workload": {"cases": [case]},
    })


def _write_service_inputs(study: dict) -> Path:
    paths = study["inputs"]
    for name, expected_hash in paths["source_hashes"].items():
        source_copy = Path(paths[name]).resolve()
        if not source_copy.is_file() or _sha256(source_copy) != expected_hash:
            raise ValueError("frozen Idea 8 source snapshot changed")
    config_copy = Path(paths["config"])
    if not config_copy.is_file() or _sha256(config_copy) != paths["config_hash"]:
        raise ValueError("frozen Idea 8 study configuration changed")
    service_path = Path(paths["service"])
    engine_path = Path(paths["engine"])
    if (not service_path.is_file() or _sha256(service_path) != paths["service_hash"]
            or not engine_path.is_file() or _sha256(engine_path) != paths["engine_hash"]):
        raise ValueError("frozen engine or service configuration changed")
    service = load_service_config(service_path)
    if (service.runtime != "vllm" or service.model.get("logical_name") != "qwen3.5-0.8b"
            or service.model.get("max_model_len") != 4096
            or service.model.get("max_num_seqs") != 8
            or service.model.get("max_num_batched_tokens") != 2048
            or service.model.get("enable_chunked_prefill") is not True
            or service.model.get("enforce_eager") is not False
            or service.admission.max_in_flight != 8 or service.admission.max_queued != 8
            or service.admission.max_intake != 16
            or service.admission.max_tokens_in_flight != 32768
            or service.admission.max_queue_wait_s != 30.0
            or service.timeouts.total_budget_s != 60.0):
        raise ValueError("frozen service settings differ from the Idea 8 controls")
    return service_path


def _preflight(service) -> dict:
    conditions = _checked_hardware_conditions()
    if any(not _free_port(host, port) for host, port in _service_ports(service)):
        raise RuntimeError("an owned service port is already in use")
    if _gpu_compute_processes():
        raise RuntimeError("another GPU compute process owns the device")
    return conditions


def _checked_hardware_conditions() -> dict:
    conditions = _hardware_conditions(
        allow_software_thermal_slowdown=True, max_temperature_c=85.0)
    gpu = conditions["gpu"]
    if (conditions["power"].get("line_status") != "online"
            or type(gpu.get("temp_c")) not in (int, float)
            or gpu["temp_c"] >= 85
            or type(gpu.get("used_mib")) not in (int, float)
            or type(gpu.get("total_mib")) not in (int, float)
            or gpu["total_mib"] <= 0
            or gpu["used_mib"] / gpu["total_mib"] >= 0.92
            or not _safe_gpu_sample(
                gpu, strict_memory=True, allow_software_thermal_slowdown=True)):
        raise RuntimeError("GPU exceeds the Idea 8 safety limit")
    return conditions


async def _start_owned(study: dict, study_dir: Path, output_dir: Path):
    service_path = _write_service_inputs(study)
    service = load_service_config(service_path)
    before = _preflight(service)
    output_dir.mkdir(parents=True, exist_ok=True)
    env, cache_paths, preexisting = _cache_environment(Path(study["paths"]["cache"]))
    stress = load_stress_config({
        **load_stress_config("configs/stress_benchmark.yaml"),
        "service_config": str(service_path),
        "output_dir": str(output_dir),
    })
    processes = await start_services(
        stress, output_dir / "process-logs", service=service, env=env,
    )
    try:
        instance = await _wait_ready(service, processes, 900.0)
        identity = await _running_identity(service, 2.0, 65536)
        if identity["instance_id"] != instance or identity["engine_pid"] != processes["engine"].pid:
            raise RuntimeError("started service identity differs from its owned process")
        scheduler = read_vllm_scheduler_settings(identity["engine_pid"])
        expected = {
            "max_num_seqs": 8,
            "max_num_batched_tokens": 2048,
            "enable_chunked_prefill": True,
        }
        if scheduler != expected:
            raise RuntimeError("live scheduler settings differ from frozen Idea 8 values")
        return service, processes, {
            "identity": identity,
            "scheduler": scheduler,
            "preflight": before,
            "cache_paths": cache_paths,
            "cache_directories_preexisting": preexisting,
        }
    except BaseException:
        await stop_services(processes)
        raise


async def _run_one(
    service_path: Path, service, identity: dict, case: dict, output_root: Path,
    controls: dict, condition: str, shared_prefix_tokens: int, support: dict,
    deadline: float,
) -> dict:
    if time.monotonic() >= deadline:
        raise TimeoutError("prefix leg exceeded its collection deadline")
    hardware_before = _checked_hardware_conditions()
    current = await _running_identity(service, 2.0, 65536)
    if any(current.get(key) != identity.get(key)
           for key in ("gateway_pid", "engine_pid", "instance_id")):
        raise RuntimeError("service identity changed before a prefix request")
    engine_root = service.base_url.rstrip("/").removesuffix("/v1")
    async with httpx.AsyncClient(trust_env=False) as client:
        before = await read_prefix_counters(client, engine_root + "/metrics")
    run_config = _runner_config(str(service_path), output_root, case, controls)
    run_path = await asyncio.wait_for(
        run_experiment(run_config),
        timeout=max(0.1, deadline - time.monotonic()),
    )
    after_identity = await _running_identity(service, 2.0, 65536)
    if any(after_identity.get(key) != identity.get(key)
           for key in ("gateway_pid", "engine_pid", "instance_id")):
        raise RuntimeError("service identity changed during a prefix request")
    async with httpx.AsyncClient(trust_env=False) as client:
        after = await _settled_delta(
            client, engine_root + "/metrics", before, support["prompt_tokens"], deadline,
        )
    delta = check_prefix_delta(
        before, after, support["prompt_tokens"], condition,
        shared_prefix_tokens, support["resume_alignment"],
    )
    manifest = read_json(run_path / "manifest.json")
    rows = _read_rows(run_path / "requests.jsonl")
    if (len(rows) != 1 or rows[0].get("warmup") is not False
            or rows[0].get("case_id") != case["case_id"]
            or rows[0].get("outcome") != "completed"
            or rows[0].get("prompt_tokens") != support["prompt_tokens"]
            or rows[0].get("admission_prompt_tokens") != support["prompt_tokens"]
            or rows[0].get("requested_output_tokens") != 32
            or type(rows[0].get("completion_tokens")) is not int
            or rows[0].get("response_completed") is not True
            or rows[0].get("queue_wait_ms") not in (0, 0.0)
            or manifest.get("run_status") != "completed"):
        raise ValueError("raw prefix request failed prompt, usage, delivery, or queue checks")
    summary = summarize_run(run_path, [case])
    counter_path = run_path / "prefix-counters.json"
    _atomic_json(counter_path, {"before": before, "after": after, "delta": delta})
    return {
        "case_id": case["case_id"],
        "run_dir": str(run_path),
        "raw_summary": summary,
        "raw_record": rows[0],
        "counter_path": str(counter_path),
        "counter_hash": _sha256(counter_path),
        "counter_before": before,
        "counter_after": after,
        "counter_delta": delta,
        "hardware_before": hardware_before,
        "hardware_after": _checked_hardware_conditions(),
    }



def _all_token_cases(workload: dict) -> list[dict]:
    cases = list(workload["warmup_cases"])
    for family in [*workload["pilot_families"], *workload["families"]]:
        cases.extend({
            "case_id": f"{family['family_id']}-{role}",
            **prompt,
        } for role, prompt in family["prompts"].items())
    return cases


def _attach_native_tokens(workload: dict, rows: list[dict]) -> dict:
    by_id = {row["case_id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError("native tokenization returned duplicate case identifiers")
    required = {case["case_id"] for case in _all_token_cases(workload)}
    if set(by_id) != required:
        raise ValueError("native tokenization coverage differs from the frozen workload")
    result = json.loads(json.dumps(workload))
    for family in [*result["pilot_families"], *result["families"]]:
        for role, item in family["prompts"].items():
            native = by_id[f"{family['family_id']}-{role}"]
            item.update(native_tokens=native["native_tokens"], native_count=native["native_count"])
    for item in result["warmup_cases"]:
        native = by_id[item["case_id"]]
        item.update(native_tokens=native["native_tokens"], native_count=native["native_count"])
    _check_workload_vectors(result)
    return result


def _native_support_for_leg(support: dict, engine_log: Path) -> dict:
    package_root = Path(support["resolved_settings"]["package_root"]).resolve()
    source_hashes = {}
    for name in support["native_source_hashes"]:
        path = package_root / name
        if not path.is_file():
            raise RuntimeError(f"pinned cache source is missing: {name}")
        source_hashes[name] = _sha256(path)
    if source_hashes != support["native_source_hashes"]:
        raise RuntimeError("pinned vLLM cache source changed after support inspection")
    text = engine_log.read_text(encoding="utf-8", errors="replace")
    current = _parse_support_log(text, support["resolved_settings"], source_hashes)
    for name in (
        "cache_enabled", "mamba_cache_mode", "group_sizes", "resume_alignment",
        "hash_granularity", "shared_prefix_tokens", "prompt_tokens",
    ):
        if current.get(name) != support.get(name):
            raise RuntimeError("live cache support differs from the frozen support probe")
    return current


async def run_prefix_leg(
    study: dict, study_dir: Path, condition: str, output_dir: Path,
    families: list[dict], workload: dict, support: dict, pilot: bool = False,
    tokenize: bool = False,
) -> tuple[dict, dict | None]:
    """Own one fresh service and measure warmups plus isolated primer/probe pairs."""
    if condition not in CONDITIONS or type(pilot) is not bool or type(tokenize) is not bool:
        raise ValueError("prefix leg condition or mode is invalid")
    controls = study["controls"]
    deadline = time.monotonic() + controls["leg_timeout_s"]
    service_path = _write_service_inputs(study)
    stage = {
        "schema_version": 1,
        "condition": condition,
        "pilot": pilot,
        "status": "running",
        "prompt_tokens": support["prompt_tokens"],
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "support_hash": hash_config(support),
        "workload_hash": None if tokenize else _sha256(Path(study["paths"]["workload"])),
        "requests": [],
        "failure": None,
        "cleanup": {"status": "pending"},
    }
    output_dir.mkdir(parents=True, exist_ok=False)
    _atomic_json(output_dir / "leg.json", stage)
    processes = {}
    stop_sampler = asyncio.Event()
    sampler_task = None
    try:
        service, processes, opened = await _start_owned(study, study_dir, output_dir)
        identity = opened["identity"]
        engine_log = output_dir / "process-logs" / "engine.log"
        _native_support_for_leg(support, engine_log)
        sampler_task = asyncio.create_task(sample_admission(
            f"http://{service.host}:{service.port}", identity["gateway_pid"], stop_sampler,
            output_dir / "admission.jsonl", interval_s=1.0, power_interval_s=10.0,
            timeout_s=2.0, maximum_bytes=65536,
        ))
        stage.update(
            identity=identity,
            scheduler_settings=opened["scheduler"],
            preflight=opened["preflight"],
            cache_paths=opened["cache_paths"],
            cache_directories_preexisting=opened["cache_directories_preexisting"],
        )
        native_workload = None
        if tokenize:
            native_rows = await asyncio.wait_for(
                tokenize_prefix_cases(service, _all_token_cases(workload)),
                timeout=max(0.1, deadline - time.monotonic()),
            )
            native_workload = _attach_native_tokens(workload, native_rows)
            _atomic_json(Path(study["paths"]["workload"]), native_workload)
            study["workload_hash"] = _sha256(Path(study["paths"]["workload"]))
            stage["workload_hash"] = study["workload_hash"]
            families = native_workload["pilot_families"]
            workload = native_workload
        _atomic_json(output_dir / "leg.json", stage)
        for warmup in workload["warmup_cases"]:
            case = _plain_case(warmup["case_id"], warmup)
            result = await _run_one(
                service_path, service, identity, case, output_dir / "runs",
                controls, "warmup", 0, support, deadline,
            )
            stage["requests"].append({"role": "warmup", **result})
            _atomic_json(output_dir / "leg.json", stage)
        for family in families:
            primer_role, probe_role = (
                ("Z", "B") if condition == "cold"
                else (("A", "B") if condition == "warm" else ("A", "D"))
            )
            primer_case = _family_prompt(family, primer_role)
            probe_case = _family_prompt(family, probe_role)
            primer = await _run_one(
                service_path, service, identity, primer_case, output_dir / "runs",
                controls, "primer", support["shared_prefix_tokens"], support, deadline,
            )
            stage["requests"].append({
                "role": "primer", "family_id": family["family_id"], **primer,
            })
            _atomic_json(output_dir / "leg.json", stage)
            probe = await _run_one(
                service_path, service, identity, probe_case, output_dir / "runs",
                controls, condition,
                support["shared_prefix_tokens"] if condition == "warm" else 0,
                support, deadline,
            )
            stage["requests"].append({
                "role": "probe", "family_id": family["family_id"], **probe,
            })
            _atomic_json(output_dir / "leg.json", stage)
        stop_sampler.set()
        sample = await asyncio.wait_for(sampler_task, timeout=15.0)
        if sample.get("stop_reason") is not None or sample.get("errors"):
            raise RuntimeError("admission or power sampler reported a collection failure")
        stage["admission"] = sample
        stage["conditions_after"] = _checked_hardware_conditions()
        stage["finished_utc"] = datetime.now(timezone.utc).isoformat()
        stage["status"] = "completed"
        _atomic_json(output_dir / "leg.json", stage)
        return stage, native_workload
    except BaseException as error:
        stage["status"] = "failed"
        stage["failure"] = f"{type(error).__name__}: {error}"[:1000]
        stage["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(output_dir / "leg.json", stage)
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"prefix leg failed; evidence saved at {output_dir}") from error
    finally:
        stop_sampler.set()
        if sampler_task is not None and not sampler_task.done():
            sampler_task.cancel()
        if sampler_task is not None:
            with suppress(BaseException):
                await sampler_task
        if processes:
            await stop_services(processes)
        stage["cleanup"] = {
            "status": "completed",
            "owned_processes": {
                name: {"pid": process.pid, "returncode": process.returncode}
                for name, process in processes.items()
            },
        }
        _atomic_json(output_dir / "leg.json", stage)


def _stage_order() -> list[dict]:
    stages = [{"stage_id": "control-aa", "kind": "aa", "conditions": ["cold", "cold"]}]
    for index, order in enumerate(TRIPLET_ORDERS, 1):
        stages.append({
            "stage_id": f"triplet-{index:02d}",
            "kind": "triplet",
            "conditions": list(order),
        })
    stages.append({"stage_id": "regression", "kind": "regression", "conditions": []})
    return stages


async def prepare_prefix_study(
    source: str | Path | dict = "Ideas/phase2/configs/idea-8-prefix-study.yaml",
    output_root: str | Path = ARTIFACT_ROOT,
) -> Path:
    """Freeze inputs and run bounded support and pilot stages when the prior gate clears."""
    config = load_prefix_study(source)
    target_root = _resolve(output_root)
    if not _inside(target_root, ARTIFACT_ROOT.resolve()):
        raise ValueError("prefix artifacts must remain below Ideas/phase2/artifacts")
    target_root.mkdir(parents=True, exist_ok=True)
    study_dir = target_root / (
        f"idea-8-prefix-{datetime.now(timezone.utc):%Y%m%d}-{uuid.uuid4().hex[:12]}"
    )
    study_dir.mkdir(exist_ok=False)
    input_paths = _write_inputs(study_dir, config)
    cache_dir = study_dir / "cache"
    cache_dir.mkdir()
    paths = {
        "study": str(study_dir / "study.json"),
        "support": str(study_dir / "support"),
        "pilot": str(study_dir / "pilot"),
        "cache": str(cache_dir),
        "workload": str(study_dir / "inputs" / "workload.json"),
        "comparison": str(study_dir / "comparison.json"),
    }
    Path(paths["support"]).mkdir()
    Path(paths["pilot"]).mkdir()
    study = {
        "schema_version": 1,
        "study_id": study_dir.name,
        "status": "blocked" if config["prior_gate_status"] == "pending" else "preparing",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prior_gate": {
            "status": config["prior_gate_status"],
            "evidence": config["prior_gate_evidence"],
        },
        "controls": config["controls"],
        "inputs": input_paths,
        "input_hash": hash_config(input_paths),
        "paths": paths,
        "support": None,
        "workload_hash": None,
        "stages": _stage_order(),
        "completed_stages": [],
        "attempts": [],
        "failure": None,
    }
    _atomic_json(Path(paths["study"]), study)
    if config["prior_gate_status"] == "pending":
        study["failure"] = "Idea 7 live gates or an explicit scope decision remain pending."
        _atomic_json(Path(paths["study"]), study)
        _write_report(study_dir, study)
        return study_dir
    try:
        engine = _read_yaml(Path(input_paths["engine"]))
        service = load_service_config(Path(input_paths["service"]))
        startup_dir = Path(paths["support"]) / "startup"
        startup_result = await measure_startup(
            input_paths["service"], startup_dir, cache_dir, timeout_s=900.0,
            max_temperature_c=85.0, allow_software_thermal_slowdown=True,
        )
        startup = read_json(Path(startup_result["startup_json"]))
        support = inspect_prefix_support(
            engine, startup, ROOT / ".venv" / "bin" / "python",
        )
        study["support"] = support
        _atomic_json(Path(paths["study"]), study)
        source_data = _read_yaml(Path(input_paths["source_suite"]))
        config["_source_cases"] = {
            item["case_id"]: item for item in source_data["cases"] if isinstance(item, dict)
        }
        tokenizer = _load_local_tokenizer(service.model["model_path"])
        candidate = prepare_prefix_workload(config, support, tokenizer)
        cold_stage, frozen = await run_prefix_leg(
            study, study_dir, "cold", Path(paths["pilot"]) / "cold",
            candidate["pilot_families"], candidate, support, pilot=True, tokenize=True,
        )
        if cold_stage.get("status") != "completed" or frozen is None:
            raise RuntimeError("cold pilot did not freeze the native token workload")
        study["workload_hash"] = _sha256(Path(paths["workload"]))
        study["token_relationships"] = _check_workload_vectors(frozen)
        _atomic_json(Path(paths["study"]), study)
        for condition in ("warm", "divergence"):
            await run_prefix_leg(
                study, study_dir, condition, Path(paths["pilot"]) / condition,
                frozen["pilot_families"], frozen, support, pilot=True,
            )
        study["status"] = "prepared"
        study["pilot_status"] = "passed"
        study["prepared_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(Path(paths["study"]), study)
        _write_report(study_dir, study)
        return study_dir
    except BaseException as error:
        study["status"] = "failed"
        study["failure"] = f"{type(error).__name__}: {error}"[:1000]
        study["failed_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(Path(paths["study"]), study)
        _write_report(study_dir, study)
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"prefix study preparation failed; evidence saved at {study_dir}") from error



def _check_owned_cleanup(leg: dict) -> dict:
    identity = leg.get("identity")
    owned = leg.get("cleanup", {}).get("owned_processes")
    if (not isinstance(identity, dict) or not isinstance(owned, dict)
            or set(owned) != {"engine", "gateway"}
            or type(identity.get("engine_pid")) is not int
            or identity["engine_pid"] <= 0
            or type(identity.get("gateway_pid")) is not int
            or identity["gateway_pid"] <= 0
            or not isinstance(identity.get("instance_id"), str)
            or not identity["instance_id"]):
        raise ValueError("prefix leg process identity or cleanup evidence is incomplete")
    for name in ("engine", "gateway"):
        process = owned[name]
        if (not isinstance(process, dict)
                or process.get("pid") != identity[f"{name}_pid"]
                or type(process.get("returncode")) is not int):
            raise ValueError("prefix leg cleanup does not match its owned process identity")
    return identity


def _check_leg_samples(leg_dir: Path, run_dir: Path, identity: dict, support: dict) -> dict:
    """Check raw GPU samples and leg-wide admission and power records."""
    gpu_samples = _read_rows(run_dir / "samples.jsonl")
    if (not gpu_samples or any(
            not _safe_gpu_sample(
                sample, strict_memory=True, allow_software_thermal_slowdown=True)
            or sample["temp_c"] >= 85 for sample in gpu_samples)):
        raise ValueError("raw prefix GPU samples are missing or unsafe")
    admission_path = (leg_dir / "admission.jsonl").resolve()
    if not _inside(admission_path, leg_dir) or not admission_path.is_file():
        raise ValueError("prefix admission samples are missing or outside the leg")
    admission_rows = _read_rows(admission_path)
    power_rows = 0
    for sample in admission_rows:
        health = sample.get("health")
        admission = health.get("admission") if isinstance(health, dict) else None
        if (sample.get("error") is not None or sample.get("critical") is not None
                or not isinstance(health, dict) or health.get("ok") is not True
                or health.get("process_id") != identity["gateway_pid"]
                or health.get("abort_pending") != 0
                or not isinstance(admission, dict)
                or any(type(admission.get(key)) is not int or admission[key] < 0
                       for key in ("in_flight", "queued", "reserved_tokens_in_flight"))
                or admission["in_flight"] > 1 or admission["queued"] != 0
                or admission["reserved_tokens_in_flight"] > support["prompt_tokens"] + 32):
            raise ValueError("prefix admission samples are missing, unsafe, or identity-mismatched")
        power = sample.get("power")
        if power is not None:
            if not isinstance(power, dict) or power.get("line_status") != "online":
                raise ValueError("prefix power samples do not prove online power")
            power_rows += 1
    if len(admission_rows) < 2 or power_rows < 2:
        raise ValueError("prefix admission and power sample coverage is incomplete")
    return {
        "gpu_samples": len(gpu_samples),
        "admission_samples": len(admission_rows),
        "power_samples": power_rows,
    }


def check_prefix_leg(leg_dir: str | Path, study_root: str | Path) -> dict:
    """Rebuild one leg from contained raw runs and exact cache deltas."""
    root = Path(study_root).resolve()
    directory = Path(leg_dir).resolve()
    if not _inside(directory, root) or not directory.is_dir():
        raise ValueError("prefix leg must remain inside the study")
    leg_path = (directory / "leg.json").resolve()
    study_path = (root / "study.json").resolve()
    if (not _inside(leg_path, root) or not leg_path.is_file()
            or not _inside(study_path, root) or not study_path.is_file()):
        raise ValueError("prefix leg or study manifest must remain inside the study")
    leg = read_json(leg_path)
    if (leg.get("status") != "completed" or not isinstance(leg.get("requests"), list)
            or leg.get("cleanup", {}).get("status") != "completed"):
        raise ValueError("prefix leg is incomplete")
    identity = _check_owned_cleanup(leg)
    study = read_json(study_path)
    support = study.get("support")
    if not isinstance(support, dict):
        raise ValueError("native cache support is missing")
    if leg.get("support_hash") != hash_config(support):
        raise ValueError("prefix leg native support differs from its frozen identity")
    inputs = study.get("inputs", {})
    for name, expected_hash in inputs.get("source_hashes", {}).items():
        source_path = Path(inputs.get(name, "")).resolve()
        if (not _inside(source_path, root) or not source_path.is_file()
                or _sha256(source_path) != expected_hash):
            raise ValueError("frozen prefix source snapshot changed")
    for name, hash_name in (("config", "config_hash"), ("engine", "engine_hash"),
                            ("service", "service_hash")):
        frozen_path = Path(inputs.get(name, "")).resolve()
        if (not _inside(frozen_path, root) or not frozen_path.is_file()
                or _sha256(frozen_path) != inputs.get(hash_name)):
            raise ValueError("frozen prefix configuration changed")
    requests = leg["requests"]
    workload_path = Path(study["paths"]["workload"]).resolve()
    if not _inside(workload_path, root) or not workload_path.is_file():
        raise ValueError("frozen token workload must remain inside the study")
    workload = read_json(workload_path)
    if _sha256(workload_path) != study.get("workload_hash"):
        raise ValueError("frozen token workload changed")
    _check_workload_vectors(workload)
    if workload.get("support_hash") != hash_config(support):
        raise ValueError("frozen token workload uses different native cache support")
    expected_families = workload["pilot_families"] if leg.get("pilot") else workload["families"]
    engine_log = (directory / "process-logs" / "engine.log").resolve()
    if (not _inside(engine_log, root) or not engine_log.is_file()
            or f"pid={identity['engine_pid']}" not in engine_log.read_text(
                encoding="utf-8", errors="replace")):
        raise ValueError("prefix engine log does not match its owned process identity")
    _native_support_for_leg(support, engine_log)
    if (leg.get("prompt_tokens") != support["prompt_tokens"]
            or leg.get("scheduler_settings") != {
                "max_num_seqs": 8,
                "max_num_batched_tokens": 2048,
                "enable_chunked_prefill": True,
            }):
        raise ValueError("prefix leg settings differ from the frozen support")
    expected_order = []
    for index in range(study["controls"]["warmup_requests"]):
        expected_order.append(("warmup", f"warmup-{index + 1:02d}", None))
    for family in expected_families:
        primer, probe = (
            ("Z", "B") if leg["condition"] == "cold"
            else (("A", "B") if leg["condition"] == "warm" else ("A", "D"))
        )
        expected_order.extend((
            ("primer", f"{family['family_id']}-{primer}", family["family_id"]),
            ("probe", f"{family['family_id']}-{probe}", family["family_id"]),
        ))
    if len(requests) != len(expected_order):
        raise ValueError("prefix leg request count differs from its frozen sequence")
    for item, (role, case_id, family_id) in zip(requests, expected_order):
        if (item.get("role") != role or item.get("case_id") != case_id
                or item.get("family_id") != family_id):
            raise ValueError("prefix leg request order differs from the frozen sequence")
        run_dir = Path(item.get("run_dir", "")).resolve()
        if not _inside(run_dir, root) or not run_dir.is_dir():
            raise ValueError("raw prefix run must remain inside the study")
        for name in ("manifest.json", "requests.jsonl", "summary.json", "samples.jsonl"):
            path = run_dir / name
            if not _inside(path.resolve(), root) or not path.is_file():
                raise ValueError("raw prefix files must remain inside the study")
        manifest = read_json(run_dir / "manifest.json")
        raw_summary = read_json(run_dir / "summary.json")
        rows = _read_rows(run_dir / "requests.jsonl")
        runner_config = manifest.get("config", {})
        runner_thresholds = runner_config.get("thresholds")
        if role == "warmup":
            prompt_data = next(case for case in workload["warmup_cases"] if case["case_id"] == case_id)
        else:
            family = next(family for family in expected_families if family["family_id"] == family_id)
            prompt_role = case_id.rsplit("-", 1)[1]
            prompt_data = family["prompts"][prompt_role]
        expected_case = _plain_case(case_id, prompt_data)
        if (manifest.get("run_status") != "completed" or len(rows) != 1
                or manifest.get("run_id") != rows[0].get("run_id")
                or manifest.get("endpoint") != "gateway"
                or manifest.get("mode") != "closed_loop"
                or manifest.get("config", {}).get("concurrency") != 1
                or rows[0] != item.get("raw_record")
                or manifest.get("config", {}).get("warmup_requests") != 0
                or manifest.get("config", {}).get("max_requests") != 1
                or runner_config.get("allow_software_thermal_slowdown") is not True
                or not isinstance(runner_thresholds, dict)
                or runner_thresholds.get("max_gpu_temperature_c") != 85.0
                or manifest.get("workload") != [expected_case]
                or manifest.get("workload_hash") != hash_config({"cases": [expected_case]})):
            raise ValueError("raw prefix record differs from its frozen request")
        if raw_summary.get("scheduled_count") != 1 or raw_summary.get("stop_reason") is not None:
            raise ValueError("raw prefix summary does not prove one clean request")
        _check_leg_samples(directory, run_dir, identity, support)
        counter_path = Path(item.get("counter_path", "")).resolve()
        if (not _inside(counter_path, root) or not counter_path.is_file()
                or _sha256(counter_path) != item.get("counter_hash")):
            raise ValueError("saved native counter evidence changed")
        counters = read_json(counter_path)
        condition = (
            "warmup" if role == "warmup" else
            "primer" if role == "primer" else leg["condition"]
        )
        delta = check_prefix_delta(
            counters.get("before"), counters.get("after"), support["prompt_tokens"],
            condition,
            support["shared_prefix_tokens"] if condition == "warm" else 0,
            support["resume_alignment"],
        )
        if (delta != item.get("counter_delta")
                or counters.get("before") != item.get("counter_before")
                or counters.get("after") != item.get("counter_after")
                or rows[0].get("prompt_tokens") != support["prompt_tokens"]):
            raise ValueError("saved counter arithmetic or native prompt count is invalid")
        if (rows[0].get("outcome") != "completed"
                or rows[0].get("response_completed") is not True
                or rows[0].get("requested_output_tokens") != 32
                or type(rows[0].get("completion_tokens")) is not int
                or not 0 <= rows[0]["completion_tokens"] <= 32
                or rows[0].get("queue_wait_ms") not in (0, 0.0)):
            raise ValueError("raw prefix usage, delivery, or queue evidence is invalid")
        for field in ("first_output_ms", "total_ms"):
            value = rows[0].get(field)
            if (type(value) not in (int, float) or not math.isfinite(value)
                    or value < 0 or (field == "total_ms" and value == 0)):
                raise ValueError("raw prefix timing evidence is invalid")
        for boundary in (item.get("hardware_before"), item.get("hardware_after")):
            gpu = boundary.get("gpu") if isinstance(boundary, dict) else None
            if (not isinstance(boundary, dict)
                    or not isinstance(boundary.get("power"), dict)
                    or boundary["power"].get("line_status") != "online"
                    or not _safe_gpu_sample(
                        gpu, strict_memory=True, allow_software_thermal_slowdown=True)
                    or gpu["temp_c"] >= 85):
                raise ValueError("saved request hardware boundary is unsafe or incomplete")
    return {"status": "valid", "requests": len(requests), "directory": str(directory)}


async def _run_stage(study: dict, study_dir: Path, stage: dict, attempt_dir: Path) -> dict:
    workload = read_json(Path(study["paths"]["workload"]))
    _check_workload_vectors(workload)
    support = study.get("support")
    if not isinstance(support, dict):
        raise ValueError("verified native cache support is missing")
    attempt_dir.mkdir(parents=True, exist_ok=False)
    result = {
        "stage_id": stage["stage_id"],
        "kind": stage["kind"],
        "attempt_dir": str(attempt_dir),
        "conditions": [],
        "status": "running",
    }
    _atomic_json(attempt_dir / "stage.json", result)
    try:
        if stage["kind"] == "regression":
            service_path = _write_service_inputs(study)
            service_output = attempt_dir / "service"
            service, processes, opened = await _start_owned(study, study_dir, service_output)
            stop = asyncio.Event()
            sampler = asyncio.create_task(sample_admission(
                f"http://{service.host}:{service.port}", opened["identity"]["gateway_pid"], stop,
                attempt_dir / "admission.jsonl", interval_s=1.0, power_interval_s=10.0,
                timeout_s=2.0, maximum_bytes=65536,
            ))
            try:
                suite_dir = await asyncio.wait_for(run_suite(
                    "configs/idea_benchmark.yaml",
                    label="idea8-regression",
                    service_config=str(service_path),
                    output_dir=str(attempt_dir / "suite"),
                    repeats=1,
                ), timeout=600.0)
                result["regression_suite"] = str(suite_dir)
                result["identity"] = opened["identity"]
                stop.set()
                sample = await sampler
                if sample.get("stop_reason") is not None or sample.get("errors"):
                    raise RuntimeError("regression sampler reported a collection failure")
                result["admission"] = sample
            finally:
                stop.set()
                if not sampler.done():
                    sampler.cancel()
                with suppress(BaseException):
                    await sampler
                await stop_services(processes)
        else:
            baseline_temp = study.get("previous_leg_temperature_c")
            for index, condition in enumerate(stage["conditions"], 1):
                if baseline_temp is not None:
                    observed = _checked_hardware_conditions()["gpu"].get("temp_c")
                    if (type(observed) not in (int, float)
                            or abs(observed - baseline_temp) > 3.0):
                        raise RuntimeError("idle GPU temperature differs from the prior leg by over three degrees")
                leg_dir = attempt_dir / f"{index:02d}-{condition}"
                leg, _ = await run_prefix_leg(
                    study, study_dir, condition, leg_dir,
                    workload["families"], workload, support,
                )
                result["conditions"].append({
                    "condition": condition,
                    "directory": str(leg_dir),
                })
                baseline_temp = leg.get("conditions_after", {}).get("gpu", {}).get("temp_c")
                study["previous_leg_temperature_c"] = baseline_temp
                _atomic_json(Path(study["paths"]["study"]), study)
        result["status"] = "completed"
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(attempt_dir / "stage.json", result)
        return result
    except BaseException as error:
        result["status"] = "failed"
        result["failure"] = f"{type(error).__name__}: {error}"[:1000]
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _atomic_json(attempt_dir / "stage.json", result)
        if not isinstance(error, Exception):
            raise
        raise


async def collect_next_leg(study_dir: str | Path) -> dict:
    """Collect only the next saved A/A pair, triplet, or regression stage."""
    root = Path(study_dir).resolve()
    if not _inside(root, ARTIFACT_ROOT.resolve()) or not root.is_dir():
        raise ValueError("prefix study must remain inside Ideas/phase2/artifacts")
    with _campaign_lock(root):
        study_path = root / "study.json"
        study = read_json(study_path)
        if study.get("status") != "prepared":
            raise RuntimeError("prefix study is not prepared for collection")
        if study.get("prior_gate", {}).get("status") == "pending":
            raise RuntimeError("Idea 7 gate is pending")
        completed = set(study.get("completed_stages", []))
        stage = next((item for item in study["stages"] if item["stage_id"] not in completed), None)
        if stage is None:
            return {"status": "complete", "study_dir": str(root)}
        attempt_number = 1 + sum(
            item.get("stage_id") == stage["stage_id"] for item in study["attempts"]
        )
        attempt_dir = (
            root / "collection" / stage["stage_id"]
            / f"attempt-{attempt_number:02d}-{uuid.uuid4().hex[:8]}"
        )
        attempt_dir.parent.mkdir(parents=True, exist_ok=True)
        attempt = {
            "stage_id": stage["stage_id"],
            "attempt_dir": str(attempt_dir),
            "status": "running",
            "started_utc": datetime.now(timezone.utc).isoformat(),
        }
        study["attempts"].append(attempt)
        _atomic_json(study_path, study)
        try:
            result = await _run_stage(study, root, stage, attempt_dir)
            attempt.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat())
            attempt["result"] = result
            study["completed_stages"].append(stage["stage_id"])
            _atomic_json(study_path, study)
            return result
        except BaseException as error:
            attempt.update(
                status="failed",
                failure=f"{type(error).__name__}: {error}"[:1000],
                finished_utc=datetime.now(timezone.utc).isoformat(),
            )
            _atomic_json(study_path, study)
            raise


def _relative_change(reference: float | None, candidate: float | None) -> float | None:
    if (type(reference) not in (int, float) or type(candidate) not in (int, float)
            or not math.isfinite(reference) or not math.isfinite(candidate) or reference == 0):
        return None
    return (candidate / reference - 1.0) * 100.0


def _change_summary(values: list[float | None]) -> dict:
    known = [value for value in values if type(value) in (int, float) and math.isfinite(value)]
    return {
        "paired_changes_percent": values,
        "known_pairs": len(known),
        "median_percent": statistics.median(known) if known else None,
        "min_percent": min(known) if known else None,
        "max_percent": max(known) if known else None,
    }


def _summarize_leg(leg_dir: Path, expected_families: list[dict], condition: str) -> dict:
    leg = read_json(leg_dir / "leg.json")
    if leg.get("status") != "completed" or leg.get("condition") != condition:
        raise ValueError("prefix leg is incomplete or has the wrong condition")
    expected_ids = {family["family_id"] for family in expected_families}
    requests = leg.get("requests")
    if not isinstance(requests, list):
        raise ValueError("prefix leg request evidence is missing")
    probes = [item for item in requests if item.get("role") == "probe"]
    primers = [item for item in requests if item.get("role") == "primer"]
    if ({item.get("family_id") for item in probes} != expected_ids
            or len(probes) != len(expected_ids)
            or {item.get("family_id") for item in primers} != expected_ids
            or len(primers) != len(expected_ids)):
        raise ValueError("prefix leg family coverage differs from the frozen workload")
    valid_first = [
        item["raw_record"]["first_output_ms"] for item in probes
        if type(item["raw_record"].get("first_output_ms")) in (int, float)
        and math.isfinite(item["raw_record"]["first_output_ms"])
    ]
    valid_total = [
        item["raw_record"]["total_ms"] for item in probes
        if type(item["raw_record"].get("total_ms")) in (int, float)
        and math.isfinite(item["raw_record"]["total_ms"])
    ]
    output_tokens = [item["raw_record"].get("completion_tokens") for item in probes]
    durations = [item["raw_record"].get("total_ms") for item in probes]
    gpu_samples = [sample for item in requests
                   for sample in _read_rows(Path(item["run_dir"]) / "samples.jsonl")]
    known = all(type(value) is int and value >= 0 for value in output_tokens)
    rate = (
        sum(output_tokens) / (sum(durations) / 1000)
        if known and durations and all(type(value) in (int, float) and value > 0 for value in durations)
        else None
    )
    return {
        "directory": str(leg_dir),
        "condition": condition,
        "probe_first_output_ms": latency_summary(valid_first, (50, 90)),
        "probe_total_ms": latency_summary(valid_total, (50, 90)),
        "probe_output_tokens": sum(output_tokens) if known else None,
        "probe_output_rate_tokens_per_s": rate,
        "probe_hit_tokens": sum(item["counter_delta"]["hits"] for item in probes),
        "probe_query_tokens": sum(item["counter_delta"]["queries"] for item in probes),
        "probe_hit_fraction": (
            sum(item["counter_delta"]["hits"] for item in probes)
            / sum(item["counter_delta"]["queries"] for item in probes)
            if sum(item["counter_delta"]["queries"] for item in probes) else None
        ),
        "gpu_sample_count": len(gpu_samples),
        "software_thermal_slowdown_samples": sum(
            sample.get("software_thermal_slowdown") is True for sample in gpu_samples),
        "software_power_cap_samples": sum(
            sample.get("software_power_cap") is True for sample in gpu_samples),
        "hardware_thermal_slowdown_samples": sum(
            sample.get("hardware_thermal_slowdown") is True for sample in gpu_samples),
        "primer_first_output_ms": latency_summary(
            (item["raw_record"].get("first_output_ms") for item in primers), (50, 90)),
        "primer_total_ms": latency_summary(
            (item["raw_record"].get("total_ms") for item in primers), (50, 90)),
        "primer_output_tokens": (
            sum(item["raw_record"]["completion_tokens"] for item in primers)
            if all(type(item["raw_record"].get("completion_tokens")) is int for item in primers)
            else None
        ),
        "families": {
            item["family_id"]: {
                "probe_first_output_ms": item["raw_record"].get("first_output_ms"),
                "probe_total_ms": item["raw_record"].get("total_ms"),
                "probe_hit_tokens": item["counter_delta"]["hits"],
                "probe_query_tokens": item["counter_delta"]["queries"],
                "primer_first_output_ms": next(
                    primer["raw_record"].get("first_output_ms") for primer in primers
                    if primer["family_id"] == item["family_id"]),
            }
            for item in probes
        },
    }


def compare_prefix_study(study_dir: str | Path) -> dict:
    """Rebuild complete A/A and triplet comparisons from saved raw evidence."""
    root = Path(study_dir).resolve()
    if not _inside(root, ARTIFACT_ROOT.resolve()) or not root.is_dir():
        raise ValueError("prefix study must remain inside Ideas/phase2/artifacts")
    study_path = root / "study.json"
    study = read_json(study_path)
    workload_path = Path(study["paths"]["workload"]).resolve()
    if (not _inside(workload_path, root) or not workload_path.is_file()
            or _sha256(workload_path) != study.get("workload_hash")):
        raise ValueError("frozen native workload changed")
    workload = read_json(workload_path)
    _check_workload_vectors(workload)
    measured = workload["families"]
    completed = [item for item in study["attempts"] if item.get("status") == "completed"]
    by_stage = {item["stage_id"]: item for item in completed}
    if any(stage["stage_id"] not in by_stage for stage in study["stages"]):
        raise ValueError("prefix study has incomplete collection stages")
    summaries = {}
    for stage in study["stages"]:
        attempt = by_stage[stage["stage_id"]]
        result = attempt.get("result")
        if not isinstance(result, dict) or result.get("status") != "completed":
            raise ValueError("saved prefix stage result is incomplete")
        if stage["kind"] == "regression":
            summaries["regression"] = result.get("regression_suite")
            continue
        rows = []
        for saved in result.get("conditions", []):
            condition = saved["condition"]
            directory = Path(saved["directory"]).resolve()
            check_prefix_leg(directory, root)
            rows.append(_summarize_leg(directory, measured, condition))
        summaries[stage["stage_id"]] = rows
    control = summaries["control-aa"]
    if len(control) != 2:
        raise ValueError("A/A control must contain two cold legs")
    aa_family = []
    for family in measured:
        family_id = family["family_id"]
        aa_family.append(_relative_change(
            control[0]["families"][family_id]["probe_first_output_ms"],
            control[1]["families"][family_id]["probe_first_output_ms"],
        ))
    triplets = []
    for index in range(1, 4):
        rows = summaries[f"triplet-{index:02d}"]
        by_condition = {item["condition"]: item for item in rows}
        if set(by_condition) != set(CONDITIONS) or len(rows) != 3:
            raise ValueError("triplet condition coverage is incomplete")
        warm_changes, divergence_changes = [], []
        for family in measured:
            family_id = family["family_id"]
            cold = by_condition["cold"]["families"][family_id]
            warm = by_condition["warm"]["families"][family_id]
            divergence = by_condition["divergence"]["families"][family_id]
            warm_changes.append(_relative_change(
                cold["probe_first_output_ms"], warm["probe_first_output_ms"]))
            divergence_changes.append(_relative_change(
                cold["probe_first_output_ms"], divergence["probe_first_output_ms"]))
        triplets.append({
            "triplet": index,
            "condition_order": list(TRIPLET_ORDERS[index - 1]),
            "conditions": by_condition,
            "warm_vs_cold_first_output": _change_summary(warm_changes),
            "divergence_vs_cold_first_output": _change_summary(divergence_changes),
        })
    result = {
        "schema_version": 1,
        "status": "completed",
        "study_id": study["study_id"],
        "support": study["support"],
        "token_relationships": study.get("token_relationships"),
        "aa_control": {
            "first_output_paired_change_percent": _change_summary(aa_family),
            "legs": control,
        },
        "triplets": triplets,
        "regression_suite": summaries["regression"],
        "interpretation": (
            "Cache attribution requires verified native hits. Latency gains are observations, "
            "not a pass threshold. Ten requests per leg do not establish strong tail guarantees."
        ),
    }
    _atomic_json(Path(study["paths"]["comparison"]), result)
    study["status"] = "completed"
    study["comparison_hash"] = _sha256(Path(study["paths"]["comparison"]))
    _atomic_json(study_path, study)
    _write_report(root, study, result)
    return result


def _write_report(study_dir: Path, study: dict, comparison: dict | None = None) -> None:
    METRIC_ROOT.mkdir(parents=True, exist_ok=True)
    report = METRIC_ROOT / "idea-8-prefix-cache-reuse-report.md"
    gate = study.get("prior_gate", {})
    lines = [
        "# Idea 8. Controlled prefix-cache reuse",
        "",
        f"Status: {study.get('status', 'unknown')}.",
        f"Study: {study.get('study_id', study_dir.name)}.",
        "",
        "GPU means graphics processing unit.",
        "The key-value (KV) cache stores attention keys and values.",
        "The p50 and p90 values are the 50th and 90th percentiles.",
        "",
        "## Implementation",
        "",
        "The collector uses native vLLM token IDs and local prefix-cache counters.",
        "It keeps primers, probes, warmups, and raw request runs in separate records.",
        "It starts one owned engine and gateway for each condition leg.",
        "It saves failed attempts and stops if the Idea 7 gate remains pending.",
        "",
        "## Collection status",
        "",
        f"Idea 7 gate status: {gate.get('status')}.",
        f"Idea 7 gate evidence: {gate.get('evidence', 'not recorded')}",
        f"Study artifact: Ideas/phase2/artifacts/{study_dir.name}/study.json.",
        f"Cache support probe status: {'collected' if study.get('support') else 'not collected'}.",
        f"Pilot status: {study.get('pilot_status', 'not collected')}.",
    ]
    if comparison is None:
        lines.extend([""])
        if gate.get("status") == "pending":
            lines.append("Idea 7 gates remain pending. Idea 8 support and GPU work did not start.")
        elif study.get("support") is not None:
            lines.extend([
                "Support evidence exists, but the full A/A control and three triplets are incomplete.",
                "No complete performance comparison is available.",
            ])
        else:
            lines.extend([
                "No cache support probe or native token request has been collected.",
                "No performance result is available.",
            ])
    else:
        lines.extend([
            "",
            "## Results",
            "",
            "Percent changes compare paired family first-output latency.",
            "A negative value means lower measured latency for the candidate condition.",
        ])
        for triplet in comparison["triplets"]:
            warm = triplet["warm_vs_cold_first_output"]
            early = triplet["divergence_vs_cold_first_output"]
            lines.extend([
                "",
                f"Triplet {triplet['triplet']} used order {', '.join(triplet['condition_order'])}.",
                f"Warm versus cold median change: {warm['median_percent']} percent "
                f"({warm['known_pairs']} known pairs; range {warm['min_percent']} to {warm['max_percent']}).",
                f"Early divergence versus cold median change: {early['median_percent']} percent "
                f"({early['known_pairs']} known pairs; range {early['min_percent']} to {early['max_percent']}).",
            ])
        lines.extend([
            "",
            "Use native hit evidence before attributing latency changes to prefix reuse.",
            "Valid reuse without a latency gain remains a useful learning result.",
        ])
    lines.extend([
        "",
        "Tests and performance results are separate evidence.",
        "No missing measurement is recorded as zero.",
        "",
    ])
    report.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Study controlled vLLM prefix-cache reuse.")
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--config", default="Ideas/phase2/configs/idea-8-prefix-study.yaml")
    prepare.add_argument("--output-root", default=str(ARTIFACT_ROOT))
    collect = subparsers.add_parser("collect-next")
    collect.add_argument("--study-dir", required=True)
    compare = subparsers.add_parser("compare")
    compare.add_argument("--study-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = asyncio.run(prepare_prefix_study(args.config, args.output_root))
            print(result)
            return 0
        if args.command == "collect-next":
            result = asyncio.run(collect_next_leg(args.study_dir))
            print(json.dumps(result, indent=2, allow_nan=False))
            return 0
        result = compare_prefix_study(args.study_dir)
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, TimeoutError, httpx.HTTPError,
            subprocess.SubprocessError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
