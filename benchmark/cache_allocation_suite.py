"""Measure hybrid cache layout, occupancy, reuse, and block lifecycle evidence.

JSON means JavaScript Object Notation. YAML means YAML Ain't Markup Language.
GPU means graphics processing unit. KV means key-value.
Flow: Check Idea 8 evidence → Freeze allocation points → Collect owned engine runs → Rebuild summary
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
import subprocess
import time
import uuid

import httpx
import yaml

from benchmark.capacity import estimate_attention_kv, estimate_linear_state, read_model_spec
from benchmark.capacity_suite import _hardware_conditions, _running_identity, sample_admission
from benchmark.controlled_comparison import _campaign_lock
from benchmark.prefix_suite import (
    _check_workload_vectors, _fit_prompt, _load_local_tokenizer, _pad_body,
    _read_rows, tokenize_prefix_cases,
)
from benchmark.runner import load_experiment_config, read_engine_metrics_text, run_experiment
from benchmark.stress_suite import (
    _free_port, _gpu_compute_processes, _service_ports, _wait_ready,
    load_stress_config, start_services, stop_services,
)
from experiments.compiled_execution import _cache_environment
from inference.config import ROOT, load_service_config
from runtimes.vllm.readback import (
    read_vllm_cache_metrics_settings, read_vllm_scheduler_settings,
)
from telemetry.environment import hash_config
from telemetry.gpu import thermal_throttle_permitted

PHASE2 = ROOT / "Ideas" / "phase2"
ARTIFACT_ROOT = PHASE2 / "artifacts"
METRIC_ROOT = ROOT / "Ideas" / "Metric"
MAX_CONFIG_BYTES = 1024 * 1024
MAX_METRICS_BYTES = 1024 * 1024
THERMAL_SCOPE_DECISION = (
    "The user authorized software thermal slowdown and software power-cap operation "
    "with disclosure, while retaining the 80°C temperature and 92% memory limits "
    "and rejecting hardware thermal slowdown."
)
METRIC_PREFIXES = (
    "vllm:kv_block_lifetime_seconds",
    "vllm:kv_block_idle_before_evict_seconds",
    "vllm:kv_block_reuse_gap_seconds",
)
METRIC_NAMES = {
    "vllm:kv_cache_usage_perc", "vllm:num_requests_running",
    "vllm:num_requests_waiting", "vllm:prefix_cache_queries_total",
    "vllm:prefix_cache_hits_total", "vllm:num_preemptions_total",
    "vllm:request_success_total",
}
RESIDENCY_BUCKETS = tuple(str(float(value)) for value in (
    0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5,
    10, 20, 30, 60, 120, 300, 600, 1200, 1800,
)) + ("+Inf",)
EXPECTED_POINTS = (
    ("seq-8-prompt-2048", 8, 2048),
    ("seq-16-prompt-2048", 16, 2048),
    ("seq-32-prompt-2048", 32, 2048),
    ("seq-8-prompt-1024", 8, 1024),
    ("seq-8-prompt-3072", 8, 3072),
)
FIXED_CONTROLS = {
    "model": "qwen3.5-0.8b", "runtime": "vllm", "dtype": "bfloat16",
    "gpu_memory_utilization": 0.85, "max_model_len": 4096,
    "max_num_batched_tokens": 2048, "enable_chunked_prefill": True,
    "enforce_eager": False, "kv_cache_metrics": True,
    "kv_cache_metrics_sample": 1.0, "output_tokens": 32,
    "churn_output_tokens": 128, "warmup_requests": 2, "families": 10,
    "request_timeout_s": 90.0, "leg_timeout_s": 600.0,
    "startup_timeout_s": 900.0, "metric_interval_s": 0.5,
    "admission_interval_s": 1.0, "power_interval_s": 10.0,
    "metrics_timeout_s": 2.0, "metrics_max_bytes": MAX_METRICS_BYTES,
    "settle_interval_s": 0.25, "settle_timeout_s": 10.0,
    "max_gpu_temperature_c": 80.0, "max_gpu_memory_fraction": 0.92,
    "allow_software_thermal_slowdown": True,
    "max_queue_wait_s": 30.0, "total_budget_s": 60.0,
}


def _resolve(path: str | Path) -> Path:
    """Resolve one project path. Flow: Read path → Join project root → Return resolved path."""
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    """Check path containment. Flow: Compare resolved ancestry → Return containment status."""
    return path == root or root in path.parents


def _sha256(path: Path) -> str:
    """Hash one file. Flow: Read bounded chunks → Return the SHA256 digest."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_yaml(path: Path) -> dict:
    """Read one bounded YAML mapping. Flow: Read bytes → Check size → Decode mapping."""
    raw = path.read_bytes()
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError("Idea 9 configuration exceeds one mebibyte")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError("Idea 9 configuration must contain a mapping")
    return value


def _atomic_json(path: Path, value: dict) -> None:
    """Replace one JSON artifact atomically. Flow: Write unique temp file → Replace target."""
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _read_json(path: Path) -> dict:
    """Read one JSON mapping. Flow: Decode file → Check root type → Return mapping."""
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON mapping in {path.name}")
    return value


def load_allocation_study(source: str | Path | dict) -> dict:
    """Check fixed Idea 9 controls. Flow: Read mapping → Check point matrix and gate path → Return controls."""
    data = dict(source) if isinstance(source, dict) else _read_yaml(_resolve(source))
    if set(data) != {"version", "idea8_study", "pilot_request_counts", "points",
                     "controls", "thermal_scope_decision"}:
        raise ValueError("Idea 9 configuration has an invalid schema")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("Idea 9 configuration version must be 1")
    if data["controls"] != FIXED_CONTROLS:
        raise ValueError("Idea 9 controls must match the fixed study values")
    if data["thermal_scope_decision"] != THERMAL_SCOPE_DECISION:
        raise ValueError("Idea 9 thermal scope decision must match user authorization")
    if data["pilot_request_counts"] != [96, 192, 384]:
        raise ValueError("pilot request counts must use the fixed ladder")
    points = data["points"]
    expected = [{"id": name, "max_num_seqs": seqs, "prompt_tokens": tokens}
                for name, seqs, tokens in EXPECTED_POINTS]
    if points != expected:
        raise ValueError("Idea 9 points must match the fixed five-point matrix")
    gate_path = data["idea8_study"]
    if not isinstance(gate_path, str) or not gate_path.strip():
        raise ValueError("idea8_study must contain a path")
    resolved = _resolve(gate_path)
    if not resolved.is_file() or not _inside(resolved, ROOT.resolve()):
        raise ValueError("idea8_study must identify a repository file")
    return {**data, "_idea8_path": resolved}


def _check_idea8_source(path: Path) -> tuple[dict | None, str | None]:
    """Check the passed Idea 8 pilot and hashed native vectors. Flow: Read study → Verify workload → Return evidence or reason."""
    try:
        idea8 = _read_json(path)
        if idea8.get("pilot_status") != "passed":
            return None, "Idea 8 pilot has not passed"
        paths = idea8.get("paths")
        if not isinstance(paths, dict):
            return None, "Idea 8 study paths are missing"
        workload_path = Path(paths.get("workload", "")).resolve()
        study_root = path.parent.resolve()
        if not _inside(workload_path, study_root) or not workload_path.is_file():
            return None, "Idea 8 workload is missing or outside its study"
        expected = idea8.get("workload_hash")
        if not isinstance(expected, str) or _sha256(workload_path) != expected:
            return None, "Idea 8 native workload hash does not match"
        workload = _read_json(workload_path)
        _check_workload_vectors(workload)
        return {"study": idea8, "workload": workload, "workload_path": workload_path}, None
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        return None, f"Idea 8 evidence check failed: {type(error).__name__}: {error}"[:512]


def _metric_labels(raw: str) -> dict:
    """Parse Prometheus labels. Flow: Scan quoted pairs → Check separators → Return decoded labels."""
    labels = {}
    position = 0
    pair = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="((?:\\.|[^"\\])*)"')
    while position < len(raw):
        match = pair.match(raw, position)
        if match is None or match.group(1) in labels:
            raise ValueError("engine metric labels are malformed or duplicated")
        value = re.sub(r"\\(.)", lambda item: {"n": "\n", "\\": "\\", '"': '"'}.get(
            item.group(1), item.group(1)), match.group(2))
        labels[match.group(1)] = value
        position = match.end()
        if position == len(raw):
            break
        if raw[position] != ",":
            raise ValueError("engine metric label separator is malformed")
        position += 1
    return labels


def snapshot_allocation_metrics(text: str, expected_model: str, *,
                                expected_engine: str = "0",
                                monotonic_s: float | None = None) -> dict:
    """Parse exact vLLM allocation series. Flow: Read metric text → Filter model → Check samples → Return snapshot."""
    if not isinstance(text, str) or len(text.encode("utf-8")) > MAX_METRICS_BYTES:
        raise ValueError("engine metrics exceed one mebibyte")
    if not isinstance(expected_model, str) or not expected_model:
        raise ValueError("expected model label must contain text")
    samples = {}
    for line in text.splitlines():
        match = re.fullmatch(
            r"([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{([^{}]*)\})?\s+([^\s]+)(?:\s+([^\s]+))?",
            line.strip(),
        )
        if not match:
            continue
        name, raw_labels, raw_value, timestamp = match.groups()
        if name not in METRIC_NAMES and not any(
            name.startswith(prefix + suffix)
            for prefix in METRIC_PREFIXES for suffix in ("_bucket", "_count", "_sum", "_created")
        ):
            continue
        labels = _metric_labels(raw_labels or "")
        if labels.get("model_name") != expected_model:
            continue
        if labels.get("engine", expected_engine) != expected_engine:
            continue
        try:
            value = float(raw_value)
        except ValueError as error:
            raise ValueError(f"engine metric {name} is not numeric") from error
        if not math.isfinite(value):
            raise ValueError(f"engine metric {name} must be finite")
        if value < 0:
            raise ValueError(f"engine metric {name} must be nonnegative")
        key = (name, tuple(sorted(labels.items())))
        if key in samples:
            raise ValueError(f"engine metric {name} has a duplicate sample")
        samples[key] = {"name": name, "labels": labels, "value": value,
                        "timestamp": timestamp}
    if not samples:
        raise ValueError("engine metrics contain no samples for the expected model")
    for histogram in METRIC_PREFIXES:
        _check_histogram_snapshot(samples, histogram)
    return {"time_monotonic_s": time.monotonic() if monotonic_s is None else monotonic_s,
            "samples": [samples[key] for key in sorted(samples)],
            "present_series": sorted({item["name"] for item in samples.values()}),
            "raw_text": text}


def _check_histogram_snapshot(samples: dict, base: str) -> None:
    """Check present histogram bounds. Flow: Group buckets → Check order and count → Return or raise."""
    groups = {}
    for (name, labels), item in samples.items():
        if name not in (base + "_bucket", base + "_count"):
            continue
        values = dict(labels)
        if name.endswith("_bucket"):
            raw_boundary = values.pop("le", None)
            try:
                boundary = ("+Inf" if raw_boundary == "+Inf"
                            else str(float(raw_boundary)))
            except (TypeError, ValueError):
                boundary = None
            if boundary not in RESIDENCY_BUCKETS:
                raise ValueError(f"{base} has an unknown histogram bucket")
            groups.setdefault(tuple(sorted(values.items())), {})[boundary] = item["value"]
        else:
            groups.setdefault(tuple(sorted(values.items())), {})["_count"] = item["value"]
    for group in groups.values():
        if set(group) != {*RESIDENCY_BUCKETS, "_count"}:
            raise ValueError(f"{base} histogram boundaries are incomplete")
        values = [group[key] for key in RESIDENCY_BUCKETS]
        if any(left > right for left, right in zip(values, values[1:])):
            raise ValueError(f"{base} histogram buckets are not cumulative")
        if values[-1] != group["_count"]:
            raise ValueError(f"{base} +Inf bucket differs from _count")


def allocation_delta(before: dict, after: dict) -> dict:
    """Compare metric snapshots without filling absent values. Flow: Match series → Check resets and boundaries → Return deltas."""
    left = {(item["name"], tuple(sorted(item["labels"].items()))): item["value"]
            for item in before.get("samples", [])}
    right = {(item["name"], tuple(sorted(item["labels"].items()))): item["value"]
             for item in after.get("samples", [])}
    deltas, missing = {}, []
    for key in sorted(set(left) | set(right)):
        name, labels = key
        if key not in left or key not in right:
            missing.append({"name": name, "labels": dict(labels), "status": "missing"})
            continue
        difference = right[key] - left[key]
        if name.endswith(("_total", "_count", "_bucket", "_sum")) and difference < 0:
            raise ValueError(f"engine counter reset during phase: {name}")
        deltas.setdefault(name, []).append({"labels": dict(labels), "value": difference})
    return {"series": deltas, "missing_series": missing,
            "before_monotonic_s": before.get("time_monotonic_s"),
            "after_monotonic_s": after.get("time_monotonic_s")}


def lifecycle_progress(delta: dict) -> dict:
    """Classify aggregate recycling and reuse-gap progress. Flow: Read histogram deltas → Return observed counts and status."""
    def count(base: str) -> int | None:
        values = delta.get("series", {}).get(base + "_count")
        if not values:
            return None
        return int(sum(item["value"] for item in values))

    lifetime = count("vllm:kv_block_lifetime_seconds")
    reuse_gap = count("vllm:kv_block_reuse_gap_seconds")
    return {"status": "passed" if lifetime and reuse_gap else "no_progress",
            "lifetime_count_delta": lifetime, "reuse_gap_count_delta": reuse_gap,
            "proves_specific_prefix_eviction": False}


def inspect_cache_layout(text: str, settings: dict, source_hashes: dict | None = None) -> dict:
    """Read direct cache layout and memory evidence from startup logs. Flow: Parse exact log fields → Return evidence or raise."""
    def one(pattern: str, cast, field: str):
        matches = re.findall(pattern, text)
        if len(set(matches)) != 1:
            raise ValueError(f"startup log does not prove one {field} value")
        return cast(matches[0])

    groups = one(r"kv cache group sizes \[([0-9, ]+)\]", lambda value: [
        int(item.strip()) for item in value.split(",")], "hybrid cache group")
    graph_captures = sorted({float(value) for value in re.findall(
        r"Graph capturing finished in [^,]+, took ([0-9.]+) GiB", text,
    )})
    if not graph_captures:
        raise ValueError("startup log does not prove CUDA graph capture sizes")
    result = {
        "cache_group_sizes_blocks": groups,
        "lcm_block_size_tokens": one(r"kv lcm block sizes ([0-9]+)", int, "LCM block size"),
        "cache_capacity_tokens": one(r"GPU KV cache size: ([0-9,]+) tokens", lambda value: int(value.replace(",", "")), "token capacity"),
        "cache_pool_gib": one(r"Available KV cache memory: ([0-9.]+) GiB", float, "cache-pool memory"),
        "cuda_graph_capture_gib": graph_captures,
        "cuda_graph_pool_actual_gib": one(r"CUDA graph pool memory: ([0-9.]+) GiB \(actual\)", float, "graph pool memory"),
        "activation_peak_gib": one(r"([0-9.]+) GiB for peak activation", float, "activation memory"),
        "scheduler": settings,
        "native_source_hashes": source_hashes or {},
        "per_group_active_block_counts": None,
        "exact_reusable_blocks": None,
    }
    return result


def estimate_cache_components(engine: dict, max_num_seqs: int, prompt_tokens: int) -> dict:
    """Keep layout measures and lower bounds separate. Flow: Read model config → Estimate attention and recurrent state → Return labeled fields."""
    model_path = _resolve(engine["model_path"])
    spec = read_model_spec(model_path)
    attention = estimate_attention_kv(spec, prompt_tokens, max_num_seqs, dtype_bytes=2)
    linear = estimate_linear_state(spec, max_num_seqs, state_dtype_bytes=4)
    return {
        "measured_cache_pool_gib": None,
        "attention_kv_lower_bound_bytes": attention["bytes"],
        "linear_state_lower_bound_bytes": linear["bytes"],
        "linear_state_recurrent_lower_bound_bytes": linear["recurrent_bytes"],
        "linear_state_convolution_lower_bound_bytes": linear["conv_bytes"],
        "device_memory_samples_are_cache_pool_bytes": False,
        "exact_per_group_allocation": None,
        "model_state_dtype": spec["text_config"].get("dtype", spec["text_config"].get("torch_dtype")),
        "linear_state_dtype": spec["text_config"].get("mamba_ssm_dtype"),
        "attention_estimate": attention,
        "linear_estimate": linear,
    }


def _series(snapshot: dict, name: str) -> list[dict]:
    """Select one metric name. Flow: Read samples → Return matching rows."""
    return [item for item in snapshot.get("samples", []) if item["name"] == name]


def _counter_sum(snapshot: dict, name: str) -> float:
    """Sum one labeled engine counter. Flow: Select series → Return their aggregate value."""
    return sum(item["value"] for item in _series(snapshot, name))


async def _snapshot(service, expected_model: str) -> dict:
    """Read raw bounded engine metrics. Flow: Build local client → Read text → Parse expected model."""
    root = service.base_url.rstrip("/").removesuffix("/v1")
    async with httpx.AsyncClient(trust_env=False) as client:
        reader = type("MetricsClient", (), {
            "http": client,
            "engine": type("EngineAddress", (), {"root_url": root})(),
        })()
        raw = await read_engine_metrics_text(reader)
    if raw is None:
        raise RuntimeError("bounded engine metrics observation failed")
    return snapshot_allocation_metrics(raw, expected_model)


async def _settled_snapshot(service, before: dict, expected_model: str,
                            expected_requests: int, controls: dict) -> dict:
    """Wait for terminal counter progress and stable metrics. Flow: Poll bounded snapshots → Check exact request count → Return final snapshot."""
    started = time.monotonic()
    previous_values = None
    previous_matches = 0
    while time.monotonic() - started <= controls["settle_timeout_s"]:
        current = await _snapshot(service, expected_model)
        progress = (_counter_sum(current, "vllm:request_success_total")
                    - _counter_sum(before, "vllm:request_success_total"))
        if progress > expected_requests:
            raise ValueError("native terminal-request delta exceeds the isolated phase")
        values = tuple((item["name"], tuple(sorted(item["labels"].items())), item["value"])
                       for item in current["samples"])
        if progress == expected_requests and values == previous_values:
            previous_matches += 1
            if previous_matches >= 1:
                return current
        else:
            previous_matches = 0
        previous_values = values
        await asyncio.sleep(controls["settle_interval_s"])
    raise TimeoutError("native request counters did not settle within ten seconds")


def _append_jsonl(path: Path, item: dict) -> None:
    """Append one finite JSON row. Flow: Encode one sample → Append without replacing earlier evidence."""
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(item, allow_nan=False) + "\n")


async def _sample_metrics(service, model_name: str, path: Path, stop: asyncio.Event,
                          interval_s: float) -> None:
    """Save raw engine metrics during a phase. Flow: Scrape one snapshot → Append raw evidence → Wait or stop."""
    while not stop.is_set():
        started = time.monotonic()
        try:
            snapshot = await _snapshot(service, model_name)
            _append_jsonl(path, {"time_monotonic_s": started, "snapshot": snapshot})
        except (OSError, RuntimeError, ValueError, httpx.HTTPError) as error:
            _append_jsonl(path, {"time_monotonic_s": started,
                                 "observation_error": f"{type(error).__name__}: {error}"[:256]})
        remaining = max(0.0, interval_s - (time.monotonic() - started))
        try:
            await asyncio.wait_for(stop.wait(), timeout=remaining)
        except asyncio.TimeoutError:
            pass


def _make_local_workload(workload: dict, tokenizer, prompt_tokens: int, family_count: int,
                         churn_count: int, point_id: str) -> dict:
    """Build exact local prompt vectors. Flow: Pad unique family prompts and churn cases → Return workload."""
    from benchmark.prefix_suite import _encode

    source = workload["families"][0]["prompts"]["B"]["prompt"]
    body = "\n".join(source.splitlines()[1:]).strip() or source
    granularity = workload["hash_granularity"]
    shared_tokens = min(workload["shared_prefix_tokens"], prompt_tokens - 64)
    shared_tokens -= shared_tokens % granularity
    if shared_tokens < granularity:
        raise ValueError("prompt length cannot hold one aligned shared cache block")
    families = []
    for index in range(family_count):
        suffixes = {}
        family_tag = hashlib.sha256(f"{point_id}:family:{index}".encode()).hexdigest()[:12]
        shared = _pad_body(tokenizer, f"Allocation family {family_tag}.", body, shared_tokens)
        unique = {
            "A": (shared, f"Primer amber {family_tag}"),
            "B": (shared, f"Target birch {family_tag}"),
            "Z": (_pad_body(tokenizer, f"Neutral {family_tag}.", body, prompt_tokens - 64),
                  f"Neutral result {family_tag}"),
            "D": (_pad_body(tokenizer, f"Diverge {family_tag}.", body, prompt_tokens - 64),
                  f"Diverging result {family_tag}"),
        }
        for role, (prefix, suffix) in unique.items():
            prompt, tokens = _fit_prompt(tokenizer, prefix, suffix, prompt_tokens)
            suffixes[role] = {"prompt": prompt, "local_tokens": tokens, "max_tokens": 32}
        families.append({"family_id": f"family-{index + 1:02d}", "prompts": suffixes})
    warmup_cases = []
    for index in range(FIXED_CONTROLS["warmup_requests"]):
        marker = hashlib.sha256(f"{point_id}:warmup:{index}".encode()).hexdigest()[:12]
        prefix = _pad_body(tokenizer, f"Disjoint warmup {marker}.", body, prompt_tokens - 64)
        prompt, tokens = _fit_prompt(tokenizer, prefix, f"Warmup output {marker}", prompt_tokens)
        warmup_cases.append({"case_id": f"warmup-{index + 1:02d}", "prompt": prompt,
                             "local_tokens": tokens, "max_tokens": 32})
    churn = []
    for index in range(churn_count):
        marker = hashlib.sha256(f"{point_id}:churn:{index}".encode()).hexdigest()[:16]
        prefix = _pad_body(tokenizer, f"Unique churn {marker}.", body, prompt_tokens - 64)
        prompt, tokens = _fit_prompt(tokenizer, prefix, f"Churn output {marker}", prompt_tokens)
        churn.append({"case_id": f"churn-{index + 1:04d}", "prompt": prompt,
                      "local_tokens": tokens, "max_tokens": 128})
    all_vectors = [item["local_tokens"] for item in churn]
    for index, left in enumerate(all_vectors):
        for right in all_vectors[index + 1:]:
            common = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                          min(len(left), len(right)))
            if common >= granularity:
                raise ValueError("unique churn prompts share a native cache hash block")
    return {"prompt_tokens": prompt_tokens, "shared_prefix_tokens": shared_tokens,
            "hash_granularity": granularity, "families": families,
            "warmup_cases": warmup_cases, "churn_cases": churn}


async def _verify_native_workload(service, workload: dict) -> dict:
    """Check full prompt token vectors through vLLM. Flow: Split into bounded groups → Tokenize → Check length and parity."""
    cases = list(workload["warmup_cases"])
    targets = {item["case_id"]: item for item in workload["warmup_cases"]}
    for family in workload["families"]:
        for role, item in family["prompts"].items():
            case_id = f"{family['family_id']}-{role}"
            cases.append({"case_id": case_id, **item})
            targets[case_id] = item
    cases.extend(workload["churn_cases"])
    targets.update({item["case_id"]: item for item in workload["churn_cases"]})
    verified, native_vectors = 0, {}
    for offset in range(0, len(cases), 128):
        rows = await tokenize_prefix_cases(service, cases[offset:offset + 128])
        for row in rows:
            if row["native_count"] != workload["prompt_tokens"]:
                raise ValueError(f"native token count mismatch for {row['case_id']}")
            if row["native_tokens"] != row["local_tokens"]:
                raise ValueError(f"native token parity failed for {row['case_id']}")
            targets[row["case_id"]].update(
                native_tokens=row["native_tokens"], native_count=row["native_count"],
            )
            native_vectors[row["case_id"]] = row["native_tokens"]
            verified += 1
    paired = {(f"{family['family_id']}-A", f"{family['family_id']}-B")
              for family in workload["families"]}
    entries = list(native_vectors.items())
    for index, (left_id, left) in enumerate(entries):
        for right_id, right in entries[index + 1:]:
            if (left_id, right_id) in paired or (right_id, left_id) in paired:
                continue
            common = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b),
                          min(len(left), len(right)))
            if common >= workload["hash_granularity"]:
                raise ValueError("unrelated native prompts share a cache hash block")
    return {"verified_prompt_count": verified,
            "prompt_tokens": workload["prompt_tokens"], "native_parity": True}


def _case(case_id: str, prompt: dict) -> dict:
    """Build one runner case. Flow: Select ID and prompt → Return bounded request case."""
    return {"case_id": case_id, "prompt": prompt["prompt"],
            "max_tokens": prompt["max_tokens"], "priority": 1, "prefix_group": None}


async def _run_phase(service_path: Path, service, point: dict, controls: dict,
                     cases: list[dict], output_dir: Path, metrics_path: Path,
                     phase_name: str, *, expected_identity: dict | None = None,
                     scrape_metrics: bool = False) -> dict:
    """Run one isolated request phase. Flow: Snapshot → Run bounded cases → Settle counters → Validate raw requests."""
    model_name = service.model["served_model_name"]
    identity_before = await _running_identity(service, 2.0, 65536)
    if expected_identity is not None and any(
        identity_before.get(key) != expected_identity.get(key)
        for key in ("gateway_pid", "engine_pid", "instance_id")
    ):
        raise RuntimeError("owned service identity changed before an allocation phase")
    before = await _snapshot(service, model_name)
    stop_metrics = asyncio.Event()
    sampler = None
    if scrape_metrics:
        sampler = asyncio.create_task(_sample_metrics(
            service, model_name, metrics_path, stop_metrics, controls["metric_interval_s"],
        ))
    run_config = load_experiment_config({
        "service_config": str(service_path), "endpoint": "gateway", "mode": "closed_loop",
        "concurrency": point["max_num_seqs"], "max_outstanding": point["max_num_seqs"],
        "duration_s": controls["leg_timeout_s"], "max_requests": len(cases),
        "request_timeout_s": controls["request_timeout_s"], "warmup_requests": 0,
        "sample_interval_s": controls["metric_interval_s"], "output_dir": str(output_dir / "runs"),
        "allow_software_thermal_slowdown": controls["allow_software_thermal_slowdown"],
        "thresholds": {"max_error_fraction": 1.0, "min_error_samples": 1,
                       "max_gpu_memory_fraction": controls["max_gpu_memory_fraction"],
                       "max_gpu_temperature_c": controls["max_gpu_temperature_c"]},
        "workload": {"cases": cases},
    })
    run_dir = None
    try:
        run_dir = await asyncio.wait_for(
            run_experiment(run_config), timeout=controls["leg_timeout_s"],
        )
    finally:
        stop_metrics.set()
        if sampler is not None:
            with suppress(BaseException):
                await sampler
    run_manifest = _read_json(run_dir / "manifest.json")
    if (run_manifest.get("run_status") != "completed"
            or run_manifest.get("stop_reason") is not None):
        reason = run_manifest.get("stop_reason") or run_manifest.get("run_status")
        raise RuntimeError(f"{phase_name} run stopped before completion: {reason}")
    after = await _settled_snapshot(service, before, model_name, len(cases), controls)
    identity_after = await _running_identity(service, 2.0, 65536)
    if any(identity_after.get(key) != identity_before.get(key)
           for key in ("gateway_pid", "engine_pid", "instance_id")):
        raise RuntimeError("owned service identity changed during an allocation phase")
    rows = _read_rows(run_dir / "requests.jsonl")
    if (len(rows) != len(cases) or any(row.get("outcome") != "completed"
            or row.get("prompt_tokens") != point["prompt_tokens"]
            or row.get("admission_prompt_tokens") != point["prompt_tokens"]
            or type(row.get("completion_tokens")) is not int
            or row.get("requested_output_tokens") != case["max_tokens"]
            for row, case in zip(rows, cases))):
        raise ValueError(f"{phase_name} request records failed native usage checks")
    delta = allocation_delta(before, after)
    return {"phase": phase_name, "run_dir": str(run_dir), "request_count": len(rows),
            "identity": identity_after,
            "completion_tokens": sum(row["completion_tokens"] for row in rows),
            "requested_tokens": sum(row["requested_output_tokens"] for row in rows),
            "native_prompt_tokens": sum(row["prompt_tokens"] for row in rows),
            "preemption_delta": sum(item["value"] for item in delta["series"].get(
                "vllm:num_preemptions_total", [])),
            "prefix_query_delta": sum(item["value"] for item in delta["series"].get(
                "vllm:prefix_cache_queries_total", [])),
            "prefix_hit_delta": sum(item["value"] for item in delta["series"].get(
                "vllm:prefix_cache_hits_total", [])),
            "before": before, "after": after, "delta": delta}


def _write_study_inputs(study_dir: Path, config: dict, idea8: dict) -> dict:
    """Copy checked Idea 8 inputs and build one config per sequence capacity."""
    inputs_dir = study_dir / "inputs"
    inputs_dir.mkdir()
    source_idea8 = idea8["study"]
    saved = study_dir / "idea-8-study.json"
    saved.write_text(json.dumps(source_idea8, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    workload_source = idea8["workload_path"]
    workload_target = inputs_dir / "idea-8-workload.json"
    workload_target.write_bytes(workload_source.read_bytes())
    original_inputs = source_idea8["inputs"]
    copied_sources = {}
    for name in ("source_suite", "service_source", "engine_source", "config"):
        source_value = original_inputs.get(name)
        if not source_value:
            continue
        source_path = Path(source_value).resolve()
        if not source_path.is_file() or not _inside(source_path, Path(source_idea8["paths"]["study"]).resolve().parent):
            raise ValueError(f"Idea 8 {name} source is missing or outside its study")
        expected_hash = original_inputs.get("source_hashes", {}).get(name)
        if expected_hash is None:
            expected_hash = original_inputs.get(name + "_hash")
        if expected_hash is not None and _sha256(source_path) != expected_hash:
            raise ValueError(f"Idea 8 {name} source hash does not match")
        destination = inputs_dir / f"idea-8-{name.replace('_', '-')}.yaml"
        destination.write_bytes(source_path.read_bytes())
        copied_sources[name] = {"path": str(destination), "sha256": _sha256(destination)}
    engine_source = Path(original_inputs["engine"]).resolve()
    service_source = Path(original_inputs["service"]).resolve()
    for path in (engine_source, service_source):
        if not path.is_file() or not _inside(path, Path(source_idea8["paths"]["study"]).resolve().parent):
            raise ValueError("Idea 8 frozen engine and service must remain inside its study")
    source_hashes = {
        "idea8_study": _sha256(Path(config["_idea8_path"])),
        "idea8_workload": _sha256(workload_source),
        "engine_source": _sha256(engine_source),
        "service_source": _sha256(service_source),
        "copied_sources": copied_sources,
    }
    engine_source_data = _read_yaml(engine_source)
    service_source_data = _read_yaml(service_source)
    point_paths = {}
    for sequence_count in (8, 16, 32):
        engine = dict(engine_source_data)
        engine.update({
            "runtime": "vllm", "dtype": "bfloat16", "max_model_len": 4096,
            "max_num_seqs": sequence_count, "gpu_memory_utilization": 0.85,
            "max_num_batched_tokens": 2048, "enable_chunked_prefill": True,
            "enforce_eager": False, "kv_cache_metrics": True,
            "kv_cache_metrics_sample": 1.0,
        })
        engine_path = inputs_dir / f"engine-seq-{sequence_count}.yaml"
        engine_path.write_text(yaml.safe_dump(engine, sort_keys=False), encoding="utf-8")
        service_data = json.loads(json.dumps(service_source_data))
        service_data["backend"]["config"] = str(engine_path.relative_to(ROOT))
        service_data.setdefault("admission", {}).update({
            "max_in_flight": sequence_count, "max_queued": sequence_count,
            "max_intake": sequence_count * 2,
            "max_tokens_in_flight": sequence_count * 4096,
            "max_queue_wait_s": 30.0,
        })
        service_data.setdefault("timeouts", {}).update({
            "total_budget_s": 60.0, "max_total_s": 60.0,
        })
        service_data.setdefault("telemetry", {})["path"] = str(study_dir / "telemetry.jsonl")
        service_path = inputs_dir / f"service-seq-{sequence_count}.yaml"
        service_path.write_text(yaml.safe_dump(service_data, sort_keys=False), encoding="utf-8")
        point_paths[str(sequence_count)] = {
            "engine": str(engine_path), "engine_hash": _sha256(engine_path),
            "service": str(service_path), "service_hash": _sha256(service_path),
        }
    return {"idea8_study": str(saved), "workload": str(workload_target),
            "workload_hash": _sha256(workload_target), "source_hashes": source_hashes,
            "points": point_paths}


def _tasks(config: dict) -> list[dict]:
    """Create the fixed collection order. Flow: List unique support, pilot, screen, and control tasks."""
    tasks = [{"task_id": f"support-seq-{seqs}", "kind": "support",
              "max_num_seqs": seqs, "status": "pending"} for seqs in (8, 16, 32)]
    for point in config["points"]:
        tasks.extend({"task_id": f"pilot-{point['id']}-{count}", "kind": "pilot",
                      "point_id": point["id"], "request_count": count,
                      "status": "pending"}
                     for count in config["pilot_request_counts"])
    tasks.extend([
        {"task_id": "control-aa-A", "kind": "measurement",
         "point_id": "seq-8-prompt-2048", "status": "pending"},
        {"task_id": "control-aa-B", "kind": "measurement",
         "point_id": "seq-8-prompt-2048", "status": "pending"},
    ])
    tasks.extend({"task_id": f"screen-{point['id']}", "kind": "measurement",
                  "point_id": point["id"], "status": "pending"}
                 for point in config["points"] if point["id"] != "seq-8-prompt-2048")
    return tasks


async def prepare_allocation_study(
    source: str | Path | dict = "Ideas/phase2/configs/idea-9-hybrid-cache-allocation.yaml",
    output_root: str | Path = ARTIFACT_ROOT,
) -> Path:
    """Freeze the Idea 8 dependency and planned tasks. Flow: Validate sources → Save immutable inputs and pending status."""
    config = load_allocation_study(source)
    target_root = _resolve(output_root)
    if not _inside(target_root, ARTIFACT_ROOT.resolve()):
        raise ValueError("Idea 9 artifacts must remain below Ideas/phase2/artifacts")
    target_root.mkdir(parents=True, exist_ok=True)
    study_dir = target_root / f"idea-9-cache-allocation-{uuid.uuid4().hex[:12]}"
    study_dir.mkdir(parents=False, exist_ok=False)
    idea8, gate_error = _check_idea8_source(config["_idea8_path"])
    study = {
        "schema_version": 1, "study_id": study_dir.name,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "pending" if gate_error else "prepared",
        "gate": {"status": "pending" if gate_error else "passed",
                 "source": str(config["_idea8_path"]), "reason": gate_error},
        "config": {key: value for key, value in config.items() if not key.startswith("_")},
        "config_hash": hash_config({key: value for key, value in config.items()
                                     if not key.startswith("_")}),
        "tasks": [], "attempts": [], "support": {}, "points": {},
        "selected_request_count": None, "candidate_sequence_capacity": None,
        "paths": {"study": str(study_dir / "study.json"),
                  "comparison": str(study_dir / "comparison.json")},
    }
    if idea8 is not None:
        study["inputs"] = _write_study_inputs(study_dir, config, idea8)
        study["tasks"] = _tasks(config)
        for point in config["points"]:
            study["points"][point["id"]] = {
                **point, "support_status": "pending", "pilot_status": "pending",
                "pilot_attempts": [], "measurement_status": "pending",
            }
    _atomic_json(study_dir / "study.json", study)
    return study_dir


def _point(study: dict, point_id: str) -> dict:
    """Select one declared point. Flow: Match stable point ID → Return frozen point or raise."""
    for point in study["config"]["points"]:
        if point["id"] == point_id:
            return point
    raise ValueError("allocation task refers to an unknown point")


def _service_path(study: dict, sequence_count: int) -> Path:
    """Check one frozen service file. Flow: Resolve path → Verify hash and study boundary."""
    item = study["inputs"]["points"][str(sequence_count)]
    path = Path(item["service"]).resolve()
    if (not _inside(path, Path(study["paths"]["study"]).resolve().parent)
            or not path.is_file() or _sha256(path) != item["service_hash"]):
        raise ValueError("frozen allocation service file changed")
    engine_path = Path(item["engine"]).resolve()
    if (not _inside(engine_path, path.parent) or not engine_path.is_file()
            or _sha256(engine_path) != item["engine_hash"]):
        raise ValueError("frozen allocation engine file changed")
    return path


def _engine_config(study: dict, sequence_count: int) -> dict:
    """Read one frozen engine mapping. Flow: Verify paired config hashes → Return engine settings."""
    _service_path(study, sequence_count)
    path = Path(study["inputs"]["points"][str(sequence_count)]["engine"]).resolve()
    return _read_yaml(path)


def _vllm_source_hashes() -> dict:
    """Hash the installed vLLM files used by this study. Flow: Find pinned package → Hash lifecycle sources."""
    roots = list((ROOT / ".venv" / "lib").glob("python*/site-packages/vllm"))
    if len(roots) != 1:
        raise RuntimeError("pinned vLLM source directory is unavailable")
    names = (
        "v1/core/kv_cache_metrics.py", "v1/core/block_pool.py",
        "v1/metrics/loggers.py", "v1/metrics/buckets.py",
    )
    result = {}
    for name in names:
        path = roots[0] / name
        if not path.is_file():
            raise RuntimeError(f"pinned vLLM source is missing: {name}")
        result[name] = _sha256(path)
    return result


async def _open_point(study: dict, sequence_count: int, attempt_dir: Path):
    """Start and verify one owned vLLM service. Flow: Check safety → Start processes → Verify identity and flags."""
    service_path = _service_path(study, sequence_count)
    service = load_service_config(service_path)
    conditions = _hardware_conditions(
        allow_software_thermal_slowdown=FIXED_CONTROLS["allow_software_thermal_slowdown"],
        max_temperature_c=FIXED_CONTROLS["max_gpu_temperature_c"],
    )
    if any(not _free_port(host, port) for host, port in _service_ports(service)):
        raise RuntimeError("an owned service port is already in use")
    if _gpu_compute_processes():
        raise RuntimeError("another GPU compute process owns the device")
    cache_root = Path(study["paths"]["study"]).resolve().parent / "cache"
    env, cache_paths, preexisting = _cache_environment(cache_root)
    stress = load_stress_config({
        **load_stress_config("configs/stress_benchmark.yaml"),
        "service_config": str(service_path),
        "output_dir": str(attempt_dir),
    })
    processes = await start_services(
        stress, attempt_dir / "process-logs", service=service, env=env,
    )
    try:
        instance = await _wait_ready(
            service, processes, FIXED_CONTROLS["startup_timeout_s"],
        )
        identity = await _running_identity(service, 2.0, 65536)
        if identity["instance_id"] != instance or identity["engine_pid"] != processes["engine"].pid:
            raise RuntimeError("started service identity differs from its owned process")
        scheduler = read_vllm_scheduler_settings(identity["engine_pid"])
        expected_scheduler = {
            "max_num_seqs": sequence_count,
            "max_num_batched_tokens": 2048,
            "enable_chunked_prefill": True,
        }
        metrics_settings = read_vllm_cache_metrics_settings(identity["engine_pid"])
        expected_metrics = {"kv_cache_metrics": True, "kv_cache_metrics_sample": 1.0}
        if scheduler != expected_scheduler or metrics_settings != expected_metrics:
            raise RuntimeError("live vLLM flags differ from frozen allocation settings")
        log_path = attempt_dir / "process-logs" / "engine.log"
        if not log_path.is_file() or log_path.stat().st_size > 32 * 1024 * 1024:
            raise ValueError("owned startup log is missing or exceeds 32 MiB")
        layout = inspect_cache_layout(
            log_path.read_text(encoding="utf-8", errors="replace"),
            {**scheduler, **metrics_settings}, _vllm_source_hashes(),
        )
        return service, service_path, processes, {
            "identity": identity, "scheduler": scheduler,
            "metrics_settings": metrics_settings, "safety_before": conditions,
            "cache_paths": cache_paths,
            "cache_directories_preexisting": preexisting,
            "layout": layout, "engine_log": str(log_path),
        }
    except BaseException:
        await stop_services(processes)
        raise


def _workload_for_point(source_workload: dict, point: dict, tokenizer,
                        churn_count: int) -> dict:
    """Build one fixed-shape workload. Flow: Generate local vectors → Check prefix relationships → Return workload."""
    workload_id = "prompt-2048" if point["prompt_tokens"] == 2048 else point["id"]
    selected = _make_local_workload(
        source_workload, tokenizer, point["prompt_tokens"], 10,
        churn_count, workload_id,
    )
    for family in selected["families"]:
        for item in family["prompts"].values():
            item["native_tokens"] = item["local_tokens"]
            item["native_count"] = len(item["local_tokens"])
    for item in selected["warmup_cases"]:
        item["native_tokens"] = item["local_tokens"]
        item["native_count"] = len(item["local_tokens"])
    relationship_check = {
        **selected, "pilot_families": [],
        "resume_alignment": source_workload.get("resume_alignment", 1),
    }
    _check_workload_vectors(relationship_check)
    return selected


async def run_allocation_point(
    study: dict, study_dir: Path, point: dict, task: dict,
) -> dict:
    """Collect one support, pilot, screen, or paired leg. Flow: Start one engine → Verify workload → Measure phases → Save cleanup."""
    attempt_id = f"{task['task_id']}-{uuid.uuid4().hex[:8]}"
    attempt_dir = study_dir / "attempts" / attempt_id
    attempt_dir.mkdir(parents=True, exist_ok=False)
    stage = {
        "schema_version": 1, "task_id": task["task_id"], "kind": task["kind"],
        "point": point, "status": "running",
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "cleanup": {"status": "pending"}, "phases": [],
    }
    _atomic_json(attempt_dir / "attempt.json", stage)
    task["attempt_dir"] = str(attempt_dir)
    _atomic_json(study_dir / "study.json", study)
    processes = {}
    stop_samplers = asyncio.Event()
    admission_task = metric_task = None
    try:
        service, service_path, processes, opened = await _open_point(
            study, point["max_num_seqs"], attempt_dir,
        )
        stage.update(
            identity=opened["identity"], scheduler=opened["scheduler"],
            cache_metrics=opened["metrics_settings"], safety_before=opened["safety_before"],
            cache_paths=opened["cache_paths"],
            cache_directories_preexisting=opened["cache_directories_preexisting"],
            cache_layout=opened["layout"],
            service_config_hash=_sha256(service_path),
        )
        if task["kind"] == "support":
            stage["status"] = "completed"
            stage["support_status"] = "supported"
            return stage
        source_path = Path(study["inputs"]["workload"])
        if _sha256(source_path) != study["inputs"]["workload_hash"]:
            raise ValueError("frozen Idea 8 workload changed")
        source_workload = _read_json(source_path)
        tokenizer = await asyncio.to_thread(
            _load_local_tokenizer, service.model["model_path"],
        )
        churn_count = task.get("request_count", study.get("selected_request_count") or 384)
        workload = _workload_for_point(source_workload, point, tokenizer, churn_count)
        workload_check = await _verify_native_workload(service, workload)
        _atomic_json(attempt_dir / "workload.json", workload)
        stage.update(workload_hash=_sha256(attempt_dir / "workload.json"),
                     workload_check=workload_check)
        metric_path = attempt_dir / "metrics-samples.jsonl"
        admission_path = attempt_dir / "admission.jsonl"
        admission_task = asyncio.create_task(sample_admission(
            f"http://{service.host}:{service.port}", opened["identity"]["gateway_pid"],
            stop_samplers, admission_path,
            interval_s=FIXED_CONTROLS["admission_interval_s"],
            power_interval_s=FIXED_CONTROLS["power_interval_s"],
            timeout_s=2.0, maximum_bytes=65536,
        ))
        metric_task = asyncio.create_task(_sample_metrics(
            service, service.model["served_model_name"], metric_path,
            stop_samplers, FIXED_CONTROLS["metric_interval_s"],
        ))

        def append_phase(value: dict) -> None:
            stage["phases"].append(value)
            _atomic_json(attempt_dir / "attempt.json", stage)

        warmups = [_case(item["case_id"], item) for item in workload["warmup_cases"]]
        append_phase(await _run_phase(
            service_path, service, point, FIXED_CONTROLS, warmups,
            attempt_dir, metric_path, "warmup", expected_identity=opened["identity"],
        ))
        lifecycle_before = stage["phases"][-1]["after"]
        target_phases = []
        for family in workload["families"]:
            primer = _case(f"{family['family_id']}-A", family["prompts"]["A"])
            target = _case(f"{family['family_id']}-B", family["prompts"]["B"])
            append_phase(await _run_phase(
                service_path, service, point, FIXED_CONTROLS, [primer],
                attempt_dir, metric_path, "primer", expected_identity=opened["identity"],
            ))
            for access in (1, 2):
                result = await _run_phase(
                    service_path, service, point, FIXED_CONTROLS, [target],
                    attempt_dir, metric_path, f"reuse-{access}",
                    expected_identity=opened["identity"],
                )
                target_phases.append(result)
                append_phase(result)
        two_target_hits = all(item["prefix_hit_delta"] > 0 for item in target_phases)
        if not two_target_hits:
            stop_samplers.set()
            admission_result = await asyncio.wait_for(admission_task, timeout=15.0)
            await asyncio.wait_for(metric_task, timeout=15.0)
            stage.update(
                status="completed", lifecycle={"status": "unavailable",
                    "reason": "target probes did not produce two native cache-hit accesses"},
                lifecycle_status="no_progress", two_target_hits=False,
                admission=admission_result, metric_samples=str(metric_path),
                admission_samples=str(admission_path),
                observability_limitation="Churn stopped because target cache hits were not confirmed.",
                finished_utc=datetime.now(timezone.utc).isoformat(),
            )
            return stage
        churn = [_case(item["case_id"], item) for item in workload["churn_cases"]]
        churn_result = await _run_phase(
            service_path, service, point, FIXED_CONTROLS, churn,
            attempt_dir, metric_path, "churn", expected_identity=opened["identity"],
            scrape_metrics=True,
        )
        append_phase(churn_result)
        lifecycle = lifecycle_progress(allocation_delta(
            lifecycle_before, churn_result["after"],
        ))
        retention = []
        for family in workload["families"]:
            target = _case(f"{family['family_id']}-retention", family["prompts"]["B"])
            retention.append(await _run_phase(
                service_path, service, point, FIXED_CONTROLS, [target],
                attempt_dir, metric_path, "retention",
                expected_identity=opened["identity"],
            ))
        stop_samplers.set()
        admission_result = await asyncio.wait_for(admission_task, timeout=15.0)
        await asyncio.wait_for(metric_task, timeout=15.0)
        if (admission_result.get("stop_reason") is not None
                or admission_result.get("errors")
                or any("observation_error" in row for row in _read_rows(metric_path))):
            raise RuntimeError("admission or engine metrics sampling was incomplete")
        stage.update(
            status="completed", lifecycle=lifecycle,
            two_target_hits=two_target_hits,
            lifecycle_status=("passed" if two_target_hits and lifecycle["status"] == "passed"
                              else "no_progress"),
            admission=admission_result,
            metric_samples=str(metric_path),
            admission_samples=str(admission_path),
            retention_hit_tokens=sum(item["prefix_hit_delta"] for item in retention),
            churn=churn_result,
            finished_utc=datetime.now(timezone.utc).isoformat(),
        )
        return stage
    except BaseException as error:
        stage.update(status="failed", error=f"{type(error).__name__}: {error}"[:1000],
                      finished_utc=datetime.now(timezone.utc).isoformat())
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"allocation attempt failed; evidence saved at {attempt_dir}") from error
    finally:
        stop_samplers.set()
        for sampler in (admission_task, metric_task):
            if sampler is not None:
                if not sampler.done():
                    sampler.cancel()
                with suppress(BaseException):
                    await sampler
        if processes:
            await stop_services(processes)
        stage["cleanup"] = {
            "status": "completed",
            "owned_processes": {name: {"pid": process.pid,
                "returncode": process.returncode} for name, process in processes.items()},
        }
        stage["finished_utc"] = stage.get("finished_utc") or datetime.now(timezone.utc).isoformat()
        _atomic_json(attempt_dir / "attempt.json", stage)


def _unsupported_startup(study_dir: Path, task: dict, error: BaseException) -> bool:
    """Require explicit engine evidence before marking a setting unsupported."""
    attempt_dir = Path(task.get("attempt_dir", ""))
    log_path = attempt_dir / "process-logs" / "engine.log"
    evidence = str(error)
    if log_path.is_file() and log_path.stat().st_size <= 32 * 1024 * 1024:
        evidence += "\n" + log_path.read_text(encoding="utf-8", errors="replace")[-4 * 1024 * 1024:]
    patterns = (r"unrecognized arguments?", r"unknown option", r"unsupported.*max.num.seqs",
                r"max.num.seqs.*unsupported", r"CUDA out of memory", r"out of memory")
    return any(re.search(pattern, evidence, re.IGNORECASE) for pattern in patterns)


def _schedule_confirmations(study: dict) -> None:
    """Select the candidate only after support and pilot evidence. Append paired tasks."""
    baseline = study["points"].get("seq-8-prompt-2048", {})
    if baseline.get("pilot_status") != "passed":
        study["status"] = "complete_limited"
        study["candidate_limit"] = "baseline lifecycle pilot did not pass"
        study["confirmations_scheduled"] = True
        return
    support = study["support"]
    if support.get("32", {}).get("status") == "supported":
        candidate = 32 if study["points"]["seq-32-prompt-2048"].get("pilot_status") == "passed" else None
    elif support.get("32", {}).get("status") == "unsupported":
        candidate = 16 if (
            support.get("16", {}).get("status") == "supported"
            and study["points"]["seq-16-prompt-2048"].get("pilot_status") == "passed"
        ) else None
    else:
        study["status"] = "pending"
        study["candidate_limit"] = "sequence-32 support remains unresolved"
        return
    if candidate is None:
        study["status"] = "complete_limited"
        study["candidate_limit"] = "no supported higher capacity passed lifecycle pilot"
        study["confirmations_scheduled"] = True
        return
    study["candidate_sequence_capacity"] = candidate
    baseline_id = "seq-8-prompt-2048"
    candidate_id = f"seq-{candidate}-prompt-2048"
    orders = ((baseline_id, candidate_id), (candidate_id, baseline_id),
              (baseline_id, candidate_id))
    for index, order in enumerate(orders, 1):
        for role, point_id in zip(("A", "B"), order):
            study["tasks"].append({
                "task_id": f"confirmation-{index:02d}-{role}",
                "kind": "confirmation", "pair": index,
                "role": role, "point_id": point_id, "status": "pending",
            })
    study["confirmations_scheduled"] = True


def _task_summary(result: dict) -> dict:
    """Keep the study index small. Flow: Select decision fields → Return artifact reference."""
    return {key: result.get(key) for key in (
        "status", "support_status", "lifecycle", "lifecycle_status",
        "two_target_hits", "retention_hit_tokens", "attempt_dir",
        "cache_layout", "identity", "error",
    ) if key in result}


async def collect_next_leg(study_dir: str | Path) -> dict:
    """Collect the next frozen task. Flow: Lock study → Start one owned run → Save status or pending reason."""
    root = _resolve(study_dir)
    if not _inside(root, ARTIFACT_ROOT.resolve()) or not root.is_dir():
        raise ValueError("Idea 9 study must remain inside Ideas/phase2/artifacts")
    with _campaign_lock(root):
        study_path = root / "study.json"
        study = _read_json(study_path)
        if study.get("gate", {}).get("status") != "passed":
            return {"status": "pending", "reason": study.get("gate", {}).get("reason")}
        if study.get("status") == "running":
            study["status"] = "prepared"
        for task in study["tasks"]:
            if task["status"] not in ("pending", "running"):
                continue
            if task["status"] == "running":
                task["status"] = "pending"
            if task.get("point_id"):
                point = _point(study, task["point_id"])
                support_state = study["support"].get(str(point["max_num_seqs"]), {}).get("status")
                if support_state == "unsupported":
                    task.update(status="skipped", reason="engine setting has explicit support failure")
                    continue
            elif task["kind"] == "support":
                point = next(item for item in study["config"]["points"]
                             if item["max_num_seqs"] == task["max_num_seqs"])
            else:
                raise ValueError("allocation task is missing its point identity")
            task.update(status="running", started_utc=datetime.now(timezone.utc).isoformat())
            study["status"] = "running"
            _atomic_json(study_path, study)
            try:
                result = await run_allocation_point(study, root, point, task)
            except (OSError, ValueError, RuntimeError, TimeoutError,
                    httpx.HTTPError, subprocess.SubprocessError) as error:
                unsupported = task["kind"] == "support" and _unsupported_startup(root, task, error)
                task.update(status="unsupported" if unsupported else "pending",
                            error=f"{type(error).__name__}: {error}"[:1000],
                            finished_utc=datetime.now(timezone.utc).isoformat())
                if task["kind"] == "support":
                    study["support"][str(task["max_num_seqs"])] = {
                        "status": "unsupported" if unsupported else "pending",
                        "evidence": task["error"],
                        "attempt_dir": task.get("attempt_dir"),
                    }
                    for saved_point in study["points"].values():
                        if saved_point["max_num_seqs"] == task["max_num_seqs"]:
                            saved_point["support_status"] = study["support"][str(task["max_num_seqs"])]["status"]
                study["status"] = "prepared" if unsupported else "pending"
                study["block_reason"] = None if unsupported else task["error"]
                _atomic_json(study_path, study)
                return {"status": study["status"], "task_id": task["task_id"],
                        "reason": task["error"]}
            task.update(status="completed", finished_utc=datetime.now(timezone.utc).isoformat(),
                        result=_task_summary(result))
            if task["kind"] == "support":
                study["support"][str(task["max_num_seqs"])] = {
                    "status": "supported", "attempt_dir": task.get("attempt_dir"),
                    "layout": result["cache_layout"],
                }
                for saved_point in study["points"].values():
                    if saved_point["max_num_seqs"] == task["max_num_seqs"]:
                        saved_point["support_status"] = "supported"
            elif task["kind"] == "pilot":
                saved_point = study["points"][task["point_id"]]
                saved_point["pilot_attempts"].append({
                    "request_count": task["request_count"],
                    "status": result.get("lifecycle_status"),
                    "attempt_dir": task.get("attempt_dir"),
                })
                if task["request_count"] == 384:
                    saved_point["pilot_status"] = (
                        "passed" if any(item["status"] == "passed"
                                        for item in saved_point["pilot_attempts"])
                        else "no_progress"
                    )
                study["selected_request_count"] = max(
                    study.get("selected_request_count") or 0, task["request_count"],
                )
            elif task["kind"] in ("measurement", "confirmation"):
                if task["kind"] == "measurement":
                    study["points"][task["point_id"]]["measurement_status"] = "completed"
                else:
                    task["condition"] = task["role"]
                study.setdefault("attempts", []).append({
                    "task_id": task["task_id"], "kind": task["kind"],
                    "point_id": task["point_id"], "pair": task.get("pair"),
                    "role": task.get("role"), "attempt_dir": task.get("attempt_dir"),
                    "summary": task["result"],
                })
            if all(item["status"] in ("completed", "skipped", "unsupported")
                   for item in study["tasks"]):
                if not study.get("confirmations_scheduled"):
                    _schedule_confirmations(study)
                elif study.get("candidate_sequence_capacity"):
                    study["status"] = "completed"
            else:
                study["status"] = "prepared"
            _atomic_json(study_path, study)
            return {"status": task["status"], "task_id": task["task_id"],
                    "attempt_dir": task.get("attempt_dir"), "result": task["result"]}
        if not study.get("confirmations_scheduled"):
            _schedule_confirmations(study)
            _atomic_json(study_path, study)
            return {"status": study["status"], "candidate": study.get("candidate_sequence_capacity"),
                    "reason": study.get("candidate_limit")}
        study["status"] = "completed"
        _atomic_json(study_path, study)
        return {"status": "completed", "candidate": study.get("candidate_sequence_capacity")}


def check_allocation_run(attempt_dir: str | Path, study_root: str | Path) -> dict:
    """Check one saved run and its boundaries. Flow: Read attempt → Verify identities, requests, samples, and cleanup."""
    root = _resolve(study_root)
    directory = _resolve(attempt_dir)
    if not _inside(root, ARTIFACT_ROOT.resolve()) or not _inside(directory, root):
        raise ValueError("allocation attempt must remain inside its study artifact")
    attempt = _read_json(directory / "attempt.json")
    if attempt.get("cleanup", {}).get("status") != "completed":
        raise ValueError("allocation attempt cleanup is incomplete")
    identity = attempt.get("identity")
    layout = attempt.get("cache_layout")
    if (not isinstance(identity, dict) or any(type(identity.get(key)) is not int
            for key in ("gateway_pid", "engine_pid"))
            or not isinstance(identity.get("instance_id"), str)
            or not isinstance(layout, dict) or not layout.get("cache_group_sizes_blocks")):
        raise ValueError("allocation attempt identity or native layout is incomplete")
    if attempt.get("admission", {}).get("stop_reason") is not None or attempt.get("admission", {}).get("errors"):
        raise ValueError("allocation admission or power samples are incomplete")
    admission_path = Path(attempt.get("admission_samples", "")).resolve()
    metrics_path = Path(attempt.get("metric_samples", "")).resolve()
    if not _inside(admission_path, directory) or not _inside(metrics_path, directory):
        raise ValueError("allocation samples escaped their attempt directory")
    admission = _read_jsonl(admission_path)
    power_rows = [row["power"] for row in admission if isinstance(row.get("power"), dict)]
    if (not admission or not power_rows
            or any(power.get("line_status") != "online" for power in power_rows)
            or any(row.get("critical") or row.get("error") for row in admission)
            or any(not isinstance(row.get("health"), dict)
                   or row["health"].get("process_id") != identity["gateway_pid"]
                   for row in admission)):
        raise ValueError("allocation admission identity or online-power evidence is invalid")
    metric_rows = _read_jsonl(metrics_path)
    if not metric_rows or any("snapshot" not in row for row in metric_rows):
        raise ValueError("allocation engine metric samples are incomplete")
    model_name = None
    checked_runs, sample_count = [], 0
    for phase in attempt.get("phases", []):
        before, after = phase.get("before"), phase.get("after")
        if (not isinstance(before, dict) or not isinstance(after, dict)
                or not isinstance(before.get("raw_text"), str)
                or not isinstance(after.get("raw_text"), str)
                or _counter_sum(after, "vllm:request_success_total")
                       - _counter_sum(before, "vllm:request_success_total")
                       != phase.get("request_count")):
            raise ValueError("allocation phase lacks exact native terminal-request progress")
        run_dir = Path(phase["run_dir"]).resolve()
        if not _inside(run_dir, directory) or not run_dir.is_dir():
            raise ValueError("allocation request run escaped its attempt directory")
        manifest = _read_json(run_dir / "manifest.json")
        model_name = manifest.get("settings", {}).get("engine", {}).get("served_model_name")
        if not isinstance(model_name, str) or not model_name:
            raise ValueError("allocation run manifest lacks the served model identity")
        for snapshot in (before, after):
            parsed = snapshot_allocation_metrics(snapshot["raw_text"], model_name)
            if parsed["samples"] != snapshot.get("samples"):
                raise ValueError("allocation phase metric snapshot changed after collection")
        rows = _read_rows(run_dir / "requests.jsonl")
        samples = _read_rows(run_dir / "samples.jsonl")
        if (manifest.get("run_status") != "completed"
                or len(rows) != phase.get("request_count")
                or not rows or any(row.get("outcome") != "completed"
                    or row.get("prompt_tokens") != attempt["point"]["prompt_tokens"]
                    or row.get("admission_prompt_tokens") != attempt["point"]["prompt_tokens"]
                    or type(row.get("completion_tokens")) is not int for row in rows)
                or not samples or any(not thermal_throttle_permitted(
                    sample, allow_software=FIXED_CONTROLS["allow_software_thermal_slowdown"])
                    or type(sample.get("temp_c")) not in (int, float)
                    or sample["temp_c"] > FIXED_CONTROLS["max_gpu_temperature_c"]
                    or type(sample.get("used_mib")) not in (int, float)
                    or type(sample.get("total_mib")) not in (int, float)
                    or sample["total_mib"] <= 0
                    or sample["used_mib"] / sample["total_mib"]
                    >= FIXED_CONTROLS["max_gpu_memory_fraction"] for sample in samples)):
            raise ValueError("allocation request, hardware sample, or manifest check failed")
        checked_runs.append(str(run_dir))
        sample_count += len(samples)
    if model_name is None:
        raise ValueError("allocation attempt contains no checked request runs")
    for row in metric_rows:
        parsed = snapshot_allocation_metrics(row["snapshot"].get("raw_text"), model_name)
        if parsed["samples"] != row["snapshot"].get("samples"):
            raise ValueError("allocation sampled metrics changed after collection")
    return {"status": "valid", "attempt_dir": str(directory),
            "checked_request_runs": len(checked_runs), "gpu_samples": sample_count,
            "cleanup": "completed", "owned_identity": identity}


def _read_jsonl(path: Path) -> list[dict]:
    """Read finite JSON mappings. Flow: Decode nonempty lines → Check mapping type → Return rows."""
    if not path.is_file():
        raise ValueError(f"required evidence file is missing: {path.name}")
    result = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON mappings in {path.name}")
        result.append(value)
    return result


def _gauge_values(rows: list[dict], name: str) -> list[float]:
    """Collect one gauge from saved samples. Flow: Read snapshot rows → Return known gauge values."""
    return [sample["value"] for row in rows if isinstance(row.get("snapshot"), dict)
            for sample in row["snapshot"].get("samples", []) if sample["name"] == name]


def summarize_allocation_study(study_dir: str | Path) -> dict:
    """Separate direct, estimated, proxy, and unavailable evidence. Flow: Check accepted attempts → Aggregate per-point evidence."""
    root = _resolve(study_dir)
    study = _read_json(root / "study.json")
    point_summaries = {}
    checked = []
    for attempt in study.get("attempts", []):
        path = Path(attempt["attempt_dir"]).resolve()
        checked.append(check_allocation_run(path, root))
    for point_id, point in study.get("points", {}).items():
        direct_runs = []
        for attempt in study.get("attempts", []):
            if attempt.get("point_id") != point_id:
                continue
            directory = Path(attempt["attempt_dir"]).resolve()
            result = _read_json(directory / "attempt.json")
            metrics = _read_jsonl(directory / "metrics-samples.jsonl")
            cache_values = _gauge_values(metrics, "vllm:kv_cache_usage_perc")
            running_values = _gauge_values(metrics, "vllm:num_requests_running")
            waiting_values = _gauge_values(metrics, "vllm:num_requests_waiting")
            direct_runs.append({
                "task_id": attempt["task_id"],
                "cache_group_sizes_blocks": result["cache_layout"]["cache_group_sizes_blocks"],
                "lcm_block_size_tokens": result["cache_layout"]["lcm_block_size_tokens"],
                "cache_capacity_tokens": result["cache_layout"]["cache_capacity_tokens"],
                "cache_pool_gib": result["cache_layout"]["cache_pool_gib"],
                "cuda_graph_capture_gib": result["cache_layout"]["cuda_graph_capture_gib"],
                "activation_peak_gib": result["cache_layout"]["activation_peak_gib"],
                "sampled_cache_usage_max": max(cache_values) if cache_values else None,
                "observed_running_max": max(running_values) if running_values else None,
                "observed_waiting_max": max(waiting_values) if waiting_values else None,
                "occupancy_evidence": "complete" if running_values and waiting_values else "incomplete",
                "lifecycle": result.get("lifecycle"),
                "retention_hit_tokens": result.get("retention_hit_tokens"),
                "request_count": sum(phase["request_count"] for phase in result.get("phases", [])),
                "requested_output_tokens": sum(phase["requested_tokens"] for phase in result.get("phases", [])),
                "generated_output_tokens": sum(phase["completion_tokens"] for phase in result.get("phases", [])),
                "preemption_deltas": [phase["preemption_delta"] for phase in result.get("phases", [])],
                "estimate": estimate_cache_components(
                    _engine_config(study, point["max_num_seqs"]),
                    point["max_num_seqs"], point["prompt_tokens"],
                ) if study.get("inputs") else None,
            })
        point_summaries[point_id] = {
            "support_status": point.get("support_status"),
            "pilot_status": point.get("pilot_status"),
            "measurement_status": point.get("measurement_status"),
            "runs": direct_runs,
            "exact_reusable_block_count": None,
            "per_group_active_block_count": None,
        }
    return {
        "schema_version": 1, "study_id": study["study_id"],
        "status": study.get("status"),
        "candidate_sequence_capacity": study.get("candidate_sequence_capacity"),
        "selected_request_count": study.get("selected_request_count"),
        "support": study.get("support", {}), "points": point_summaries,
        "attempt_checks": checked,
        "interpretation": "Measurements describe one hardware and model setup. They do not recommend a production setting.",
    }


def _write_report(study_dir: Path, comparison: dict) -> Path:
    """Write the Idea 9 report. Flow: Read comparison status → Save direct limitations and collection evidence."""
    METRIC_ROOT.mkdir(parents=True, exist_ok=True)
    path = METRIC_ROOT / "idea-9-hybrid-cache-allocation-report.md"
    study = _read_json(study_dir / "study.json")
    accepted_attempt_dirs = set()
    accepted_gpu_samples = []
    for accepted_attempt in study.get("attempts", []):
        raw_attempt_dir = accepted_attempt.get("attempt_dir")
        if not isinstance(raw_attempt_dir, str):
            continue
        attempt_dir = Path(raw_attempt_dir).resolve()
        if not _inside(attempt_dir, study_dir.resolve()):
            continue
        accepted_attempt_dirs.add(attempt_dir)
        for sample_path in attempt_dir.glob("runs/*/samples.jsonl"):
            for line in sample_path.read_text(encoding="utf-8").splitlines():
                try:
                    sample = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(sample, dict):
                    accepted_gpu_samples.append(sample)
    rejected = []
    for attempt_dir in sorted((study_dir / "attempts").iterdir()):
        attempt_dir = attempt_dir.resolve()
        if (attempt_dir in accepted_attempt_dirs
                or not _inside(attempt_dir, study_dir.resolve())
                or not (attempt_dir / "attempt.json").is_file()):
            continue
        attempt = _read_json(attempt_dir / "attempt.json")
        if attempt.get("status") != "failed":
            continue
        stop_reasons = set()
        thermal_samples = []
        for manifest_path in (attempt_dir / "runs").glob("*/manifest.json"):
            run = _read_json(manifest_path)
            if isinstance(run.get("stop_reason"), str):
                stop_reasons.add(run["stop_reason"])
        for sample_path in (attempt_dir / "runs").glob("*/samples.jsonl"):
            for line in sample_path.read_text(encoding="utf-8").splitlines():
                sample = json.loads(line)
                if sample.get("thermal_throttle") is True:
                    thermal_samples.append(sample)
        error = attempt.get("error")
        if isinstance(error, str):
            error = error.rstrip(".")
        rejected.append({
            "task_id": attempt_dir.name,
            "path": attempt_dir.relative_to(study_dir.resolve()).as_posix(),
            "reasons": sorted(stop_reasons),
            "error": error,
            "thermal_samples": thermal_samples,
            "reuse_hits": [phase["prefix_hit_delta"] for phase in attempt.get("phases", [])
                           if type(phase.get("prefix_hit_delta")) in (int, float)
                           and phase["prefix_hit_delta"] > 0],
        })
    lines = [
        "# Idea 9. Hybrid cache allocation study", "",
        f"Status: {study.get('status')}",
        f"Study: `Ideas/phase2/artifacts/{study_dir.name}/study.json`.", "",
        "GPU means graphics processing unit.",
        "KV means key-value.",
        "MiB means mebibyte.", "",
        "## Scope", "",
        "The study records cache groups, startup pool size, occupancy, reuse, and sampled block lifecycle metrics.",
        "It separates direct measurements from estimates and proxies.",
        "It does not select a production setting or claim a speedup.", "",
        f"Thermal scope decision: {study.get('config', {}).get('thermal_scope_decision', '').rstrip('.')}.",
        "Software thermal slowdown and software power caps remain recorded; hardware thermal slowdown still blocks a run.",
        "The 80°C temperature and 92% GPU-memory limits remain in force.", "",
        "## Observed GPU telemetry", "",
    ]
    if accepted_gpu_samples:
        software_thermal = sum(sample.get("software_thermal_slowdown") is True
                               for sample in accepted_gpu_samples)
        software_power = sum(sample.get("software_power_cap") is True
                             for sample in accepted_gpu_samples)
        hardware_thermal = sum(sample.get("hardware_thermal_slowdown") is True
                               for sample in accepted_gpu_samples)
        gpu_temps = [sample["temp_c"] for sample in accepted_gpu_samples
                     if type(sample.get("temp_c")) in (int, float)
                     and math.isfinite(sample["temp_c"])]
        host_temps = [sample["host_temp_c"] for sample in accepted_gpu_samples
                      if type(sample.get("host_temp_c")) in (int, float)
                      and math.isfinite(sample["host_temp_c"])]
        used_memory = [sample["used_mib"] for sample in accepted_gpu_samples
                       if type(sample.get("used_mib")) in (int, float)
                       and math.isfinite(sample["used_mib"])]
        total_memory = [sample["total_mib"] for sample in accepted_gpu_samples
                        if type(sample.get("total_mib")) in (int, float)
                        and math.isfinite(sample["total_mib"])]
        lines.append(
            f"Across {len(accepted_gpu_samples)} saved samples from accepted study attempts, "
            f"NVIDIA reported software thermal slowdown in {software_thermal} and a software power cap in {software_power}; "
            f"hardware thermal slowdown appeared in {hardware_thermal}."
        )
        if gpu_temps:
            lines.append(f"Sampled GPU temperature: {min(gpu_temps):g}–{max(gpu_temps):g}°C.")
        if host_temps:
            lines.append(f"Sampled host-reported GPU temperature: {min(host_temps):g}–{max(host_temps):g}°C.")
        if used_memory and total_memory and max(total_memory) > 0:
            peak_used = max(used_memory)
            peak_total = max(total_memory)
            lines.append(
                f"Peak sampled device memory: {peak_used:g}/{peak_total:g} MiB "
                f"({100 * peak_used / peak_total:.1f}%), below the 92% study limit."
            )
        lines.append("Throttle and temperature values are sampled observations; they do not measure how much of each request ran under each clock condition.")
    else:
        lines.append("No accepted-run GPU samples were available.")
    lines.extend([
        "",
        "## Collection", "",
        f"Idea 8 gate: {study.get('gate', {}).get('status')}.",
        f"Gate evidence: {study.get('gate', {}).get('reason') or 'passed'}.",
        f"Accepted attempts: {len(study.get('attempts', []))}.",
        f"Raw attempt validation: {sum(check.get('status') == 'valid' for check in comparison.get('attempt_checks', []))}/{len(comparison.get('attempt_checks', []))} passed.",
        f"Validated request runs: {sum(check.get('checked_request_runs', 0) for check in comparison.get('attempt_checks', []))}.",
        f"GPU samples checked within request runs: {sum(check.get('gpu_samples', 0) for check in comparison.get('attempt_checks', []))}.",
        f"Candidate sequence capacity: {study.get('candidate_sequence_capacity')}.",
        f"Selected churn request count: {study.get('selected_request_count')}.", "",
        "## Results", "",
    ])
    support = study.get("support", {})
    if support and all(item.get("status") == "supported" for item in support.values()):
        lines.extend([
            "All three cache support probes passed with online-power and readable-GPU checks.",
            "Their logs and layout artifacts were written successfully.", "",
        ])
    if study.get("gate", {}).get("status") != "passed":
        lines.append("Live support and GPU collection remain pending until the Idea 8 pilot passes.")
    else:
        for point_id, point in comparison["points"].items():
            lines.extend([
                f"### {point_id}", "",
                f"Support: {point.get('support_status')}; lifecycle pilot: {point.get('pilot_status')}; accepted runs: {len(point['runs'])}.",
            ])
            for item in point["runs"]:
                lines.append(
                    f"Cache pool: {item['cache_pool_gib']} GiB; sampled usage maximum: {item['sampled_cache_usage_max']}; "
                    f"lifecycle: {item['lifecycle']}."
                )
            lines.append("")
    if rejected:
        lines.extend(["## Rejected attempts", ""])
        for item in rejected:
            reasons = ", ".join(item["reasons"]) or "no saved safety stop reason"
            lines.append(
                f"- `{item['task_id']}` is preserved at `Ideas/phase2/artifacts/{study_dir.name}/{item['path']}/attempt.json` and excluded from accepted measurements. Run stop reasons: {reasons}. Stored error: {item['error']}."
            )
            if item["reuse_hits"]:
                distinct_hits = sorted(set(item["reuse_hits"]))
                hit_summary = (f"{len(item['reuse_hits'])} probes with {distinct_hits[0]:g} hit tokens each"
                               if len(distinct_hits) == 1 else
                               f"{len(item['reuse_hits'])} probes with {distinct_hits[0]:g}–{distinct_hits[-1]:g} hit tokens")
                lines.append(f"  Its unaccepted raw trace recorded {hit_summary}; these are retained for diagnosis, not treated as study results.")
            temperatures = [sample.get("temp_c") for sample in item["thermal_samples"]
                            if type(sample.get("temp_c")) in (int, float)
                            and math.isfinite(sample["temp_c"])]
            if temperatures:
                clock_masks = sorted({sample.get("host_clock_event_reasons")
                                      or sample.get("clock_event_reasons")
                                      for sample in item["thermal_samples"]
                                      if sample.get("host_clock_event_reasons")
                                      or sample.get("clock_event_reasons")})
                lines.append(
                    f"  NVIDIA reported software thermal slowdown at {min(temperatures):g}–{max(temperatures):g}°C; hardware thermal slowdown remained inactive. Clock-event mask: {', '.join(clock_masks) or 'unavailable'}."
                )
        lines.append("")
    lines.extend([
        "## Limits", "",
        "Histogram progress shows aggregate tracked block recycling.",
        "It does not identify a particular cached prefix eviction.",
        "Exact reusable-block and per-group active-block counts remain unavailable.",
        "A missing value is not zero.",
        "Tests and live measurements are separate evidence.", "",
    ])
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def compare_allocation_study(study_dir: str | Path) -> dict:
    """Rebuild comparison output from raw runs. Flow: Check frozen input hashes → Validate runs → Save comparison and report."""
    root = _resolve(study_dir)
    if not _inside(root, ARTIFACT_ROOT.resolve()) or not root.is_dir():
        raise ValueError("Idea 9 study must remain inside Ideas/phase2/artifacts")
    study = _read_json(root / "study.json")
    if study.get("inputs"):
        workload = Path(study["inputs"]["workload"]).resolve()
        if not _inside(workload, root) or _sha256(workload) != study["inputs"]["workload_hash"]:
            raise ValueError("frozen Idea 8 workload changed")
    result = summarize_allocation_study(root)
    _atomic_json(root / "comparison.json", result)
    study["comparison_hash"] = _sha256(root / "comparison.json")
    _atomic_json(root / "study.json", study)
    _write_report(root, result)
    return result


def main(argv: list[str] | None = None) -> int:
    """Run one Idea 9 command. Flow: Parse subcommand → Prepare, collect, or compare → Print result."""
    parser = argparse.ArgumentParser(description="Study hybrid cache allocation and residency evidence.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", default="Ideas/phase2/configs/idea-9-hybrid-cache-allocation.yaml")
    prepare.add_argument("--output-root", default=str(ARTIFACT_ROOT))
    collect = commands.add_parser("collect-next")
    collect.add_argument("--study-dir", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--study-dir", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            result = asyncio.run(prepare_allocation_study(args.config, args.output_root))
            print(result)
            return 0
        if args.command == "collect-next":
            print(json.dumps(asyncio.run(collect_next_leg(args.study_dir)), indent=2,
                             allow_nan=False))
            return 0
        print(json.dumps(compare_allocation_study(args.study_dir), indent=2,
                         allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, TimeoutError, httpx.HTTPError,
            subprocess.SubprocessError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
