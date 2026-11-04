"""Measure chunked-prefill budgets with unique mixed-arrival requests."""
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
import subprocess
import time
import uuid

import yaml

from benchmark.capacity_suite import (
    _count_cases,
    _hardware_conditions,
    _read_rows,
    _running_identity,
    _safe_boundary_conditions,
    _safe_gpu_sample,
    _settings,
    sample_admission,
)
from benchmark.idea_suite import identity, load_suite, read_json, summarize_run
from benchmark.metrics import latency_summary, throughput
from benchmark.runner import BenchmarkClient, load_experiment_config, run_experiment, warmup
from inference.config import ROOT, load_service_config
from runtimes.settings import build_launch_spec
from runtimes.vllm.readback import read_vllm_scheduler_settings
from telemetry.environment import hash_config

PHASE2 = ROOT / "Ideas" / "phase2"
ARTIFACT_ROOT = PHASE2 / "artifacts"
MAX_CONFIG_BYTES = 1024 * 1024
PROTOCOL = {
    "version": 1,
    "arrival": "Measured suites use five drained mixed waves; calibration pilots use one wave.",
    "cache_policy": "Two disjoint warmups; unique measured prefixes; zero prefix-hit tokens.",
    "timing": "Client stream timestamps; chunk gaps are not exact token gaps.",
}
CONFIG_FIELDS = {
    "version", "source_suite", "seed", "decode_case_id", "long_prompt_case_id",
    "waves", "decode_per_wave", "long_prompt_per_wave", "decode_prompt_max_tokens",
    "long_prompt_min_tokens", "long_prompt_max_tokens", "reference_budget_tokens",
    "context_limit_tokens", "decode_output_tokens", "long_prompt_output_tokens",
    "priority", "arrival_rate_rps", "arrival_duration_s", "request_timeout_s",
    "suite_timeout_s", "warmup_requests", "sample_interval_s",
    "admission_sample_interval_s", "power_sample_interval_s", "health_timeout_s",
    "health_max_bytes", "max_gpu_temperature_c", "max_gpu_memory_fraction",
}
FROZEN_FIELDS = {
    "version", "source_suite", "source_hash", "controls", "cases", "waves",
    "warmup_cases",
}


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _contained_file(path: str | Path, root: Path, description: str) -> Path:
    resolved, boundary = Path(path).resolve(), Path(root).resolve()
    if not _inside(resolved, boundary) or not resolved.is_file():
        raise ValueError(f"{description} must remain inside its campaign")
    return resolved


def _schedule_hash(controls: dict, *, pilot: bool, rate: float) -> str:
    return hash_config({"controls": controls, "protocol": PROTOCOL,
                        "pilot": pilot, "arrival_rate_rps": rate})


def _check_source_identity(workload: dict, root: Path) -> None:
    source_path = _resolve(workload["source_suite"])
    if (not source_path.is_file()
            or not any(_inside(source_path, boundary)
                       for boundary in (Path(root).resolve(), ROOT.resolve()))
            or hashlib.sha256(source_path.read_bytes()).hexdigest() != workload["source_hash"]):
        raise ValueError("prefill source suite is missing, escaped, or changed")


def _check_native_counts(workload: dict, rows: list[dict]) -> dict[str, dict]:
    cases = [*workload["cases"], *workload["warmup_cases"]]
    ids = {case["case_id"] for case in cases}
    if (not isinstance(rows, list) or len(rows) != len(cases)
            or any(not isinstance(row, dict) or not isinstance(row.get("case_id"), str)
                   for row in rows)
            or len({row["case_id"] for row in rows}) != len(cases)):
        raise ValueError("native tokenizer coverage must include forty cases and two warmups")
    tokens = {row["case_id"]: row for row in rows}
    if set(tokens) != ids:
        raise ValueError("native tokenizer identities differ from the frozen workload")
    controls = workload["controls"]
    for case in cases:
        count = tokens[case["case_id"]]
        prompt_tokens = count.get("prompt_tokens")
        if (type(prompt_tokens) is not int or prompt_tokens < 0
                or type(count.get("requested_output_tokens")) is not int
                or count["requested_output_tokens"] != case["max_tokens"]
                or type(count.get("context_tokens")) is not int
                or count["context_tokens"] != prompt_tokens + case["max_tokens"]
                or count["context_tokens"] > controls["context_limit_tokens"]):
            raise ValueError("native tokenizer count exceeds its frozen context or output limit")
        is_decode = case["role"] == "decode" or case["case_id"] == "warmup-decode"
        if is_decode:
            if prompt_tokens > controls["decode_prompt_max_tokens"]:
                raise ValueError("decode or warmup prompt exceeds its native token limit")
        elif not (controls["long_prompt_min_tokens"] <= prompt_tokens
                  <= controls["long_prompt_max_tokens"]
                  and prompt_tokens > controls["reference_budget_tokens"]):
            raise ValueError("long prompt is outside its native token range")
    return tokens


async def _within(awaitable, deadline: float):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        close = getattr(awaitable, "close", None)
        if close is not None:
            close()
        raise asyncio.TimeoutError("prefill suite exceeded its 600 second bound")
    return await asyncio.wait_for(awaitable, timeout=remaining)


async def _cancel_and_join(tasks, stop: asyncio.Event | None = None,
                          timeout_s: float = 10.0) -> None:
    if stop is not None:
        stop.set()
    tasks = tuple(tasks)
    for task in tasks:
        if not task.done():
            task.cancel()
    done, pending = await asyncio.wait(tasks, timeout=timeout_s)
    for task in done:
        try:
            task.exception()
        except asyncio.CancelledError:
            pass
    if pending:
        raise RuntimeError("prefill runner and sampler did not stop within cleanup bound")


def _read_yaml(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) > MAX_CONFIG_BYTES:
        raise ValueError("prefill configuration exceeds one mebibyte")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError("prefill configuration must contain a mapping")
    return value


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _check_controls(controls: dict) -> None:
    if not isinstance(controls, dict) or set(controls) != CONFIG_FIELDS - {"version", "source_suite"}:
        raise ValueError("prefill controls have an invalid schema")
    integer_limits = {
        "waves": 5, "decode_per_wave": 6, "long_prompt_per_wave": 2,
        "decode_prompt_max_tokens": 128, "long_prompt_min_tokens": 3000,
        "long_prompt_max_tokens": 3500, "reference_budget_tokens": 2048,
        "context_limit_tokens": 4096, "decode_output_tokens": 256,
        "long_prompt_output_tokens": 32, "priority": 1, "warmup_requests": 2,
        "health_max_bytes": 65536,
    }
    for name, expected in integer_limits.items():
        if type(controls.get(name)) is not int or controls[name] != expected:
            raise ValueError(f"prefill control {name} must equal {expected}")
    for name, expected in (
        ("arrival_rate_rps", 10.0), ("arrival_duration_s", 2.0),
        ("request_timeout_s", 90.0), ("suite_timeout_s", 600.0),
        ("sample_interval_s", 0.5), ("admission_sample_interval_s", 1.0),
        ("power_sample_interval_s", 10.0), ("health_timeout_s", 2.0),
        ("max_gpu_temperature_c", 80.0), ("max_gpu_memory_fraction", 0.92),
    ):
        value = controls.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value != expected:
            raise ValueError(f"prefill control {name} must equal {expected}")
    if type(controls.get("seed")) is not int or not 0 <= controls["seed"] <= 2**32 - 1:
        raise ValueError("prefill seed must be from zero to 4294967295")
    if controls.get("decode_case_id") != "short-prefill-long-decode":
        raise ValueError("prefill decode source case is invalid")
    if controls.get("long_prompt_case_id") != "long-prefill-short-answer":
        raise ValueError("prefill long-prompt source case is invalid")


def _build_workload(source_suite: str, source_hash: str, controls: dict,
                    source_cases: list[dict]) -> dict:
    by_id = {case["case_id"]: case for case in source_cases}
    try:
        decode_source = by_id[controls["decode_case_id"]]
        long_source = by_id[controls["long_prompt_case_id"]]
    except KeyError as error:
        raise ValueError("source suite does not contain both Idea 7 cases") from error

    def variant(case_id: str, source: dict, role: str, wave: int, index: int,
                max_tokens: int) -> dict:
        marker = f"[pf-{controls['seed']:08x}-{role[0]}-{wave:02d}-{index:02d}]"
        return {"case_id": case_id, "prompt": marker + "\n" + source["prompt"],
                "max_tokens": max_tokens, "priority": controls["priority"],
                "prefix_group": None, "role": role, "wave": wave}

    cases, waves = [], []
    for wave in range(1, controls["waves"] + 1):
        ids = []
        for index in range(1, controls["decode_per_wave"] + 1):
            case_id = f"w{wave:02d}-decode-{index:02d}"
            case = variant(case_id, decode_source, "decode", wave, index,
                           controls["decode_output_tokens"])
            cases.append(case)
            ids.append(case_id)
        for index in range(1, controls["long_prompt_per_wave"] + 1):
            case_id = f"w{wave:02d}-long-{index:02d}"
            case = variant(case_id, long_source, "long_prompt", wave, index,
                           controls["long_prompt_output_tokens"])
            cases.append(case)
            ids.append(case_id)
        waves.append(ids)
    warmup_cases = [
        variant("warmup-decode", decode_source, "warmup", 0, 1,
                controls["decode_output_tokens"]),
        variant("warmup-long", long_source, "warmup", 0, 2,
                controls["long_prompt_output_tokens"]),
    ]
    workload = {"version": 1, "source_suite": source_suite,
                "source_hash": source_hash, "controls": controls,
                "cases": cases, "waves": waves, "warmup_cases": warmup_cases}
    _check_frozen(workload)
    return workload


def _check_frozen(workload: dict) -> None:
    if not isinstance(workload, dict) or set(workload) != FROZEN_FIELDS:
        raise ValueError("frozen prefill workload has an invalid schema")
    if type(workload.get("version")) is not int or workload["version"] != 1:
        raise ValueError("prefill workload version must be 1")
    source_hash = workload.get("source_hash")
    if (not isinstance(source_hash, str) or len(source_hash) != 64
            or any(value not in "0123456789abcdef" for value in source_hash)):
        raise ValueError("prefill source hash must be a SHA256 value")
    if not isinstance(workload.get("source_suite"), str) or not workload["source_suite"].strip():
        raise ValueError("prefill source suite must contain a path")
    _check_controls(workload.get("controls"))
    cases = workload.get("cases")
    waves = workload.get("waves")
    warmups = workload.get("warmup_cases")
    expected_count = workload["controls"]["waves"] * (
        workload["controls"]["decode_per_wave"]
        + workload["controls"]["long_prompt_per_wave"])
    if not isinstance(cases, list) or len(cases) != expected_count:
        raise ValueError("prefill workload must contain forty measured cases")
    if not isinstance(waves, list) or len(waves) != workload["controls"]["waves"]:
        raise ValueError("prefill workload must contain five waves")
    if not isinstance(warmups, list) or len(warmups) != 2:
        raise ValueError("prefill workload must contain two warmup cases")
    ids, prompts, markers = set(), set(), set()
    for case in [*cases, *warmups]:
        if (not isinstance(case, dict)
                or set(case) != {"case_id", "prompt", "max_tokens", "priority",
                                 "prefix_group", "role", "wave"}
                or not isinstance(case["case_id"], str) or not case["case_id"]
                or case["case_id"] in ids or not isinstance(case["prompt"], str)
                or not case["prompt"].strip()
                or type(case["priority"]) is not int or case["priority"] != 1
                or type(case["max_tokens"]) is not int or case["max_tokens"] <= 0
                or case["role"] not in ("decode", "long_prompt", "warmup")
                or type(case["wave"]) is not int or case["wave"] < 0
                or case["prefix_group"] is not None):
            raise ValueError("prefill case identity, prompt, or fields are invalid")
        if case["prompt"] in prompts:
            raise ValueError("prefill prompts must be unique")
        marker = case["prompt"].split("\n", 1)[0]
        if not marker.startswith("[pf-") or marker in markers:
            raise ValueError("prefill prompt markers must be unique and lead each prompt")
        ids.add(case["case_id"])
        prompts.add(case["prompt"])
        markers.add(marker)
    counts = Counter(case["role"] for case in cases)
    controls = workload["controls"]
    if counts != {"decode": 30, "long_prompt": 10}:
        raise ValueError("prefill workload role counts are invalid")
    by_id = {case["case_id"]: case for case in cases}
    for index, wave in enumerate(waves, 1):
        expected = [case["case_id"] for case in cases if case["wave"] == index]
        if (not isinstance(wave, list) or len(wave) != 8 or wave != expected
                or [by_id[case_id]["role"] for case_id in wave]
                != ["decode"] * 6 + ["long_prompt"] * 2):
            raise ValueError("each prefill wave must order six decode cases before two long prompts")
        for case_id in wave:
            if by_id[case_id]["wave"] != index:
                raise ValueError("prefill case wave does not match its wave list")
    if ({case["role"] for case in warmups} != {"warmup"}
            or any(case["wave"] != 0 for case in warmups)):
        raise ValueError("warmup cases must be disjoint from measured cases")
    for case in cases:
        expected_tokens = (controls["decode_output_tokens"] if case["role"] == "decode"
                           else controls["long_prompt_output_tokens"])
        if case["max_tokens"] != expected_tokens:
            raise ValueError("prefill output limit differs from its role")
    if any(case["role"] != "warmup" for case in warmups):
        raise ValueError("warmup cases must use the warmup role")
    if (warmups[0]["max_tokens"] != controls["decode_output_tokens"]
            or warmups[1]["max_tokens"] != controls["long_prompt_output_tokens"]):
        raise ValueError("warmup output limits differ from their source cases")


def load_prefill_workload(source: str | Path | dict) -> dict:
    """Expand or check the frozen Idea 7 workload mapping."""
    data = dict(source) if isinstance(source, dict) else _read_yaml(_resolve(source))
    if set(data) == FROZEN_FIELDS:
        _check_frozen(data)
        return data
    if set(data) != CONFIG_FIELDS or type(data.get("version")) is not int or data["version"] != 1:
        raise ValueError("prefill configuration has an invalid schema or version")
    source_suite = data.get("source_suite")
    if not isinstance(source_suite, str) or not source_suite.strip():
        raise ValueError("source_suite must contain a path")
    controls = {key: value for key, value in data.items()
                if key not in {"version", "source_suite"}}
    _check_controls(controls)
    suite_path = _resolve(source_suite)
    if not suite_path.is_file() or not _inside(suite_path, ROOT.resolve()):
        raise ValueError("source_suite must identify a repository file")
    suite = load_suite(suite_path)
    source_hash = hashlib.sha256(suite_path.read_bytes()).hexdigest()
    return _build_workload(str(suite_path), source_hash, controls, suite["expanded_cases"])


def resolve_prefill_settings(engine_cfg: dict, interpreter: str | Path) -> dict:
    """Resolve effective scheduler settings through the pinned vLLM environment."""
    if not isinstance(engine_cfg, dict):
        raise ValueError("engine settings must contain a mapping")
    selected = str(interpreter)
    command = [selected, "-I", "-c", _RESOLVER_SCRIPT,
               json.dumps(engine_cfg, allow_nan=False, separators=(",", ":"))]
    result = subprocess.run(command, capture_output=True, text=True, timeout=90, check=True)
    if len(result.stdout) > 65536:
        raise ValueError("scheduler resolver output exceeds 64 KiB")
    try:
        value = json.loads(result.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError) as error:
        raise ValueError("scheduler resolver did not return JSON settings") from error
    required = {"max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill"}
    if (not isinstance(value, dict) or set(value) != required
            or type(value["max_num_seqs"]) is not int or value["max_num_seqs"] < 1
            or type(value["max_num_batched_tokens"]) is not int
            or value["max_num_batched_tokens"] < value["max_num_seqs"]
            or type(value["enable_chunked_prefill"]) is not bool):
        raise ValueError("scheduler resolver returned invalid settings")
    return value


_RESOLVER_SCRIPT = r'''
import json
import sys
from importlib.metadata import version

if version("vllm") != "0.30.0":
    raise RuntimeError("scheduler resolver requires vLLM 0.30.0")

from vllm.engine.arg_utils import EngineArgs

cfg = json.loads(sys.argv[1])
args = EngineArgs(
    model=cfg["model_path"], dtype=cfg.get("dtype", "bfloat16"),
    gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
    max_model_len=cfg.get("max_model_len", 4096),
    tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
    max_num_seqs=cfg["max_num_seqs"],
    max_num_batched_tokens=cfg["max_num_batched_tokens"],
    enable_chunked_prefill=cfg["enable_chunked_prefill"],
    trust_remote_code=True,
)
scheduler = args.create_engine_config().scheduler_config
print(json.dumps({
    "max_num_seqs": scheduler.max_num_seqs,
    "max_num_batched_tokens": scheduler.max_num_batched_tokens,
    "enable_chunked_prefill": scheduler.enable_chunked_prefill,
}, allow_nan=False))
'''


def read_prefill_settings(service, process_id: int) -> dict:
    """Read live scheduler arguments and match them to the checked service."""
    if service.runtime != "vllm":
        raise ValueError("prefill scheduler readback requires vLLM")
    expected = {name: service.model.get(name) for name in (
        "max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill")}
    if (type(expected["max_num_seqs"]) is not int
            or type(expected["max_num_batched_tokens"]) is not int
            or type(expected["enable_chunked_prefill"]) is not bool):
        raise ValueError("service config must contain explicit prefill scheduler settings")
    actual = read_vllm_scheduler_settings(process_id)
    if actual != expected:
        raise RuntimeError("running scheduler settings differ from the service configuration")
    return actual


def _timeline(row: dict) -> list[float]:
    sent, first, total_ms, gaps = (row.get("sent_monotonic_s"),
                                    row.get("first_output_monotonic_s"),
                                    row.get("total_ms"), row.get("chunk_gaps_ms"))
    if (any(type(value) not in (int, float) or not math.isfinite(value)
            for value in (sent, first, total_ms)) or total_ms < 0
            or not isinstance(gaps, list)
            or any(type(value) not in (int, float) or not math.isfinite(value) or value < 0
                   for value in gaps)):
        raise ValueError("stream timestamps or chunk gaps are missing or invalid")
    terminal = sent + total_ms / 1000
    if not math.isfinite(terminal) or not sent <= first <= terminal:
        raise ValueError("first output lies outside the terminal boundary")
    times = [float(first)]
    for gap in gaps:
        next_time = times[-1] + gap / 1000
        if next_time < times[-1] or next_time > terminal:
            raise ValueError("stream output times are unordered or exceed the terminal boundary")
        times.append(next_time)
    return times


def _check_wave_overlap(rows: list[dict], cases: list[dict], rate_rps: float,
                        started_monotonic_s: float | None = None) -> dict:
    if (type(rate_rps) not in (int, float) or not math.isfinite(rate_rps)
            or rate_rps not in (5.0, 10.0, 20.0)):
        raise ValueError("prefill arrival rate is invalid")
    expected = {case["case_id"]: case for case in cases}
    actual = [row.get("case_id") for row in rows]
    if len(rows) != 8 or Counter(actual) != Counter(expected.keys()):
        raise ValueError("wave request coverage differs from its eight frozen cases")
    tolerance_ms = 1000 / rate_rps / 4
    by_id = {row["case_id"]: row for row in rows}
    first_scheduled = by_id[cases[0]["case_id"]].get("scheduled_monotonic_s")
    schedule_start = started_monotonic_s if started_monotonic_s is not None else first_scheduled
    if (type(schedule_start) not in (int, float) or not math.isfinite(schedule_start)):
        raise ValueError("wave schedule start is missing or invalid")
    for index, case in enumerate(cases):
        row = by_id[case["case_id"]]
        scheduled, sent = row.get("scheduled_monotonic_s"), row.get("sent_monotonic_s")
        if (type(scheduled) not in (int, float) or not math.isfinite(scheduled)
                or type(sent) not in (int, float) or not math.isfinite(sent)):
            raise ValueError("scheduled and sent monotonic times are required")
        total_ms = row.get("total_ms")
        if type(total_ms) not in (int, float) or not math.isfinite(total_ms) or total_ms < 0:
            raise ValueError("wave terminal duration is missing or invalid")
        expected_scheduled = schedule_start + index / rate_rps
        actual_late_ms = max(0.0, (sent - scheduled) * 1000)
        terminal = sent + total_ms / 1000
        finished = row.get("finished_monotonic_s")
        if (abs(scheduled - expected_scheduled) > 0.001
                or sent < scheduled - 0.001
                or type(row.get("late_send_ms")) not in (int, float)
                or not math.isfinite(row["late_send_ms"])
                or abs(row["late_send_ms"] - actual_late_ms) > 0.01
                or actual_late_ms > tolerance_ms
                or type(finished) not in (int, float) or not math.isfinite(finished)
                or not math.isfinite(terminal) or terminal > finished + 0.005):
            raise ValueError("wave schedule, late-send record, or terminal cleanup time is invalid")
    if any(row.get("outcome") != "completed" or row.get("response_completed") is not True
           or type(row.get("prompt_tokens")) is not int
           or row["prompt_tokens"] < 0
           or type(row.get("completion_tokens")) is not int
           or row["completion_tokens"] < 0
           or type(row.get("requested_output_tokens")) is not int
           or row["requested_output_tokens"] != expected[row["case_id"]]["max_tokens"]
           or row["completion_tokens"] > row["requested_output_tokens"]
           for row in rows):
        raise ValueError("wave lacks complete responses, usage, or on-time arrivals")
    roles = {case["case_id"]: case["role"] for case in cases}
    decoded = {case_id: _timeline(by_id[case_id]) for case_id in by_id
               if roles[case_id] == "decode"}
    probes = []
    for case in cases:
        if case["role"] != "long_prompt":
            continue
        row = by_id[case["case_id"]]
        prompt_sent = row.get("sent_monotonic_s")
        if type(prompt_sent) not in (int, float) or not math.isfinite(prompt_sent):
            raise ValueError("long-prompt send time is missing")
        _timeline(row)
        active = [case_id for case_id, times in decoded.items()
                  if times[0] < prompt_sent < times[-1]]
        if len(active) < 4:
            raise ValueError("long prompt overlaps fewer than four decode streams")
        probes.append({"case_id": case["case_id"], "active_decode_streams": active})
    return {"probes": probes, "overlap_valid": len(probes) == 2}


def summarize_prefill_runs(wave_runs: list[dict], workload: dict) -> dict:
    """Rebuild role metrics, overlap, and summed wave throughput."""
    _check_frozen(workload)
    if not isinstance(wave_runs, list) or not wave_runs:
        raise ValueError("prefill summary requires at least one measured wave")
    default_rate = workload["controls"]["arrival_rate_rps"]
    cases = {case["case_id"]: case for case in workload["cases"]}
    decode_gaps, decode_total, prompt_first, all_rows = [], [], [], []
    overlap, active_rates, total_output, active_duration = [], [], 0, 0.0
    for run in wave_runs:
        rows = run.get("rows")
        wave_number = run.get("wave")
        expected_cases = [cases[case_id] for case_id in workload["waves"][wave_number - 1]]
        wave = _check_wave_overlap(rows, expected_cases,
                                   run.get("arrival_rate_rps", default_rate),
                                   run.get("started_monotonic_s"))
        overlap.append(wave)
        started, finished = run.get("started_monotonic_s"), run.get("finished_monotonic_s")
        rate_result = throughput(rows, started, finished)
        if rate_result["completed_requests"] != 8 or rate_result["known_token_requests"] != 8:
            raise ValueError("wave throughput lacks eight completed requests with known output")
        active_rates.append(rate_result)
        total_output += sum(row["completion_tokens"] for row in rows)
        active_duration += rate_result["elapsed_s"]
        all_rows.extend(rows)
        for row in rows:
            role = cases[row["case_id"]]["role"]
            if role == "decode":
                gaps = row["chunk_gaps_ms"]
                if gaps:
                    decode_gaps.append(max(gaps))
                decode_total.append(row["total_ms"])
            else:
                prompt_first.append((row["first_output_monotonic_s"]
                                     - row["sent_monotonic_s"]) * 1000)
    if len(all_rows) != 8 * len(wave_runs):
        raise ValueError("prefill wave rows are duplicated or missing")
    if len(decode_gaps) != 6 * len(wave_runs) or len(decode_total) != 6 * len(wave_runs):
        raise ValueError("decode gap or terminal timing coverage is incomplete")
    if len(prompt_first) != 2 * len(wave_runs):
        raise ValueError("long-prompt first-output timing coverage is incomplete")
    first_started = min(run["started_monotonic_s"] for run in wave_runs)
    final_finished = max(run["finished_monotonic_s"] for run in wave_runs)
    first_started = wave_runs[0].get("suite_wall_started_monotonic_s", first_started)
    final_finished = wave_runs[-1].get("suite_wall_finished_monotonic_s", final_finished)
    if final_finished <= first_started:
        raise ValueError("suite wall window is invalid")
    wall_rate = total_output / (final_finished - first_started)
    values = {
        "long_prompt_first_output_ms": latency_summary(prompt_first, (50, 90)),
        "decode_max_chunk_gap_ms": latency_summary(decode_gaps, (50, 90)),
        "decode_total_ms": latency_summary(decode_total, (50, 90)),
        "active_wave_output_tokens_per_s": total_output / active_duration,
        "suite_wall_output_tokens_per_s": wall_rate,
        "output_tokens": total_output,
    }
    return {"wave_count": len(wave_runs), "request_count": len(all_rows),
            "overlap": overlap, "wave_throughput": active_rates,
            "metrics": values,
            "suite_wall_started_monotonic_s": first_started,
            "suite_wall_finished_monotonic_s": final_finished}


def _counter_values(snapshot, fragment: str) -> dict | None:
    if not isinstance(snapshot, list):
        return None
    result = {}
    for item in snapshot:
        if not isinstance(item, dict) or fragment not in str(item.get("name", "")):
            continue
        value = item.get("value")
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            return None
        key = (item.get("name"), item.get("labels"))
        if key in result:
            return None
        result[key] = value
    return result or None


def _counter_delta(manifest: dict, fragment: str) -> float | None:
    measurement = manifest.get("measurement", {})
    before = _counter_values(measurement.get("engine_metrics_before"), fragment)
    after = _counter_values(measurement.get("engine_metrics_after"), fragment)
    if before is None or after is None or set(before) != set(after):
        return None
    changes = [after[key] - before[key] for key in before]
    if any(value < 0 or not math.isfinite(value) for value in changes):
        return None
    return sum(changes)


def _check_admission(path: Path, gateway_pid: int) -> dict:
    samples = _read_rows(path)
    if not samples or any(sample.get("error") is not None or sample.get("critical") is not None
                          for sample in samples):
        raise ValueError("admission samples are missing or disrupted")
    health = [sample.get("health") for sample in samples]
    powers = [sample.get("power") for sample in samples if sample.get("power") is not None]
    if len(powers) < 2 or any(not isinstance(item, dict) or item.get("line_status") != "online"
                               for item in powers):
        raise ValueError("online power samples are incomplete")
    admission = []
    for item in health:
        if (not isinstance(item, dict) or item.get("process_id") != gateway_pid
                or item.get("ok") is not True or not isinstance(item.get("admission"), dict)):
            raise ValueError("health samples do not match the gateway process")
        state = item["admission"]
        if (state.get("max_in_flight") != 8 or state.get("max_queued") != 8
                or state.get("max_intake") != 16
                or state.get("max_tokens_in_flight") != 32768
                or type(state.get("queued")) is not int or state["queued"] != 0
                or type(state.get("in_flight")) is not int or not 0 <= state["in_flight"] <= 8
                or state.get("token_head_blocked") is not False
                or type(state.get("reserved_tokens_in_flight")) is not int
                or not 0 <= state["reserved_tokens_in_flight"] <= 32768):
            raise ValueError("admission queue or token-head-blocking evidence is invalid")
        admission.append(state)
    return {"samples": len(samples), "max_in_flight": max(row["in_flight"] for row in admission),
            "max_queued": max(row["queued"] for row in admission),
            "token_head_blocked_samples": sum(row["token_head_blocked"] for row in admission),
            "max_reserved_tokens": max(row["reserved_tokens_in_flight"] for row in admission),
            "power_samples": len(powers)}


def check_prefill_suite(directory: str | Path, campaign_root: str | Path | None = None) -> dict:
    """Check one suite and rebuild its measurements from contained raw records."""
    suite_dir = Path(directory).resolve()
    root = Path(campaign_root).resolve() if campaign_root else suite_dir
    if not _inside(suite_dir, root) or not suite_dir.is_dir():
        raise ValueError("prefill suite must remain inside its campaign")
    suite_path = suite_dir / "suite.json"
    if not _inside(suite_path.resolve(), root) or not suite_path.is_file():
        raise ValueError("prefill suite file must remain inside its campaign")
    suite = read_json(suite_path)
    if (type(suite.get("schema_version")) is not int or suite["schema_version"] != 1
            or suite.get("status") != "completed"):
        raise ValueError("prefill suite is incomplete")
    workload = load_prefill_workload(suite.get("workload", {}))
    _check_source_identity(workload, root)
    cases = workload["cases"]
    pilot = suite.get("pilot") is True
    if type(suite.get("pilot")) is not bool:
        raise ValueError("prefill pilot state must be a boolean")
    expected_waves = [1] if pilot else list(range(1, 6))
    rate = suite.get("arrival_rate_rps")
    if (type(rate) not in (int, float) or not math.isfinite(rate)
            or rate not in (5.0, 10.0, 20.0)
            or (not pilot and rate != workload["controls"]["arrival_rate_rps"])):
        raise ValueError("prefill suite cadence differs from its frozen workload")
    if suite.get("case_hash") != hash_config({"cases": cases, "waves": workload["waves"]}):
        raise ValueError("prefill workload hash differs from its frozen snapshot")
    if suite.get("schedule_hash") != _schedule_hash(
        workload["controls"], pilot=pilot, rate=rate):
        raise ValueError("prefill schedule hash differs from its protocol")
    runs = suite.get("runs")
    if not isinstance(runs, list) or [item.get("wave") for item in runs] != expected_waves:
        raise ValueError("prefill suite wave coverage is invalid")
    if not _safe_boundary_conditions(suite.get("conditions_before")) or not _safe_boundary_conditions(
        suite.get("conditions_after")
    ):
        raise ValueError("prefill boundary hardware evidence is missing or unsafe")
    before, after = suite.get("running_settings_before"), suite.get("running_settings_after")
    if (not isinstance(before, dict) or not isinstance(after, dict)
            or any(before.get(name) != after.get(name) for name in (
                "gateway_pid", "engine_pid", "instance_id", "scheduler_settings"))):
        raise ValueError("prefill service identity or settings changed during collection")
    resolved_settings = suite.get("resolved_scheduler_settings")
    saved_settings = suite.get("settings")
    engine_settings = saved_settings.get("engine") if isinstance(saved_settings, dict) else None
    requested_settings = ({name: engine_settings.get(name) for name in (
        "max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill")}
        if isinstance(engine_settings, dict) else None)
    if (not isinstance(resolved_settings, dict) or requested_settings is None
            or resolved_settings != before.get("scheduler_settings")
            or resolved_settings != after.get("scheduler_settings")
            or resolved_settings != requested_settings):
        raise ValueError("resolved scheduler settings differ from live collection evidence")
    tokens = _check_native_counts(workload, suite.get("native_token_counts"))
    run_summaries, wave_data = [], []
    for saved in runs:
        run_dir = Path(saved.get("directory", "")).resolve()
        admission_path = Path(saved.get("admission_samples", "")).resolve()
        if (not _inside(run_dir, root) or not run_dir.is_dir()
                or not _inside(admission_path, root) or not admission_path.is_file()):
            raise ValueError("prefill raw paths must remain inside the campaign")
        manifest_path = run_dir / "manifest.json"
        rows_path = run_dir / "requests.jsonl"
        samples_path = run_dir / "samples.jsonl"
        for path in (manifest_path, rows_path, samples_path, run_dir / "summary.json"):
            if not _inside(path.resolve(), root) or not path.is_file():
                raise ValueError("prefill raw files must remain inside the campaign")
        manifest = read_json(manifest_path)
        rows = _read_rows(rows_path)
        expected_cases = [case for case_id in workload["waves"][saved["wave"] - 1]
                          for case in cases if case["case_id"] == case_id]
        runner_cases = [{key: case[key] for key in (
            "case_id", "prompt", "max_tokens", "priority", "prefix_group")}
                        for case in expected_cases]
        if (manifest.get("workload") != runner_cases
                or manifest.get("workload_hash") != hash_config({"cases": runner_cases})
                or saved.get("workload_hash") != manifest.get("workload_hash")
                or manifest.get("mode") != "open_loop"
                or manifest.get("run_status") != "completed"
                or manifest.get("stop_reason") is not None):
            raise ValueError("prefill raw run does not match its frozen wave")
        if len(rows) != 8 or any(row.get("warmup") is not False for row in rows):
            raise ValueError("prefill wave must contain eight measured requests only")
        expected_ids = {case["case_id"] for case in expected_cases}
        if Counter(row.get("case_id") for row in rows) != Counter(expected_ids):
            raise ValueError("prefill wave request identity coverage is invalid")
        for case in expected_cases:
            count = tokens.get(case["case_id"])
            if (not isinstance(count, dict) or type(count.get("prompt_tokens")) is not int
                    or count["prompt_tokens"] < 0
                    or count.get("requested_output_tokens") != case["max_tokens"]
                    or count.get("context_tokens") != count["prompt_tokens"] + case["max_tokens"]):
                raise ValueError("prefill native token counts are incomplete")
            if (case["role"] == "decode"
                    and count["prompt_tokens"] > workload["controls"]["decode_prompt_max_tokens"]):
                raise ValueError("decode prompt exceeds its native token limit")
            if case["role"] == "long_prompt" and not (
                workload["controls"]["long_prompt_min_tokens"] <= count["prompt_tokens"]
                <= workload["controls"]["long_prompt_max_tokens"]
                and count["prompt_tokens"] > workload["controls"]["reference_budget_tokens"]
            ):
                raise ValueError("long prompt is outside its native token range")
        if any(row.get("prompt_tokens") != tokens[row["case_id"]]["prompt_tokens"]
               or row.get("admission_prompt_tokens") != row.get("prompt_tokens")
               or row.get("requested_output_tokens") != tokens[row["case_id"]]["requested_output_tokens"]
               or type(row.get("completion_tokens")) is not int
               or row["completion_tokens"] > row["requested_output_tokens"]
               or row.get("response_completed") is not True
               for row in rows):
            raise ValueError("prefill rows lack usage, prompt parity, or delivered responses")
        overlap = _check_wave_overlap(rows, expected_cases,
                                      suite.get("arrival_rate_rps", workload["controls"]["arrival_rate_rps"]),
                                      manifest.get("started_monotonic_s"))
        if any(row["finished_monotonic_s"] > manifest.get("finished_monotonic_s", float("nan")) + 0.005
               for row in rows):
            raise ValueError("request cleanup finished after its runner boundary")
        samples = _read_rows(samples_path)
        if not samples or any(not _safe_gpu_sample(sample) or sample.get("temp_c") > 80
                              or sample.get("thermal_throttle") is not False for sample in samples):
            raise ValueError("prefill GPU safety samples are missing or unsafe")
        admission = _check_admission(admission_path, before["gateway_pid"])
        hits = _counter_delta(manifest, "prefix_cache_hits")
        preemptions = _counter_delta(manifest, "num_preemptions")
        if hits is None or hits != 0:
            raise ValueError("prefill prefix-cache hit evidence is missing or nonzero")
        if preemptions is None or preemptions != 0:
            raise ValueError("prefill preemption evidence is missing or nonzero")
        summary = summarize_run(run_dir, runner_cases)
        if (summary["scheduled_count"] != 8
                or summary["metrics"]["outcomes"]["completed"] != 8
                or summary["metrics"]["prompt_tokens"]["known_requests"] != 8
                or summary["metrics"]["completion_tokens"]["known_requests"] != 8
                or summary["metrics"]["admission_parity"]["mismatches"] != 0):
            raise ValueError("prefill wave lacks complete usage or scheduled requests")
        run_summaries.append(summary)
        wave_data.append({"wave": saved["wave"], "rows": rows,
                          "started_monotonic_s": manifest.get("started_monotonic_s"),
                          "finished_monotonic_s": manifest.get("finished_monotonic_s"),
                          "arrival_rate_rps": suite.get(
                              "arrival_rate_rps", workload["controls"]["arrival_rate_rps"]),
                          "overlap": overlap, "admission": admission,
                          "prefix_cache_hit_delta_tokens": hits,
                          "preemptions_delta": preemptions})
    warmup_path = _contained_file(suite_dir / "warmup.jsonl", root, "prefill warmup file")
    warmup_rows = _read_rows(warmup_path)
    if (len(warmup_rows) != 2 or any(row.get("warmup") is not True
                                    or row.get("outcome") != "completed" for row in warmup_rows)):
        raise ValueError("prefill warmup evidence is incomplete")
    measurements = summarize_prefill_runs(wave_data, workload)
    if wave_data:
        wave_data[0]["suite_wall_started_monotonic_s"] = suite.get("suite_started_monotonic_s")
        wave_data[-1]["suite_wall_finished_monotonic_s"] = suite.get("suite_finished_monotonic_s")
        measurements = summarize_prefill_runs(wave_data, workload)
    if not pilot and (measurements["request_count"] != 40
                      or len(measurements["overlap"]) != 5):
        raise ValueError("prefill measured suite must contain five complete waves")
    suite["runs"] = [{**saved, "summary": summary} for saved, summary in zip(runs, run_summaries)]
    suite["measurement"] = measurements
    suite["aggregate"] = {"prefill": _aggregate_metrics(measurements["metrics"])}
    suite["settings"] = suite.get("settings", {})
    suite["case_hash"] = hash_config({"cases": cases, "waves": workload["waves"]})
    suite["schedule_hash"] = _schedule_hash(workload["controls"], pilot=pilot, rate=rate)
    suite["measurement_protocol"] = PROTOCOL
    suite["identity"] = suite.get("identity") or identity(read_json(
        Path(runs[0]["directory"]) / "manifest.json"))
    return suite


def _aggregate_metrics(metrics: dict) -> dict:
    output = {}
    for name, value in metrics.items():
        if isinstance(value, dict):
            for stat in ("p50", "p90"):
                if type(value.get(stat)) in (int, float):
                    output[f"{name}.{stat}"] = {"median": value[stat]}
        elif type(value) in (int, float):
            output[name] = {"median": value}
    return output


def _check_service(service, workload: dict) -> None:
    model, admission = service.model, service.admission
    if (service.runtime != "vllm" or model.get("logical_name") != "qwen3.5-0.8b"
            or type(model.get("max_num_seqs")) is not int or model["max_num_seqs"] != 8
            or model.get("max_model_len") != 4096
            or model.get("dtype") != "bfloat16" or model.get("gpu_memory_utilization") != 0.85
            or model.get("enforce_eager") is not False
            or model.get("enable_chunked_prefill") is not True
            or type(model.get("max_num_batched_tokens")) is not int
            or model["max_num_batched_tokens"] not in (512, 1024, 2048, 4096)
            or admission.max_in_flight != 8 or admission.max_queued != 8
            or admission.max_intake != 16 or admission.max_tokens_in_flight != 32768
            or admission.max_queue_wait_s != 30.0
            or service.timeouts.total_budget_s != 60.0
            or service.timeouts.max_total_s != 60.0
            or service.max_output_tokens < workload["controls"]["decode_output_tokens"]):
        raise ValueError("service does not match fixed Idea 7 capacity controls")


def _runner_config(service_config: str, output_dir: Path, workload_cases: list[dict],
                   controls: dict, rate_rps: float, seed: int) -> dict:
    plain_cases = [{key: case[key] for key in (
        "case_id", "prompt", "max_tokens", "priority", "prefix_group")}
        for case in workload_cases]
    return load_experiment_config({
        "service_config": service_config, "endpoint": "gateway", "mode": "open_loop",
        "rate_rps": rate_rps, "arrival": "constant", "duration_s": controls["arrival_duration_s"],
        "max_requests": len(plain_cases), "max_outstanding": 8,
        "request_timeout_s": controls["request_timeout_s"], "warmup_requests": 0,
        "sample_interval_s": controls["sample_interval_s"], "seed": seed,
        "output_dir": str(output_dir),
        "thresholds": {"max_error_fraction": 1.0, "min_error_samples": 10,
                       "max_gpu_memory_fraction": controls["max_gpu_memory_fraction"],
                       "max_gpu_temperature_c": controls["max_gpu_temperature_c"]},
        "workload": {"cases": plain_cases},
    })


def _save_warmup(path: Path, rows) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(asdict(row), allow_nan=False) + "\n")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON mappings in {path}")
        rows.append(value)
    return rows


async def run_prefill_suite(
    source: str | Path | dict,
    *,
    label: str,
    service_config: str,
    output_dir: str,
    pilot: bool = False,
    arrival_rate_rps: float | None = None,
) -> Path:
    """Run one pilot wave or five measured prefill/decode waves."""
    workload = load_prefill_workload(source)
    if (not isinstance(label, str) or not label.strip() or len(label) > 100
            or any(char in label for char in "\r\n") or type(pilot) is not bool):
        raise ValueError("label or pilot mode is invalid")
    controls = workload["controls"]
    deadline = time.monotonic() + controls["suite_timeout_s"]
    rate = controls["arrival_rate_rps"] if arrival_rate_rps is None else arrival_rate_rps
    if (type(rate) not in (int, float) or not math.isfinite(rate)
            or rate not in (5.0, 10.0, 20.0)):
        raise ValueError("calibration rate must be 5, 10, or 20 requests per second")
    if not pilot and rate != controls["arrival_rate_rps"]:
        raise ValueError("measured runs must use the frozen arrival rate")
    output = _resolve(output_dir)
    if not _inside(output, ARTIFACT_ROOT.resolve()) or output == ARTIFACT_ROOT.resolve():
        raise ValueError("prefill output must remain below Ideas/phase2/artifacts")
    output.mkdir(parents=True, exist_ok=True)
    suite_dir = output / uuid.uuid4().hex
    suite_dir.mkdir(exist_ok=False)
    (suite_dir / "runs").mkdir()
    service = load_service_config(service_config)
    _check_service(service, workload)
    suite = {
        "schema_version": 1, "status": "running", "label": label,
        "created_utc": datetime.now(timezone.utc).isoformat(), "pilot": pilot,
        "arrival_rate_rps": rate, "workload": workload,
        "case_hash": hash_config({"cases": workload["cases"], "waves": workload["waves"]}),
        "schedule_hash": _schedule_hash(controls, pilot=pilot, rate=rate),
        "measurement_protocol": PROTOCOL, "settings": _settings(service),
        "identity": None, "runs": [], "native_token_counts": [],
        "conditions_before": None, "conditions_after": None,
        "running_settings_before": None, "running_settings_after": None,
    }
    _write_json(suite_dir / "suite.json", suite)
    try:
        suite["conditions_before"] = await _within(asyncio.to_thread(_hardware_conditions), deadline)
        identity_before = await _within(_running_identity(
            service, controls["health_timeout_s"], controls["health_max_bytes"]), deadline)
        identity_before["scheduler_settings"] = read_prefill_settings(
            service, identity_before["engine_pid"])
        suite["running_settings_before"] = identity_before
        expected_settings = {name: service.model.get(name) for name in (
            "max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill")}
        resolved_settings = await _within(asyncio.to_thread(
            resolve_prefill_settings, dict(service.model), ROOT / ".venv" / "bin" / "python"), deadline)
        if resolved_settings != expected_settings:
            raise RuntimeError("resolved scheduler settings differ from requested engine settings")
        suite["resolved_scheduler_settings"] = resolved_settings
        suite["native_token_counts"] = await _within(_count_cases(
            service, [*workload["cases"], *workload["warmup_cases"]]), deadline)
        _check_native_counts(workload, suite["native_token_counts"])
        suite["launch"] = build_launch_spec(
            service.runtime, dict(service.model), ROOT / ".venv" / "bin" / "python")
        _write_json(suite_dir / "suite.json", suite)

        warm_cfg = _runner_config(service_config, suite_dir / "runs" / "warmup",
                                  workload["warmup_cases"], controls, rate, controls["seed"])
        warm_client = BenchmarkClient(warm_cfg, uuid.uuid4().hex)
        try:
            await _within(warm_client.open(), deadline)
            warm_rows = await _within(warmup(warm_client, workload["warmup_cases"], 2), deadline)
        finally:
            await asyncio.wait_for(warm_client.close(), timeout=10.0)
        _save_warmup(suite_dir / "warmup.jsonl", warm_rows)
        if any(row.outcome != "completed" for row in warm_rows):
            raise RuntimeError("disjoint prefill warmup did not complete")

        selected_waves = [1] if pilot else list(range(1, 6))
        for wave_number in selected_waves:
            current = await _within(_running_identity(
                service, controls["health_timeout_s"], controls["health_max_bytes"]), deadline)
            current["scheduler_settings"] = read_prefill_settings(service, current["engine_pid"])
            if any(current.get(key) != identity_before.get(key) for key in (
                "gateway_pid", "engine_pid", "instance_id", "scheduler_settings")):
                raise RuntimeError("service identity or settings changed between prefill waves")
            conditions = await _within(asyncio.to_thread(_hardware_conditions), deadline)
            if (conditions["gpu"].get("temp_c") is None
                    or conditions["gpu"]["temp_c"] > controls["max_gpu_temperature_c"]):
                raise RuntimeError("GPU temperature is outside the prefill collection limit")
            cases = [by_case[case_id] for case_id in workload["waves"][wave_number - 1]]
            wave_root = suite_dir / "runs" / f"wave-{wave_number:02d}"
            wave_root.mkdir()
            admission_path = suite_dir / f"admission-wave-{wave_number:02d}.jsonl"
            runner_cfg = _runner_config(service_config, wave_root, cases, controls, rate,
                                        controls["seed"] + wave_number)
            if wave_number == 1:
                suite["suite_started_monotonic_s"] = time.monotonic()
                _write_json(suite_dir / "suite.json", suite)
            stop = asyncio.Event()
            sampler = asyncio.create_task(sample_admission(
                f"http://{service.host}:{service.port}", identity_before["gateway_pid"],
                stop, admission_path, interval_s=controls["admission_sample_interval_s"],
                power_interval_s=controls["power_sample_interval_s"],
                timeout_s=controls["health_timeout_s"], maximum_bytes=controls["health_max_bytes"],
            ))
            runner_task = asyncio.create_task(run_experiment(runner_cfg))
            try:
                done, _ = await asyncio.wait(
                    (runner_task, sampler), timeout=max(0, deadline - time.monotonic()),
                    return_when=asyncio.FIRST_COMPLETED)
                if not done:
                    raise asyncio.TimeoutError("prefill suite exceeded its 600 second bound")
                if sampler in done and not stop.is_set():
                    sample_result = sampler.result()
                    if sample_result.get("stop_reason") is not None:
                        raise RuntimeError(f"admission sampler stopped: {sample_result['stop_reason']}")
                    raise RuntimeError("admission sampler ended before its wave runner")
                run_dir = runner_task.result()
                stop.set()
                sample_result = await _within(sampler, deadline)
                if sample_result.get("stop_reason") is not None:
                    raise RuntimeError(f"admission sampler stopped: {sample_result['stop_reason']}")
            except BaseException:
                await _cancel_and_join((runner_task, sampler), stop)
                raise
            run_manifest = read_json(run_dir / "manifest.json")
            suite["runs"].append({"wave": wave_number, "directory": str(run_dir),
                                  "admission_samples": str(admission_path),
                                  "workload_hash": run_manifest.get("workload_hash")})
            _write_json(suite_dir / "suite.json", suite)
        suite["suite_finished_monotonic_s"] = time.monotonic()
        suite["running_settings_after"] = await _within(_running_identity(
            service, controls["health_timeout_s"], controls["health_max_bytes"]), deadline)
        suite["running_settings_after"]["scheduler_settings"] = read_prefill_settings(
            service, suite["running_settings_after"]["engine_pid"])
        suite["conditions_after"] = await _within(asyncio.to_thread(_hardware_conditions), deadline)
        suite["identity"] = identity(read_json(Path(suite["runs"][0]["directory"]) / "manifest.json"))
        suite["status"] = "completed"
        _write_json(suite_dir / "suite.json", suite)
        checked = await _within(asyncio.to_thread(check_prefill_suite, suite_dir, suite_dir), deadline)
        _write_json(suite_dir / "suite.json", checked)
        return suite_dir
    except BaseException as error:
        suite["status"] = "failed"
        suite["failure"] = f"{type(error).__name__}: {error}"[:1000]
        suite["partial_run_directories"] = [
            str(path) for path in (suite_dir / "runs").glob("wave-*/*") if path.is_dir()]
        _write_json(suite_dir / "suite.json", suite)
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"failed prefill suite saved in {suite_dir}") from error


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure a chunked-prefill workload.")
    command = parser.add_subparsers(dest="command", required=True).add_parser("run")
    command.add_argument("--workload", required=True)
    command.add_argument("--service-config", required=True)
    command.add_argument("--output-dir", required=True)
    command.add_argument("--label", required=True)
    command.add_argument("--pilot", action="store_true")
    command.add_argument("--rate-rps", type=float)
    args = parser.parse_args(argv)
    try:
        path = asyncio.run(run_prefill_suite(
            args.workload, label=args.label, service_config=args.service_config,
            output_dir=args.output_dir, pilot=args.pilot, arrival_rate_rps=args.rate_rps))
        print(path)
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
