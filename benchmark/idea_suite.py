"""Repeat ten fixed prompt cases and compare performance and delivery evidence.

JSON means JavaScript Object Notation. GPU means graphics processing unit.
Percentiles describe observed samples. Three repeats do not establish statistical significance.
Stream chunk gaps do not measure exact token gaps. Output limits do not guarantee output length.
The engine cache remains warm between profiles and repeats. This suite does not isolate cache reuse.
Each suite saves the recovery policy with its measurement settings.
Flow: Check fixed cases and profiles → Run each repeat → Summarize delivery separately → Save evidence → Compare compatible inputs → Save report
"""
from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import asdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import uuid

import httpx
import yaml

from inference.config import ROOT, load_service_config
from telemetry.environment import hash_config
from .metrics import latency_summary, summarize_outcomes
from .runner import load_experiment_config, run_experiment
from .workloads import build_cases

QUANTILES = (10, 50, 90)
TIMINGS = ("total_ms", "first_output_ms", "queue_wait_ms", "upstream_ms", "upload_ms", "tokenization_ms", "late_send_ms")
ADMISSION_COUNTS = ("admission_prompt_tokens", "requested_output_tokens", "token_cost", "reserved_tokens")
HARDWARE = ("used_mib", "temp_c", "power_w", "utilization_pct")
PROTOCOL = {"version": 1, "cache_policy": "No engine or cache reset between profiles or repeats.",
            "timing": "Client send to first nonempty text and terminal response; successful requests only."}


def read_json(path: Path) -> dict:
    """Read one saved mapping from a local file.

    Flow: Path supplied → Decode JSON → Check mapping → Return data
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a mapping in {path}")
    return value


def load_suite(source: str | Path | dict) -> dict:
    """Check suite controls before any request starts.

    Flow: Read suite mapping → Check ten cases and three profiles → Check runner controls → Return checked suite
    """
    if isinstance(source, dict):
        data = dict(source)
    else:
        path = Path(source)
        data = yaml.safe_load((path if path.is_absolute() else ROOT / path).read_text(encoding="utf-8"))
    if not isinstance(data, dict) or set(data) != {"version", "repeats", "controls", "profiles", "cases"}:
        raise ValueError("suite must contain version, repeats, controls, profiles, and cases")
    if type(data["version"]) is not int or data["version"] != 1:
        raise ValueError("unsupported suite version")
    if type(data["repeats"]) is not int or not 1 <= data["repeats"] <= 30:
        raise ValueError("repeats must be an integer from 1 to 30")
    cases = build_cases({"cases": data["cases"]}, 42)
    if len(cases) != 10:
        raise ValueError("suite must contain exactly ten named cases")
    controls = data["controls"]
    if not isinstance(controls, dict) or set(controls) - {"warmup_requests", "request_timeout_s", "sample_interval_s", "seed", "thresholds"}:
        raise ValueError("unsupported suite controls")
    profiles = data["profiles"]
    if not isinstance(profiles, list) or len(profiles) != 3:
        raise ValueError("suite must contain three profiles")
    normalized = []
    for profile, name in zip(profiles, ("sequential", "concurrent", "overload")):
        if not isinstance(profile, dict) or profile.get("name") != name:
            raise ValueError("profiles must be sequential, concurrent, and overload, in that order")
        if set(profile) - {"name", "mode", "concurrency", "duration_s", "max_requests", "rate_rps", "arrival", "max_outstanding"}:
            raise ValueError("unsupported profile controls")
        checked = load_experiment_config({**controls, **{key: value for key, value in profile.items() if key != "name"},
                                          "workload": {"cases": data["cases"]}})
        if name != "overload" and (checked["mode"] != "closed_loop" or checked["max_requests"] != 10
                                    or checked["concurrency"] != (1 if name == "sequential" else 2)):
            raise ValueError("normal profiles must send each case once with concurrency one or two")
        if name == "overload" and checked["mode"] != "open_loop":
            raise ValueError("overload must use open-loop arrivals")
        normalized.append({"name": name, **{key: checked[key] for key in ("mode", "concurrency", "duration_s", "max_requests", "rate_rps", "arrival", "max_outstanding")}})
    return {**data, "profiles": normalized, "controls": {key: checked[key] for key in
            ("warmup_requests", "request_timeout_s", "sample_interval_s", "seed", "thresholds")}, "expanded_cases": cases}


def summarize_rows(rows: list[dict]) -> dict:
    """Keep completion timing, response delivery, failures, and missing measurements separate.

    Flow: Records supplied → Count outcomes → Summarize delivery fields → Separate timing outcomes → Compare admission and actual counts → Return coverage and values
    """
    measured = [row for row in rows if not row.get("warmup")]
    successful = [row for row in measured if row.get("outcome") == "completed"]
    result = {"outcomes": summarize_outcomes(measured)}
    for name in TIMINGS:
        if name == "tokenization_ms":
            continue
        result[name] = latency_summary((row.get(name) for row in successful), QUANTILES)
    count_attempts = [row for row in measured
                      if row.get("tokenization_ms") is not None or row.get("admission_prompt_tokens") is not None]
    successful_counts = [row for row in count_attempts if row.get("admission_prompt_tokens") is not None]
    failed_counts = [row for row in count_attempts if row.get("admission_prompt_tokens") is None]
    result["tokenization_ms"] = latency_summary(
        (row.get("tokenization_ms") for row in successful_counts), QUANTILES)
    result["chunk_gaps_ms"] = latency_summary((gap for row in successful for gap in row.get("chunk_gaps_ms", [])), QUANTILES)
    result["failed_total_ms"] = latency_summary((row.get("total_ms") for row in measured if row.get("outcome") != "completed"), QUANTILES)
    delivery_rows = [row for row in measured if any(row.get(name) is not None for name in
                     ("max_send_ms", "response_started", "response_completed"))]
    failed_delivery_rows = [row for row in delivery_rows if row.get("response_completed") is False]
    result["delivery"] = {
        "measured_requests": len(measured),
        "known_requests": len(delivery_rows),
        "max_send_ms": latency_summary((row.get("max_send_ms") for row in measured), QUANTILES),
        "failed_max_send_ms": latency_summary((row.get("max_send_ms") for row in failed_delivery_rows), QUANTILES),
        "response_started": sum(row.get("response_started") is True for row in measured),
        "response_completed": sum(row.get("response_completed") is True for row in measured),
        "incomplete_responses": len(failed_delivery_rows),
        "slow_consumer": sum(row.get("requested_outcome") == "slow_consumer"
                              or row.get("outcome") == "slow_consumer" for row in measured),
    }
    result["tokenization_coverage"] = {
        "attempted": len(count_attempts),
        "counted": len(successful_counts),
        "failed": len(failed_counts),
        "not_attempted": len(measured) - len(count_attempts),
    }
    result["failed_tokenization_ms"] = latency_summary(
        (row.get("tokenization_ms") for row in failed_counts), QUANTILES)
    for name in ("prompt_tokens", "completion_tokens", "body_bytes"):
        values = [row[name] for row in successful if row.get(name) is not None]
        result[name] = {"known_requests": len(values), "successful_requests": len(successful),
                        "sum": sum(values) if values else None,
                        "distribution": latency_summary(values, QUANTILES)}
    result["admission"] = {}
    for name in ADMISSION_COUNTS:
        values = [row[name] for row in measured if row.get(name) is not None]
        result["admission"][name] = {"known_requests": len(values), "measured_requests": len(measured),
                                     "sum": sum(values) if values else None,
                                     "distribution": latency_summary(values, QUANTILES)}
    pairs = [row for row in successful if row.get("admission_prompt_tokens") is not None
             and row.get("prompt_tokens") is not None]
    result["admission_parity"] = {"completed_requests": len(successful), "known_pairs": len(pairs),
                                  "missing_pairs": len(successful) - len(pairs),
                                  "mismatches": sum(row["admission_prompt_tokens"] != row["prompt_tokens"] for row in pairs)}
    result["admission_count_methods"] = dict(Counter(row.get("admission_count_method") or "unknown" for row in measured))
    result["abort_confirmed"] = dict(Counter(str(row.get("abort_confirmed")) for row in measured))
    return result


def summarize_run(directory: Path, cases: list[dict]) -> dict:
    """Read raw run artifacts and check complete normal-case coverage.

    Flow: Read run artifacts → Summarize timings and counts → Check context and count parity → Return run evidence
    """
    manifest = read_json(directory / "manifest.json")
    summary = read_json(directory / "summary.json")
    rows = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
    samples = [json.loads(line) for line in (directory / "samples.jsonl").read_text().splitlines()]
    measured = [row for row in rows if not row.get("warmup")]
    result = {"directory": str(directory), "manifest": str(directory / "manifest.json"),
              "run_id": manifest["run_id"], "workload_hash": manifest["workload_hash"],
              "stop_reason": summary["stop_reason"], "scheduled_count": summary["scheduled_count"],
              "metrics": summarize_rows(measured), "throughput": summary.get("throughput"),
              "cases": {case["case_id"]: summarize_rows([row for row in measured if row["case_id"] == case["case_id"]]) for case in cases},
              "case_counts": dict(Counter(row["case_id"] for row in measured)), "hardware": {"samples": len(samples)}}
    for name in HARDWARE:
        values = [sample[name] for sample in samples if sample.get(name) is not None]
        result["hardware"][name] = {**latency_summary(values, QUANTILES), "max": max(values) if values else None}
    limit = manifest["settings"]["engine"].get("max_model_len")
    requested = {case["case_id"]: case["max_tokens"] for case in cases}
    known = [row for row in measured if row.get("prompt_tokens") is not None]
    result["context_check"] = {"known_requests": len(known), "measured_requests": len(measured), "context_limit": limit,
                               "over_capacity": [row["case_id"] for row in known
                                                 if limit is not None and row["prompt_tokens"] + requested[row["case_id"]] > limit]}
    result["admission_parity"] = {**result["metrics"]["admission_parity"],
                                  "mismatch_cases": [{"case_id": row["case_id"], "admission_prompt_tokens": row["admission_prompt_tokens"],
                                                      "prompt_tokens": row["prompt_tokens"]} for row in measured
                                                     if row.get("outcome") == "completed" and row.get("admission_prompt_tokens") is not None
                                                     and row.get("prompt_tokens") is not None and row["admission_prompt_tokens"] != row["prompt_tokens"]]}
    return result


def numeric_leaves(value: dict, prefix: str = "") -> dict:
    """Select numeric measurements with stable dotted field paths.

    Flow: Nested measurements supplied → Visit fields → Keep finite numeric leaves → Return path mapping
    """
    result = {}
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(child, dict):
            result.update(numeric_leaves(child, path))
        elif child is None or type(child) in (int, float):
            result[path] = child
    return result


def aggregate_runs(
    runs: list[dict], profiles: tuple[str, ...] = ("sequential", "concurrent", "overload"),
) -> dict:
    """Retain each repeat and summarize its median and observed range.

    Flow: Run evidence and profiles supplied → Group runs → Collect numeric values → Save repeats and ranges
    """
    if (not isinstance(profiles, tuple) or not profiles
            or any(not isinstance(name, str) or not name for name in profiles)
            or len(set(profiles)) != len(profiles)):
        raise ValueError("profiles must contain unique names")
    result = {}
    for name in profiles:
        selected = [run for run in runs if run["profile"] == name]
        leaves = [numeric_leaves({key: run[key] for key in ("metrics", "throughput", "hardware", "cases")}) for run in selected]
        metrics = {}
        for path in sorted(set().union(*(leaf.keys() for leaf in leaves))):
            values = [leaf.get(path) for leaf in leaves]
            known = [value for value in values if value is not None]
            metrics[path] = {"repeats": values, "known_repeats": len(known),
                             "median": statistics.median(known) if known else None,
                             "min": min(known) if known else None, "max": max(known) if known else None}
        result[name] = metrics
    return result


def identity(manifest: dict) -> dict:
    """Select stable runtime, model, package, and device metadata.

    Dynamic process identifiers and hardware load do not identify the experiment.
    Flow: Manifest supplied → Select stable identity fields → Return comparison identity
    """
    env = manifest.get("environment", {})
    engine = env.get("engine_environment") or {}
    gpu = env.get("gpu") or {}
    runtime = manifest.get("settings", {}).get("engine", {}).get("runtime")
    model = manifest.get("model", {})
    return {"model": model, "runtime": runtime, "python": env.get("python"), "platform": env.get("platform"),
            "packages": env.get("packages"), "engine_python": engine.get("python"), "engine_packages": engine.get("packages"),
            "running_engine": {key: (env.get("running_engine") or {}).get(key) for key in ("runtime", "version")},
            "device": {key: gpu.get(key) for key in ("device_index", "name", "driver_version", "total_mib")}}


def compare_suites(previous: dict, current: dict) -> dict:
    """Reject incompatible inputs and describe exploratory metric changes.

    A zero or missing reference denominator returns null. Configuration differences remain explicit treatments.
    Flow: Compare hashes and identity → Check metadata coverage → List treatment changes → Compare repeat medians or reject
    """
    reasons = []
    for name in ("case_hash", "schedule_hash", "measurement_protocol", "identity"):
        if previous.get(name) is None or previous.get(name) != current.get(name):
            reasons.append(f"{name} is missing or different")
    for suite in (previous, current):
        ident = suite.get("identity") or {}
        required = (ident.get("runtime"), ident.get("python"), ident.get("platform"), ident.get("engine_python"),
                    ident.get("device", {}).get("name"), ident.get("device", {}).get("driver_version"),
                    ident.get("device", {}).get("total_mib"), ident.get("running_engine", {}).get("version"))
        model = ident.get("model") or {}
        packages = ident.get("engine_packages") or {}
        if (not all(value is not None for value in required) or not ident.get("packages")
                or not all(model.get(key) for key in ("config_hash", "tensor_metadata_hash"))
                or not packages.get(ident.get("runtime")) or not packages.get("torch")):
            reasons.append("required model, runtime, device, or package metadata is unavailable")
        if suite.get("status") != "completed":
            reasons.append("a suite did not complete")
    old_settings = numeric_and_text_leaves(previous.get("settings", {}))
    new_settings = numeric_and_text_leaves(current.get("settings", {}))
    changes = {key: {"before": old_settings.get(key), "after": new_settings.get(key)}
               for key in sorted(old_settings.keys() | new_settings.keys()) if old_settings.get(key) != new_settings.get(key)}
    result = {"compatible": not reasons, "reasons": sorted(set(reasons)), "setting_changes": changes,
              "interpretation": "Exploratory observed changes only. No statistical significance or causal claim.", "metrics": {}}
    if reasons:
        return result
    for profile, values in current["aggregate"].items():
        result["metrics"][profile] = {}
        for name, after in values.items():
            before = previous["aggregate"].get(profile, {}).get(name, {})
            old, new = before.get("median"), after.get("median")
            result["metrics"][profile][name] = {"before": before, "after": after,
                                                  "relative_change_pct": (new - old) / old * 100
                                                  if old not in (None, 0) and new is not None else None}
    return result


def numeric_and_text_leaves(value: dict, prefix: str = "") -> dict:
    """Flatten settings without removing strings, false values, or null values.

    Flow: Nested settings supplied → Visit mappings → Retain all other values → Return field paths
    """
    result = {}
    for key, child in value.items():
        path = f"{prefix}.{key}" if prefix else key
        if isinstance(child, dict):
            result.update(numeric_and_text_leaves(child, path))
        else:
            result[path] = child
    return result


def save_suite(directory: Path, data: dict) -> None:
    """Save suite progress and a report with performance and delivery fields.

    Flow: Encode finite suite data → Replace progress file → Write performance and delivery tables with counts and limits
    """
    data["aggregate"] = aggregate_runs(data["runs"])
    temporary = directory / "suite.json.tmp"
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(directory / "suite.json")
    lines = [f"# Idea benchmark: {data['label']}", "", f"Status: {data['status']}.", "",
             "The p10, p50, and p90 values represent the 10th, 50th, and 90th percentiles.",
             "Timing columns use milliseconds. Rate columns use requests or output tokens per second.",
             "This report describes observed samples. It does not establish statistical significance or numerical output quality.",
             "Request timing percentiles use completed requests. Count timing uses successful counts; failed count timing appears separately.",
             "First output measures client send to first nonempty text. Chunk gaps do not measure exact token gaps.",
             "Each profile uses separate warmup. The engine cache remains warm between profiles and repeats.",
             "Prefix cases do not isolate prefix-cache benefit. Missing measurements remain null.",
             "Context checks use reported prompt tokens plus requested output tokens. Each run records known-request coverage and violations.", "",
             "| Profile | Repeat | Completed / measured | Request/s | Output token/s | Total p10/p50/p90 ms | First output p10/p50/p90 ms |", "|---|---:|---:|---:|---:|---|---|"]
    for run in data["runs"]:
        metrics, rate = run["metrics"], run["throughput"] or {}
        timings = [" / ".join(display(metrics[name].get(f"p{q}")) for q in QUANTILES) for name in ("total_ms", "first_output_ms")]
        counts = metrics["outcomes"]
        lines.append(f"| {run['profile']} | {run['repeat']} | {counts['completed']} / {counts['n']} | {display(rate.get('requests_per_s'))} | {display(rate.get('output_tokens_per_s'))} | {timings[0]} | {timings[1]} |")
    lines += ["", "## Response delivery", "",
              "Delivery values come from service records joined by run and request identity.",
              "The write duration includes cancellation settlement when a write fails.",
              "Unknown values remain null. A successful terminal write does not prove client receipt.", "",
              "| Profile | Repeat | Known / measured | Starts | Terminal writes | Incomplete | Slow-consumer outcomes | Write p10/p50/p90 ms | Failed-write p10/p50/p90 ms |",
              "|---|---:|---:|---:|---:|---:|---:|---|---|"]
    for run in data["runs"]:
        delivery = run["metrics"]["delivery"]
        timing = " / ".join(display(delivery["max_send_ms"].get(f"p{q}")) for q in QUANTILES)
        failed_timing = " / ".join(display(delivery["failed_max_send_ms"].get(f"p{q}")) for q in QUANTILES)
        lines.append(f"| {run['profile']} | {run['repeat']} | {delivery['known_requests']} / {delivery['measured_requests']} | {delivery['response_started']} | {delivery['response_completed']} | {delivery['incomplete_responses']} | {delivery['slow_consumer']} | {timing} | {failed_timing} |")
    lines += ["", "## Token admission evidence", "",
              "Tokenization time includes the native count call and its local connection wait.",
              "Admission counts describe the admission decision. Actual token usage describes generation.",
              "Admission count distributions include rejected requests. Count timing includes successful counts before later request failures.",
              "Count coverage separates attempts, successful counts, failed counts, and requests without counting.",
              "Missing fields in older records remain null. Missing count pairs do not establish count agreement.",
              "Reservations describe acquired ownership. They do not measure current device memory.", "",
              "| Profile | Repeat | Count p10/p50/p90 ms | Counted / attempted | Failed counts | Not counted | Admission count samples / measured | Known pairs / completed | Missing pairs | Mismatches |",
              "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for run in data["runs"]:
        metrics = run["metrics"]
        timing = metrics["tokenization_ms"]
        counts = metrics["admission"]["admission_prompt_tokens"]
        coverage = metrics["tokenization_coverage"]
        parity = metrics["admission_parity"]
        formatted = " / ".join(display(timing[f"p{q}"]) for q in QUANTILES)
        lines.append(f"| {run['profile']} | {run['repeat']} | {formatted} | {coverage['counted']} / {coverage['attempted']} | {metrics['failed_tokenization_ms']['n']} | {coverage['not_attempted']} | {counts['known_requests']} / {counts['measured_requests']} | {parity['known_pairs']} / {parity['completed_requests']} | {parity['missing_pairs']} | {parity['mismatches']} |")
    lines += ["", "## Repeat medians and observed ranges", "", "Each value retains all repeat values in suite.json.", "",
              "| Profile | Metric | Repeat values | Median | Observed range |", "|---|---|---|---:|---|"]
    visible = ("throughput.requests_per_s", "throughput.output_tokens_per_s", "metrics.total_ms.p50",
               "metrics.first_output_ms.p50", "metrics.queue_wait_ms.p50", "metrics.upload_ms.p50",
               "metrics.tokenization_ms.p50", "metrics.failed_tokenization_ms.p50",
               "metrics.tokenization_coverage.attempted", "metrics.tokenization_coverage.counted",
               "metrics.tokenization_coverage.failed", "metrics.tokenization_coverage.not_attempted",
               "metrics.admission.admission_prompt_tokens.known_requests", "metrics.admission.token_cost.sum",
               "metrics.admission.reserved_tokens.sum", "metrics.admission_parity.missing_pairs", "metrics.admission_parity.mismatches",
               "metrics.outcomes.failed", "metrics.completion_tokens.sum", "hardware.used_mib.max")
    for profile, metrics in data["aggregate"].items():
        for name in visible:
            value = metrics.get(name)
            if value:
                lines.append(f"| {profile} | {name} | {', '.join(display(item) for item in value['repeats'])} | {display(value['median'])} | {display(value['min'])} to {display(value['max'])} |")
    lines += ["", "## Per-case evidence", "", "Normal profiles send each case once per repeat.",
              "The following percentiles use those individual successful request times across repeats.",
              "These small samples do not establish tail reliability.", "",
              "| Profile | Case | Timing samples | Total p10/p50/p90 ms | First output p10/p50/p90 ms | Actual output tokens per repeat |",
              "|---|---|---:|---|---|---|"]
    for profile in ("sequential", "concurrent"):
        for case in data["cases"]:
            values = data["aggregate"][profile]
            prefix = f"cases.{case['case_id']}"
            total = latency_summary(values.get(prefix + ".total_ms.p50", {}).get("repeats", []), QUANTILES)
            first = latency_summary(values.get(prefix + ".first_output_ms.p50", {}).get("repeats", []), QUANTILES)
            tokens = values.get(prefix + ".completion_tokens.sum", {}).get("repeats", [])
            formatted = [" / ".join(display(timing[f"p{q}"]) for q in QUANTILES) for timing in (total, first)]
            lines.append(f"| {profile} | {case['case_id']} | {total['n']} | {formatted[0]} | {formatted[1]} | {', '.join(display(value) for value in tokens)} |")
    lines += ["", "Read suite.json for per-case queue, upload, stream-gap, outcome, and token coverage measurements.",
              "Read each run manifest for raw request records, hardware samples, and model identity.", "",
              "## Comparison", ""]
    comparison = data.get("comparison")
    if comparison:
        lines += [f"Compatible: {comparison['compatible']}.", comparison["interpretation"],
                  "", "```json", json.dumps({key: comparison[key] for key in ("reasons", "setting_changes")}, indent=2), "```"]
        if comparison["compatible"]:
            lines += ["", "| Profile | Metric | Before median | After median | Relative change % |", "|---|---|---:|---:|---:|"]
            for profile, metrics in comparison["metrics"].items():
                for name in visible:
                    value = metrics.get(name)
                    if value:
                        lines.append(f"| {profile} | {name} | {display(value['before'].get('median'))} | {display(value['after'].get('median'))} | {display(value['relative_change_pct'])} |")
    else:
        lines.append("No previous suite was supplied.")
    lines += ["", "## Protection coverage", "", "```json", json.dumps(data["protection"], indent=2), "```", "",
              "Short runs do not establish long-duration stability, thermal control, or causal improvement.",
              "Changed output counts or failure counts can change timing. Inspect those counts before interpreting latency."]
    (directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def display(value: float | None) -> str:
    """Format a known measurement without replacing null with zero.

    Flow: Value supplied → Check null → Return short number or null
    """
    return "null" if value is None else f"{value:.3f}"


async def protection_checks(directory: Path, service_config: str) -> dict:
    """Run real transport and engine behavior checks separately from performance profiles.

    HTTP means Hypertext Transfer Protocol. Timeout responses do not prove engine cancellation.
    Flow: Run controlled and socket checks → Run selected live engine checks → Probe uploads → Save behavior evidence
    """
    service = load_service_config(service_config)
    env = {**os.environ, "RUN_LIVE_SERVICE": "1", "LIVE_SERVICE_CONFIG": service_config,
           "LIVE_SERVICE_URL": f"http://{service.host}:{service.port}", "LIVE_ENGINE_URL": service.base_url.removesuffix("/v1")}
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
               "--basetemp", str(directory / "live-test-artifacts"), "tests/test_live_service.py",
               "tests/test_token_admission_live.py", "tests/test_recovery_live.py",
               "tests/test_slow_consumer_live.py"]
    with (directory / "protection-live.log").open("wb") as log:
        process = await asyncio.create_subprocess_exec(*command, cwd=ROOT, env=env, stdout=log, stderr=log)
        try:
            await asyncio.wait_for(process.wait(), 180)
        except BaseException:
            process.kill()
            await process.wait()
            raise
    socket_command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider",
                      "--basetemp", str(directory / "socket-test-artifacts"),
                      "tests/test_slow_consumer_transport.py"]
    with (directory / "protection-transport.log").open("wb") as log:
        socket_process = await asyncio.create_subprocess_exec(*socket_command, cwd=ROOT,
            env=env, stdout=log, stderr=log)
        try:
            await asyncio.wait_for(socket_process.wait(), 45)
        except BaseException:
            socket_process.kill()
            await socket_process.wait()
            raise
    result = {
        "live_tests_returncode": process.returncode,
        "live_log": str(directory / "protection-live.log"),
        "slow_reader_backpressure": {
            "status": "passed" if socket_process.returncode == 0 else "failed",
            "returncode": socket_process.returncode,
            "log": str(directory / "protection-transport.log"),
            "evidence": "The test observed Uvicorn FlowControl.drain while writes were paused.",
        },
        "uncertain_abort_retries": {
            "status": "passed" if process.returncode == 0 else "failed",
            "log": str(directory / "protection-live.log"),
        },
        "intake_saturation": "covered by controlled intake tests",
    }

    result["upload_timeout"] = await incomplete_upload(service.host, service.port, service.max_upload_s + 15)
    body = json.dumps({"prompt": "\u6771" * (service.max_body_bytes // 6 + 1), "max_tokens": 8}, ensure_ascii=True).encode()
    async with httpx.AsyncClient(timeout=service.max_upload_s + 15, trust_env=False) as client:
        url = f"http://{service.host}:{service.port}"
        started = time.monotonic()
        response = await client.post(url + "/generate", content=body, headers={"Content-Type": "application/json"})
        result["body_too_large"] = {"status": response.status_code, "expected_status": 413,
                                   "elapsed_ms": (time.monotonic() - started) * 1000,
                                   "retry_after": response.headers.get("Retry-After"),
                                   "passed": response.status_code == 413,
                                   "content_length_sent": "Content-Length" in response.request.headers}
        health = await client.get(url + "/health")
        engine = await client.get(service.base_url.removesuffix("/v1") + "/_control/info")
        ready = await client.get(url + "/ready")
        result["final_gateway"] = health.json()
        result["final_engine_active"] = engine.json().get("active")
        admission = result["final_gateway"].get("admission", {})
        recovery = result["final_gateway"].get("recovery", {})
        result["confirmed_idle"] = (ready.status_code == 200 and result["final_engine_active"] == {}
                                    and result["final_gateway"].get("abort_pending") == 0
                                    and recovery.get("worker_state") == "running"
                                    and recovery.get("pending") == recovery.get("exhausted") == 0
                                    and recovery.get("registration_failures") == 0
                                    and recovery.get("retained_tokens") == 0
                                    and all(admission.get(name) == 0 for name in ("in_flight", "queued", "intake_in_flight")))
    result["passed"] = (process.returncode == 0 and socket_process.returncode == 0
                        and result["confirmed_idle"]
                        and all(result[name]["passed"] for name in ("upload_timeout", "body_too_large")))
    return result


async def incomplete_upload(host: str, port: int, timeout_s: float) -> dict:
    """Observe the server response while a chunked request body remains incomplete.

    HTTP means Hypertext Transfer Protocol.
    Flow: Connect → Send headers and one fragment → Read early response → Close connection → Return status and elapsed time
    """
    started = time.monotonic()
    async with asyncio.timeout(timeout_s):
        reader, writer = await asyncio.open_connection(host, port, limit=65536)
        try:
            writer.write(b"POST /generate HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
                         b"Transfer-Encoding: chunked\r\n\r\n5\r\n{\"pro\r\n")
            await writer.drain()
            headers = await reader.readuntil(b"\r\n\r\n")
            status = int(headers.split(b"\r\n", 1)[0].split()[1])
        finally:
            writer.close()
            await writer.wait_closed()
    return {"status": status, "expected_status": 408, "passed": status == 408,
            "elapsed_ms": (time.monotonic() - started) * 1000, "content_length_sent": False}


async def run_suite(source: str | Path | dict, *, label: str, service_config: str = "configs/service.yaml",
                    output_dir: str = "results/idea-benchmark", repeats: int | None = None,
                    previous: str | None = None, protection: bool = False, transport=None) -> Path:
    """Run fixed profiles against an existing service and retain partial progress.

    Flow: Check inputs → Create unique suite → Run profiles in fixed order → Check coverage → Save comparison and optional probes
    If a run fails: Save completed evidence and error → Propagate failure
    """
    cfg = load_suite(source)
    if not isinstance(label, str) or not label.strip() or len(label) > 100 or any(char in label for char in "\r\n"):
        raise ValueError("label must contain one line with at most 100 characters")
    count = cfg["repeats"] if repeats is None else repeats
    if type(count) is not int or not 1 <= count <= 30:
        raise ValueError("repeats must be an integer from 1 to 30")
    old = read_json(Path(previous)) if previous else None
    service = load_service_config(service_config)
    if any(case["max_tokens"] > service.max_output_tokens for case in cfg["expanded_cases"]):
        raise ValueError("a case exceeds the service output limit")
    output = Path(output_dir)
    directory = (output if output.is_absolute() else ROOT / output) / uuid.uuid4().hex
    directory.mkdir(parents=True, exist_ok=False)
    try:
        revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True, timeout=5, check=True).stdout.strip())
    except (OSError, subprocess.SubprocessError):
        revision, dirty = None, None
    data = {"schema_version": 1, "label": label, "created_utc": datetime.now(timezone.utc).isoformat(),
            "git": {"revision": revision, "dirty": dirty}, "status": "running", "planned_repeats": count,
            "cases": cfg["expanded_cases"], "profiles": cfg["profiles"], "controls": cfg["controls"],
            "case_hash": hash_config({"cases": cfg["expanded_cases"]}),
            "schedule_hash": hash_config({"profiles": cfg["profiles"], "controls": cfg["controls"], "protocol": PROTOCOL}),
            "measurement_protocol": PROTOCOL,
            "settings": {"runtime": service.runtime, "engine": service.model, "admission": asdict(service.admission),
                         "timeouts": asdict(service.timeouts), "request": {"max_output_tokens": service.max_output_tokens,
                         "max_body_bytes": service.max_body_bytes, "max_upload_s": service.max_upload_s,
                         "tokenization_timeout_s": service.tokenization_timeout_s,
                         "send_stall_s": service.send_stall_s},
                         "cleanup_timeout_s": service.cleanup_timeout_s,
                         "recovery": asdict(service.recovery)},
            "identity": None, "runs": [], "protection": {"status": "not_requested"}, "comparison": None}
    save_suite(directory, data)
    try:
        for repeat in range(1, count + 1):
            for profile in cfg["profiles"]:
                controls = {**cfg["controls"], **{key: value for key, value in profile.items() if key != "name"},
                            "service_config": service_config, "endpoint": "gateway", "output_dir": str(directory / "runs"),
                            "workload": {"cases": cfg["cases"]}}
                data["active_run"] = {"profile": profile["name"], "repeat": repeat}
                save_suite(directory, data)
                path = await run_experiment(controls, transport=transport)
                run = summarize_run(path, cfg["expanded_cases"])
                run.update(profile=profile["name"], repeat=repeat)
                data["runs"].append(run)
                data.pop("active_run", None)
                current_identity = identity(read_json(path / "manifest.json"))
                if data["identity"] is None:
                    data["identity"] = current_identity
                elif data["identity"] != current_identity:
                    raise RuntimeError("runtime identity changed within the suite")
                save_suite(directory, data)
                normal = profile["name"] != "overload"
                if run["stop_reason"] or run["context_check"]["over_capacity"]:
                    raise RuntimeError(f"run stopped or exceeded context capacity: {path}")
                if normal and (run["case_counts"] != {case["case_id"]: 1 for case in cfg["expanded_cases"]}
                               or run["metrics"]["outcomes"]["completed"] != 10):
                    raise RuntimeError(f"normal profile did not complete all ten cases: {path}")
        if protection:
            data["protection"] = {"status": "running"}
            save_suite(directory, data)
            data["protection"] = await protection_checks(directory, service_config)
            if not data["protection"]["passed"]:
                raise RuntimeError("protection checks failed")
        data["status"] = "completed"
        data["aggregate"] = aggregate_runs(data["runs"])
        if old is not None:
            data["comparison"] = compare_suites(old, data)
        save_suite(directory, data)
    except BaseException as error:
        data.update(status="failed", error=f"{type(error).__name__}: {error}"[:1000])
        recorded = {run["directory"] for run in data["runs"]}
        data["unprocessed_run_directories"] = [str(path) for path in (directory / "runs").glob("*")
                                              if path.is_dir() and str(path) not in recorded]
        save_suite(directory, data)
        if not isinstance(error, Exception):
            raise
        raise RuntimeError(f"failed suite saved in {directory}") from error
    return directory
