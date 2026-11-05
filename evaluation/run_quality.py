"""Collect fixed answer checks through the running gateway.

HTTP means Hypertext Transfer Protocol.
JSON means JavaScript Object Notation.
JSONL stores one JSON object on each line.
SHA256 means Secure Hash Algorithm with a 256-bit result.
Flow: Check fixtures and service → Count prompts → Collect serial answers → Check cleanup → Save evidence
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import time
import uuid
from dataclasses import asdict
from typing import Any

import httpx

from inference.client import EngineClient
from inference.config import ROOT, ServiceConfig, load_service_config
from telemetry.environment import (capture_environment, capture_model_revision,
                                   capture_source_snapshot, hash_config, write_manifest)

from .quality import (MAX_CASE_FILE_BYTES, PASSES, PROTOCOL_VERSION, SCORER_VERSION,
                      QualityCase, compare_outputs, load_cases, score_case)

RESULTS_ROOT = ROOT / "results" / "quality"
MAX_RESPONSE_BYTES = 1024 * 1024
MAX_ERROR_TEXT = 1024
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt",
                   "chat_template.jinja")
_IDENTITY_RE = re.compile(r"[a-f0-9]{32}\Z")


class QualityRunError(Exception):
    """Report a checked run failure without losing its saved evidence."""


async def _read_response(client: httpx.AsyncClient, method: str, url: str, *,
                         timeout_s: float, json_body: dict | None = None,
                         headers: dict[str, str] | None = None) -> dict[str, Any]:
    """Send one bounded HTTP request and decode an optional JSON object.

    Flow: Build request → Read bounded response → Decode JSON when possible → Return status and evidence
    """
    request_headers = {"Accept-Encoding": "identity", **(headers or {})}
    request = client.build_request(method, url, json=json_body, headers=request_headers,
                                   timeout=timeout_s)
    response = None
    body = bytearray()
    status = None
    response_headers: dict[str, str] = {}
    error = None
    too_large = False
    try:
        async with asyncio.timeout(timeout_s):
            try:
                response = await client.send(request, stream=True)
                status = response.status_code
                response_headers = dict(response.headers)
                async for chunk in response.aiter_bytes(chunk_size=64 * 1024):
                    if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                        too_large = True
                        error = "response_too_large"
                        break
                    body.extend(chunk)
            finally:
                if response is not None:
                    try:
                        await response.aclose()
                    except Exception as close_error:
                        error = error or f"response_close:{type(close_error).__name__}"
                    response = None
    except (httpx.HTTPError, TimeoutError, OSError) as caught:
        error = error or type(caught).__name__
    data = None
    if not too_large and status is not None:
        try:
            parsed = json.loads(body)
            if isinstance(parsed, dict):
                data = parsed
            else:
                error = error or "response_json_not_object"
        except (json.JSONDecodeError, UnicodeDecodeError):
            error = error or "response_not_json"
    return {"status_code": status, "headers": response_headers, "data": data,
            "body": bytes(body[:MAX_ERROR_TEXT]).decode("utf-8", errors="replace"),
            "error": error}


def _service_url(cfg: ServiceConfig) -> str:
    """Build the local gateway address from checked service settings.

    Flow: Host and port received → Build HTTP address → Return gateway URL
    """
    return f"http://{cfg.host}:{cfg.port}"


def _model_path(cfg: ServiceConfig) -> Path:
    """Resolve the selected model directory beneath the repository root.

    Flow: Model path received → Resolve relative paths from the repository root → Return path
    """
    path = Path(cfg.model["model_path"])
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def _hash_file(path: Path) -> str:
    """Hash one file without loading its full contents into memory.

    Flow: File opened → Read bounded chunks → Update SHA256 → Return hexadecimal hash
    """
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _tokenizer_identity(model_path: Path) -> dict[str, Any]:
    """Hash the available tokenizer files in the selected model directory.

    Flow: Known filenames selected → Hash existing files → Return file map and combined identity
    """
    files = {name: _hash_file(model_path / name)
             for name in TOKENIZER_FILES if (model_path / name).is_file()}
    combined = hashlib.sha256()
    for name, digest in sorted(files.items()):
        combined.update(name.encode())
        combined.update(b"\0")
        combined.update(digest.encode())
        combined.update(b"\n")
    return {"files": files, "sha256": combined.hexdigest() if files else None}


def _evaluator_hash() -> str:
    """Hash the scorer and runner source used by this collection.

    Flow: Evaluator paths selected → Hash names and bytes in fixed order → Return SHA256 hash
    """
    digest = hashlib.sha256()
    for path in (Path(__file__).with_name("quality.py"), Path(__file__)):
        digest.update(path.name.encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _service_settings(cfg: ServiceConfig) -> dict[str, Any]:
    """Return the selected gateway settings in a JSON-safe mapping.

    Flow: Checked settings received → Select service, model, admission, and timeout values → Return mapping
    """
    return {"runtime": cfg.runtime, "host": cfg.host, "port": cfg.port,
            "base_url": cfg.base_url, "model": cfg.model,
            "admission": asdict(cfg.admission), "timeouts": asdict(cfg.timeouts),
            "max_output_tokens": cfg.max_output_tokens,
            "max_body_bytes": cfg.max_body_bytes,
            "max_upload_s": cfg.max_upload_s,
            "cleanup_timeout_s": cfg.cleanup_timeout_s,
            "tokenization_timeout_s": cfg.tokenization_timeout_s,
            "send_stall_s": cfg.send_stall_s}


def _initial_outputs(cases: list[QualityCase], run_id: str) -> list[dict[str, Any]]:
    """Create one explicit result row for every case and pass.

    Flow: Cases and run identity received → Expand ordered passes → Return unattempted rows
    """
    rows = []
    for pass_number in range(1, PASSES + 1):
        for case in cases:
            rows.append({"schema_version": 1, "run_id": run_id,
                         "case_id": case.case_id, "pass_number": pass_number,
                         "client_request_id": uuid.uuid4().hex,
                         "request_id": None, "service_request_id": None,
                         "attempted": False, "generation_attempted": False,
                         "outcome": "not_attempted", "status_code": None,
                         "text": None, "usage": None, "runtime": None,
                         "model": None, "served_model_name": None,
                         "scorer": case.scorer, "expected": case.expected,
                         "prompt_tokens": None,
                         "requested_output_tokens": case.max_tokens,
                         "score": None, "reason": "not_attempted"})
    return rows


def _write_json(path: Path, data: Any) -> None:
    """Write finite JSON through an exclusive temporary file.

    Flow: Data received → Encode finite JSON → Replace destination atomically
    """
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2,
                                    allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _write_outputs(path: Path, rows: list[dict[str, Any]]) -> None:
    """Save ordered attempt records as JSONL.

    Flow: Result rows received → Encode finite JSON lines → Replace output file atomically
    """
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temporary, path)


async def _gateway_snapshot(client: httpx.AsyncClient, cfg: ServiceConfig,
                            timeout_s: float) -> dict[str, Any]:
    """Read bounded health and readiness snapshots from the gateway.

    Flow: Gateway address selected → Read health and readiness → Return both observations
    """
    root = _service_url(cfg)
    health = await _read_response(client, "GET", root + "/health", timeout_s=timeout_s)
    ready = await _read_response(client, "GET", root + "/ready", timeout_s=timeout_s)
    return {name: {"status_code": response["status_code"],
                   "data": response["data"], "error": response["error"]}
            for name, response in (("health", health), ("ready", ready))}


def _idle_health(snapshot: dict[str, Any], cfg: ServiceConfig,
                 process_id: int | None = None) -> bool:
    """Check that the selected gateway is healthy, ready, and idle.

    Flow: Health and readiness received → Check identity and empty ownership counts → Return result
    """
    health, ready = snapshot.get("health", {}), snapshot.get("ready", {})
    data, ready_data = health.get("data"), ready.get("data")
    if (health.get("status_code") != 200 or ready.get("status_code") != 200
            or health.get("error") is not None or ready.get("error") is not None
            or not isinstance(data, dict) or not isinstance(ready_data, dict)):
        return False
    admission = data.get("admission")
    recovery = data.get("recovery")
    if (data.get("ok") is not True or ready_data.get("ready") is not True
            or data.get("runtime") != cfg.runtime
            or data.get("model") != cfg.model["logical_name"]
            or type(data.get("process_id")) is not int
            or (process_id is not None and data["process_id"] != process_id)
            or not isinstance(admission, dict) or not isinstance(recovery, dict)):
        return False
    counts = ("in_flight", "queued", "intake_in_flight", "reserved_tokens_in_flight")
    if any(type(admission.get(name)) is not int or admission[name] != 0 for name in counts):
        return False
    return (type(data.get("abort_pending")) is int and data["abort_pending"] == 0
            and type(recovery.get("pending")) is int and recovery["pending"] == 0
            and recovery.get("worker_state") == "running")


async def _engine_info(engine: EngineClient) -> dict[str, Any] | None:
    """Read bounded engine adapter identity and version metadata.

    Flow: Open engine client received → Read control information → Check fields → Return safe metadata or unknown
    """
    if engine.http is None:
        return None
    result = await _read_response(engine.http, "GET", engine.root_url + "/_control/info",
                                 timeout_s=2.0)
    data = result.get("data")
    if (result.get("status_code") != 200 or result.get("error") is not None
            or not isinstance(data, dict)
            or data.get("protocol") != 2 or data.get("runtime") != engine.cfg.runtime
            or not isinstance(data.get("instance_id"), str)
            or _IDENTITY_RE.fullmatch(data["instance_id"]) is None):
        return None
    active = data.get("active")
    if not isinstance(active, dict) or any(type(value) is not int or value < 0
                                           for value in active.values()):
        return None
    process_id = data.get("process_id")
    engine_version = data.get("engine_version")
    if (type(process_id) is not int or process_id < 1
            or (engine_version is not None and not isinstance(engine_version, str))):
        return None
    return {"instance_id": data["instance_id"],
            "process_id": process_id, "engine_version": engine_version,
            "active_requests": sum(active.values())}


async def _preflight(client: httpx.AsyncClient, engine: EngineClient,
                     cfg: ServiceConfig, cases: list[QualityCase],
                     tokenizer_identity: dict[str, Any],
                     outputs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, int]]:
    """Check idle service identity and native prompt limits before generation.

    Flow: Check gateway → Bind engine identity → Count every prompt → Check context and reservation → Return evidence
    """
    snapshot = await _gateway_snapshot(client, cfg, timeout_s=2.0)
    health = snapshot.get("health", {}).get("data")
    if not _idle_health(snapshot, cfg):
        raise QualityRunError("gateway is not ready, idle, or using the declared model")
    process_id = health["process_id"]
    try:
        async with asyncio.timeout(7.0):
            engine_ready = await engine.ready()
    except TimeoutError as error:
        raise QualityRunError("selected engine identity check timed out") from error
    if not engine_ready:
        raise QualityRunError("selected engine identity check failed")
    engine_identity = await _engine_info(engine)
    if engine_identity is None or engine_identity["active_requests"] != 0:
        raise QualityRunError("selected engine identity is unavailable or active")
    if not tokenizer_identity.get("files"):
        raise QualityRunError("selected tokenizer files are unavailable")

    counts: dict[str, int] = {}
    count_errors = []
    for case in cases:
        try:
            count = await engine.count_prompt_tokens(case.prompt, cfg.tokenization_timeout_s)
            if type(count) is not int or count < 1:
                raise ValueError("native prompt count must be a positive integer")
            counts[case.case_id] = count
        except Exception as error:
            count_errors.append(f"{case.case_id}:{type(error).__name__}")
    for row in outputs:
        row["prompt_tokens"] = counts.get(row["case_id"])
    if count_errors:
        raise QualityRunError("native prompt count failed for " + ", ".join(count_errors))
    violations = []
    for case in cases:
        count = counts[case.case_id]
        model_limit = cfg.model.get("max_model_len")
        if type(model_limit) is not int or count + case.max_tokens > model_limit:
            violations.append(f"engine_context:{case.case_id}")
        if count + case.max_tokens > cfg.admission.max_tokens_in_flight:
            violations.append(f"service_token_capacity:{case.case_id}")
        if case.max_tokens > cfg.max_output_tokens:
            violations.append(f"service_output_limit:{case.case_id}")
        if case.group == "long_context" and not 2048 <= count <= 3584:
            violations.append(f"long_context_bound:{case.case_id}")
    if violations:
        raise QualityRunError("prompt preflight failed: " + ", ".join(violations))
    return {"gateway": snapshot, "process_id": process_id,
            "engine": engine_identity}, counts


async def _request_case(client: httpx.AsyncClient, cfg: ServiceConfig,
                        case: QualityCase, run_id: str, pass_number: int,
                        client_request_id: str) -> dict[str, Any]:
    """Send one collected request and check its complete response identity.

    Flow: Case and identities received → Send bounded collected request → Check response shape → Return answer or failure
    """
    budget = cfg.timeouts.budget_for(priority=1)
    client_deadline = budget + cfg.cleanup_timeout_s + 1.0
    response = await _read_response(
        client, "POST", _service_url(cfg) + "/generate", timeout_s=client_deadline,
        json_body={"prompt": case.prompt, "max_tokens": case.max_tokens,
                   "priority": 1, "stream": False},
        headers={"X-Benchmark-Run-Id": run_id,
                 "X-Benchmark-Request-Id": client_request_id,
                 "X-Benchmark-Warmup": "0"})
    status = response.get("status_code")
    headers = response.get("headers", {})
    data = response.get("data")
    result = {"attempted": True, "status_code": status,
              "outcome": "transport_error" if status is None else "http_error",
              "reason": response.get("error"), "text": None, "usage": None,
              "runtime": None, "model": None, "served_model_name": None,
              "request_id": None, "service_request_id": None, "score": None}
    if isinstance(data, dict) and isinstance(data.get("request_id"), str):
        result["request_id"] = data["request_id"]
        result["service_request_id"] = data["request_id"]
    if status != 200:
        return result
    if response.get("error") is not None:
        result.update(outcome="invalid_response", reason=response["error"])
        return result
    header_id = headers.get("x-request-id")
    valid = (isinstance(data, dict) and isinstance(data.get("text"), str)
             and (data.get("usage") is None or isinstance(data.get("usage"), dict))
             and data.get("prompt") == case.prompt
             and data.get("runtime") == cfg.runtime
             and data.get("model") == cfg.model["logical_name"]
             and data.get("served_model_name") == cfg.model["served_model_name"]
             and isinstance(data.get("request_id"), str)
             and _IDENTITY_RE.fullmatch(data["request_id"]) is not None
             and (header_id is None or header_id == data.get("request_id")))
    if not valid:
        result.update(outcome="invalid_response", reason="response_identity_or_shape_mismatch")
        return result
    usage = data["usage"]
    if usage is not None and (any(not isinstance(key, str) for key in usage)
                              or any(type(value) is not int or value < 0
                                     for value in usage.values())):
        result.update(outcome="invalid_response", reason="invalid_usage_shape")
        return result
    score = score_case(case, data["text"])
    result.update(outcome="completed", reason=score.get("reason"),
                  text=data["text"], usage=usage, runtime=data["runtime"],
                  model=data["model"], served_model_name=data["served_model_name"],
                  request_id=data["request_id"], service_request_id=data["request_id"],
                  score=score)
    return result


async def _wait_for_idle(client: httpx.AsyncClient, engine: EngineClient,
                         cfg: ServiceConfig, process_id: int | None,
                         engine_instance_id: str | None) -> dict[str, Any]:
    """Check final gateway and engine cleanup within the configured bound.

    Flow: Cleanup deadline set → Poll health at bounded intervals → Check identities and ownership → Return final evidence
    """
    deadline = time.monotonic() + cfg.cleanup_timeout_s
    latest: dict[str, Any] = {"gateway": None, "engine": None, "idle": False}
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            return latest
        try:
            async with asyncio.timeout(remaining):
                snapshot = await _gateway_snapshot(client, cfg,
                                                   timeout_s=min(1.0, remaining))
                engine_ok = await engine.ready()
                engine_identity = await _engine_info(engine) if engine_ok else None
        except TimeoutError:
            return latest
        engine_stable = (engine_identity is not None
                         and engine_identity.get("instance_id") == engine_instance_id
                         and engine_identity.get("active_requests") == 0)
        idle = (_idle_health(snapshot, cfg, process_id)
                and engine_stable)
        latest = {"gateway": snapshot, "engine": engine_identity, "idle": idle}
        if idle or time.monotonic() >= deadline:
            return latest
        await asyncio.sleep(min(0.1, max(0.0, deadline - time.monotonic())))


def _summary(cases: list[QualityCase], rows: list[dict[str, Any]],
             collection_complete: bool, final_idle: bool) -> dict[str, Any]:
    """Summarize coverage, scoring, and the absolute quality gate.

    Flow: Cases and attempts received → Count outcomes by group → Apply complete-pass rule → Return summary
    """
    scores = [row["score"] for row in rows if isinstance(row.get("score"), dict)]
    passed = sum(score.get("passed") is True for score in scores)
    failed = sum(score.get("passed") is False for score in scores)
    completed = sum(row.get("outcome") == "completed" for row in rows)
    attempted = sum(row.get("attempted") is True for row in rows)
    groups = {}
    for group in ("short_exact", "short_numeric", "long_context"):
        group_ids = {case.case_id for case in cases if case.group == group}
        group_scores = [row["score"] for row in rows
                        if row.get("case_id") in group_ids and isinstance(row.get("score"), dict)]
        groups[group] = {"cases": len(group_ids), "attempts": len(group_scores),
                         "passed": sum(score.get("passed") is True for score in group_scores),
                         "failed": sum(score.get("passed") is False for score in group_scores)}
    expected = len(cases) * PASSES
    failure_reasons = [row.get("reason") for row in rows
                       if row.get("outcome") not in ("completed", "not_attempted")]
    failure_reasons.extend(score.get("reason") for score in scores
                           if score.get("passed") is False)
    return {"schema_version": 1, "case_count": len(cases), "pass_count": PASSES,
            "expected_attempts": expected, "attempted": attempted, "completed": completed,
            "passed": passed, "failed": failed,
            "unattempted": expected - attempted,
            "groups": groups,
            "failure_reasons": failure_reasons,
            "collection_complete": collection_complete, "final_idle": final_idle,
            "accepted": (collection_complete and final_idle and completed == expected
                         and passed == expected and failed == 0)}


def _report(summary: dict[str, Any], rows: list[dict[str, Any]],
            label: str, run_id: str) -> str:
    """Render a concise report from saved quality evidence.

    Flow: Label and results received → Render suite status and attempt rows → Return Markdown
    """
    lines = ["# Numerical answer quality run", "", f"Label: {html.escape(label, quote=False)}",
             f"Run ID: `{run_id}`", f"Accepted: {str(summary['accepted']).lower()}",
             f"Coverage: {summary['completed']}/{summary['expected_attempts']} completed",
             f"Correct: {summary['passed']}/{summary['expected_attempts']}", "",
             "| Pass | Case | Outcome | Answer | Result |",
             "|---:|---|---|---|---|"]
    for row in rows:
        answer = row.get("text")
        answer = "" if answer is None else html.escape(str(answer), quote=False)
        answer = answer.replace("|", "\\|").replace("\r", " ").replace("\n", " ")
        score = row.get("score") or {}
        result = "unknown" if score.get("passed") is None else str(score["passed"]).lower()
        lines.append(f"| {row['pass_number']} | {row['case_id']} | {row['outcome']} | {answer} | {result} |")
    lines.extend(["", "This suite checks twelve fixed cases with three ordered passes.",
                  "It does not establish broad reasoning or general model quality.",
                  "Repeated cases do not count as independent questions."])
    return "\n".join(lines) + "\n"


async def run_quality(service_config: str | Path, cases_path: str | Path,
                      label: str, engine_python: str | Path | None = None,
                      transport: httpx.AsyncBaseTransport | None = None,
                      output_root: str | Path | None = None) -> Path:
    """Collect three serial passes and save complete or partial run evidence.

    Flow: Load settings and cases → Select output root → Collect answers → Check cleanup → Save artifacts
    """
    if (not isinstance(label, str) or not label.strip() or len(label) > 128
            or any(ord(char) < 32 or ord(char) == 127 for char in label)):
        raise ValueError("label must contain 1 to 128 characters")
    label = label.strip()
    cfg = load_service_config(service_config)
    fixture = Path(cases_path)
    if not fixture.is_absolute():
        fixture = ROOT / fixture
    cases = load_cases(fixture)
    with fixture.open("rb") as stream:
        fixture_bytes = stream.read(MAX_CASE_FILE_BYTES + 1)
    if len(fixture_bytes) > MAX_CASE_FILE_BYTES:
        raise ValueError("case file exceeds one mebibyte")
    run_id = uuid.uuid4().hex
    selected_root = RESULTS_ROOT if output_root is None else Path(output_root)
    if not selected_root.is_absolute():
        selected_root = ROOT / selected_root
    selected_root.mkdir(parents=True, exist_ok=True)
    run_dir = selected_root / f"quality-{run_id}"
    run_dir.mkdir(parents=True, exist_ok=False)
    case_snapshot = run_dir / "cases.jsonl"
    case_snapshot.write_bytes(fixture_bytes)
    if load_cases(case_snapshot) != cases:
        raise QualityRunError("case file changed while the run was starting")

    outputs = _initial_outputs(cases, run_id)
    outputs_path = run_dir / "outputs.jsonl"
    _write_outputs(outputs_path, outputs)
    cases_hash = hashlib.sha256(fixture_bytes).hexdigest()
    selected_model_path = _model_path(cfg)
    tokenizer_identity: dict[str, Any] = {"files": {}, "sha256": None}
    tokenizer_error = None
    try:
        tokenizer_identity = await asyncio.to_thread(_tokenizer_identity, selected_model_path)
    except OSError as error:
        tokenizer_error = type(error).__name__
    evaluator_hash = _evaluator_hash()
    selected_engine_python = Path(engine_python) if engine_python is not None else (
        ROOT / (".venv" if cfg.runtime == "vllm" else ".venv-sglang") / "bin" / "python")
    if not selected_engine_python.is_absolute():
        selected_engine_python = ROOT / selected_engine_python
    if not selected_engine_python.is_file():
        selected_engine_python = None
    service_settings = _service_settings(cfg)
    prompt_counts: dict[str, int | None] = {case.case_id: None for case in cases}
    quality_settings = {"scorer_version": SCORER_VERSION,
                        "protocol_version": PROTOCOL_VERSION,
                        "evaluator_hash": evaluator_hash,
                        "tokenizer_identity": tokenizer_identity.get("files", {}),
                        "prompt_counts": prompt_counts,
                        "logical_model": cfg.model["logical_name"]}
    manifest: dict[str, Any] = {
        "schema_version": 1, "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": {"service_config": str(service_config), "label": label},
        "config_hash": hash_config(service_settings),
        "workload": {"cases_sha256": cases_hash, "case_count": len(cases),
                     "pass_count": PASSES, "case_ids": [case.case_id for case in cases]},
        "workload_hash": cases_hash,
        "seed": None, "command": ["python", "-m", "evaluation.run_quality", "run"],
        "environment": {}, "model": None,
        "settings": {"service": service_settings, "quality": quality_settings,
                     "engine_python": (None if selected_engine_python is None
                                       else str(selected_engine_python))},
        "measurement": {"protocol": "serial gateway requests with stream=false",
                        "evaluator_hash": evaluator_hash,
                        "tokenizer_sha256": tokenizer_identity.get("sha256"),
                        "tokenizer_error": tokenizer_error,
                        "source_snapshot": None, "source_error": None,
                        "initial_gateway": None, "final_gateway": None,
                        "initial_engine": None, "final_engine": None,
                        "collection_complete": False, "final_idle": False},
        "warmup": 0, "duration_s": None, "endpoint": _service_url(cfg),
        "mode": "quality", "notes": ["Model weight content is not verified by header identity."],
        "artifacts": {"cases": "cases.jsonl", "outputs": "outputs.jsonl",
                      "summary": "summary.json", "report": "report.md"},
        "run_status": "incomplete", "stop_reason": None,
        "started_monotonic_s": time.monotonic(), "finished_monotonic_s": None}

    environment_error = None
    model_error = None
    source_error = None
    try:
        manifest["environment"] = await asyncio.to_thread(
            capture_environment,
            None if selected_engine_python is None else str(selected_engine_python))
    except Exception as error:
        environment_error = type(error).__name__
    try:
        manifest["model"] = await asyncio.to_thread(capture_model_revision, selected_model_path)
        manifest["model"].update(logical_name=cfg.model["logical_name"],
                                 runtime=cfg.runtime,
                                 served_model_name=cfg.model["served_model_name"])
    except Exception as error:
        model_error = type(error).__name__
    try:
        manifest["measurement"]["source_snapshot"] = await asyncio.to_thread(
            capture_source_snapshot, ROOT)
    except Exception as error:
        source_error = type(error).__name__
    manifest["measurement"].update(environment_error=environment_error,
                                   model_error=model_error,
                                   source_error=source_error)
    _write_outputs(outputs_path, outputs)
    write_manifest(run_dir / "manifest.json", manifest)

    client = httpx.AsyncClient(transport=transport, timeout=None, trust_env=False)
    engine = EngineClient(cfg, transport=transport)
    started = time.monotonic()
    stop_reason = None
    initial_process_id = None
    initial_engine_id = None
    collection_complete = False
    cancelled = False
    final = {"gateway": None, "engine": None, "idle": False}
    try:
        await engine.open()
        preflight, counts = await _preflight(client, engine, cfg, cases,
                                             tokenizer_identity, outputs)
        initial_process_id = preflight["process_id"]
        initial_engine_id = preflight["engine"]["instance_id"]
        manifest["measurement"]["initial_gateway"] = preflight["gateway"]
        manifest["measurement"]["initial_engine"] = preflight["engine"]
        prompt_counts.update(counts)
        for row in outputs:
            row["prompt_tokens"] = counts[row["case_id"]]
        for pass_offset in range(PASSES):
            for case_index, case in enumerate(cases):
                output_index = pass_offset * len(cases) + case_index
                row = outputs[output_index]
                row.update(attempted=True, generation_attempted=True, outcome="in_progress",
                           reason=None)
                _write_outputs(outputs_path, outputs)
                outcome = await _request_case(client, cfg, case, run_id,
                                              pass_offset + 1,
                                              row["client_request_id"])
                row.update(outcome)
                if outcome["outcome"] != "completed":
                    row["reason"] = outcome.get("reason") or outcome["outcome"]
                    _write_outputs(outputs_path, outputs)
                    raise QualityRunError(f"request failed for {case.case_id} pass {pass_offset + 1}")
                _write_outputs(outputs_path, outputs)
        collection_complete = True
    except QualityRunError as error:
        stop_reason = str(error)
    except asyncio.CancelledError:
        stop_reason = "collection_cancelled"
        cancelled = True
        for row in outputs:
            if row["outcome"] == "in_progress":
                row.update(outcome="cancelled", reason=stop_reason)
        try:
            _write_outputs(outputs_path, outputs)
        except OSError:
            pass
    except Exception as error:
        stop_reason = f"collection_error:{type(error).__name__}"
        for row in outputs:
            if row["outcome"] == "in_progress":
                row.update(outcome="runner_error", reason=stop_reason)
        try:
            _write_outputs(outputs_path, outputs)
        except OSError:
            pass
    finally:
        manifest["measurement"]["collection_complete"] = collection_complete
        if client is not None:
            try:
                final = await _wait_for_idle(client, engine, cfg, initial_process_id,
                                             initial_engine_id)
            except asyncio.CancelledError:
                stop_reason = stop_reason or "final_check_cancelled"
                cancelled = True
            except Exception as error:
                stop_reason = stop_reason or f"final_check_error:{type(error).__name__}"
            manifest["measurement"]["final_gateway"] = final.get("gateway")
            manifest["measurement"]["final_engine"] = final.get("engine")
            manifest["measurement"]["final_idle"] = final.get("idle") is True
        try:
            await engine.close()
        except Exception as error:
            stop_reason = stop_reason or f"engine_close_error:{type(error).__name__}"
            final["idle"] = False
        try:
            await client.aclose()
        except Exception as error:
            stop_reason = stop_reason or f"gateway_close_error:{type(error).__name__}"
            final["idle"] = False

    final_idle = final.get("idle") is True
    manifest["measurement"]["final_idle"] = final_idle
    status_complete = collection_complete and final_idle
    manifest["run_status"] = "completed" if status_complete else "incomplete"
    manifest["stop_reason"] = stop_reason or (None if status_complete else "final_service_checks_failed")
    manifest["finished_monotonic_s"] = time.monotonic()
    manifest["duration_s"] = max(0.0, manifest["finished_monotonic_s"]
                                  - manifest["started_monotonic_s"])
    summary = _summary(cases, outputs, collection_complete, final_idle)
    if stop_reason and not summary["failure_reasons"]:
        summary["failure_reasons"].append(stop_reason)
    _write_outputs(outputs_path, outputs)
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "report.md").write_text(_report(summary, outputs, label, run_id), encoding="utf-8")
    write_manifest(run_dir / "manifest.json", manifest)
    if cancelled:
        raise asyncio.CancelledError
    return run_dir


def main(argv: list[str] | None = None) -> int:
    """Run collection or compare saved runs from the command line.

    Flow: Parse command → Run collection or offline comparison → Print finite JSON → Return status
    """
    parser = argparse.ArgumentParser(description="Collect and compare fixed numerical quality cases.")
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run", help="collect three serial passes")
    run_parser.add_argument("--service-config", default="configs/service.yaml")
    run_parser.add_argument("--cases", default="evaluation/cases.jsonl")
    run_parser.add_argument("--label", required=True)
    run_parser.add_argument("--engine-python")
    run_parser.add_argument("--output-root")
    compare_parser = commands.add_parser("compare", help="compare two saved runs")
    compare_parser.add_argument("--baseline", required=True)
    compare_parser.add_argument("--candidate", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "run":
            run_dir = asyncio.run(run_quality(args.service_config, args.cases,
                                              args.label, args.engine_python,
                                              output_root=args.output_root))
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            print(json.dumps({"run_dir": str(run_dir), "accepted": summary["accepted"],
                              "run_status": json.loads((run_dir / "manifest.json").read_text())[
                                  "run_status"]}, allow_nan=False))
            return 0 if summary["accepted"] else 1
        result = compare_outputs(args.baseline, args.candidate)
        print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        return 0 if result.get("accepted") is True else 1
    except (OSError, ValueError, QualityRunError, httpx.HTTPError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
