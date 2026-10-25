"""Build a report from saved stress campaign evidence.

JSON means JavaScript Object Notation. JSONL stores one JSON record per line.
HTTP means Hypertext Transfer Protocol. GPU means graphics processing unit.
MiB means 1,048,576 bytes.
Flow: Campaign files supplied → Check artifacts → Summarize run windows and memory → Write the report
"""
from __future__ import annotations

from collections import Counter
import json
import math
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import statistics
from typing import Any

_SESSION = re.compile(r"session-(\d{2})\Z")
_ATTEMPT = re.compile(r"attempt-([A-Za-z0-9][A-Za-z0-9._-]{0,127})\Z")
_OK = {"completed", "success"}
_REJECT = {"queue_full", "intake_full"}
_LATENCIES = ("total_ms", "first_output_ms", "ttft_ms", "tpot_ms",
              "engine_ttft_ms", "engine_tpot_ms", "queue_wait_ms", "upstream_ms")


def _finite(value: Any) -> bool:
    """Check whether a value is a finite number.

    Flow: Value supplied → Check numeric type and finite range → Return the result
    """
    return type(value) in (int, float) and math.isfinite(value)


def _percentiles(values: list[float]) -> dict[str, Any]:
    """Calculate nearest-rank percentiles with the required tail coverage.

    Flow: Samples supplied → Sort values → Calculate covered percentiles → Return values and coverage
    """
    ordered = sorted(values)
    count = len(ordered)

    def select(percent: int) -> float | None:
        """Select one nearest-rank sample.

        Flow: Sorted values and percentile supplied → Calculate rank → Return value or null
        """
        return float(ordered[math.ceil(percent * count / 100) - 1]) if count else None

    return {"n": count, "p10": select(10), "p50": select(50), "p90": select(90),
            "p95": select(95) if count >= 400 else None,
            "p99": select(99) if count >= 2000 else None,
            "tail_coverage": {"p95": "available" if count >= 400 else "insufficient_samples",
                              "p99": "available" if count >= 2000 else "insufficient_samples"}}


def summarize_windows(records: list[dict], started: float | None,
                      finished: float | None) -> dict[str, Any]:
    """Summarize request outcomes, latency, and throughput within one run window.

    Count HTTP 429 queue rejections separately from other failed requests.
    Flow: Records and window supplied → Exclude warmup → Count outcomes → Summarize latency and rates → Return evidence
    """
    valid = _finite(started) and _finite(finished) and finished > started
    measured = []
    for row in records:
        if not isinstance(row, dict) or row.get("warmup") is True:
            continue
        stamp = row.get("scheduled_monotonic_s")
        if not _finite(stamp):
            stamp = row.get("sent_monotonic_s")
        if valid and _finite(stamp) and not started <= stamp <= finished:
            continue
        measured.append(row)
    outcomes = Counter(str(row.get("outcome") or "unknown") for row in measured)
    complete = [row for row in measured
                if isinstance(row.get("outcome"), str) and row["outcome"] in _OK]
    rejected = [row for row in measured
                if row.get("status_code") == 429 and isinstance(row.get("outcome"), str)
                and row["outcome"] in _REJECT]
    unknown, elapsed = outcomes.get("unknown", 0), float(finished - started) if valid else None
    latency = {}
    for field in _LATENCIES:
        values = [float(row[field]) for row in complete
                  if _finite(row.get(field)) and row[field] >= 0]
        latency[field] = _percentiles(values)
    tokens = [row.get("completion_tokens", row.get("tokens")) for row in complete]
    known = [value for value in tokens if type(value) is int and value >= 0]
    known_rate = sum(known) / elapsed if elapsed and known else None
    full_rate = sum(known) / elapsed if elapsed and len(known) == len(complete) else None
    return {"window": {"started_monotonic_s": started if valid else None,
                       "finished_monotonic_s": finished if valid else None, "elapsed_s": elapsed},
            "requests": {"measured": len(measured), "completed": len(complete),
                         "failed": len(measured) - len(complete) - unknown - len(rejected),
                         "unknown": unknown, "outcomes": dict(sorted(outcomes.items()))},
            "overload_rejections": {"http_429_queue_full": len(rejected)},
            "throughput": {"completed_requests_per_s": len(complete) / elapsed if elapsed else None,
                           "output_tokens_per_s": full_rate, "known_output_tokens_per_s": known_rate},
            "latency_ms": latency}


def _variation(values: list[float]) -> dict[str, Any]:
    """Summarize ordered numeric samples without replacing missing data.

    Flow: Ordered values supplied → Keep finite measurements → Calculate variation → Return values or nulls
    """
    selected = [float(value) for value in values if _finite(value)]
    if not selected:
        return {"n": 0, "first": None, "last": None, "min": None, "median": None,
                "max": None, "delta": None}
    return {"n": len(selected), "first": selected[0], "last": selected[-1],
            "min": min(selected), "median": statistics.median(selected),
            "max": max(selected), "delta": selected[-1] - selected[0]}


def summarize_memory(samples: list[dict], steady_started: float | None,
                     steady_finished: float | None) -> dict[str, Any]:
    """Summarize GPU, host, and process memory within the steady window.

    Flow: Samples and window supplied → Select in-window values → Calculate growth and range → Return evidence or null
    """
    valid = (_finite(steady_started) and _finite(steady_finished)
             and steady_finished >= steady_started)
    rows = [row for row in samples if isinstance(row, dict) and _finite(row.get("time_monotonic_s"))
            and valid and steady_started <= row["time_monotonic_s"] <= steady_finished]
    rows.sort(key=lambda row: row["time_monotonic_s"])
    result = {"steady_window": {"started_monotonic_s": steady_started if valid else None,
                               "finished_monotonic_s": steady_finished if valid else None,
                               "elapsed_s": steady_finished - steady_started if valid else None},
              "sample_count": len(rows)}
    for name, container, field in (
        ("gpu_used_mib", "gpu", "used_mib"),
        ("host_used_mib", "host", "available_mib"),
        ("host_swap_used_mib", "host", "swap_used_mib"),
        ("process_rss_mib", "processes", "rss_mib"),
        ("process_pss_mib", "processes", "pss_mib"),
    ):
        values = []
        for row in rows:
            source = row.get(container)
            if not isinstance(source, dict):
                continue
            value = _host_used(source) if name == "host_used_mib" else source.get(field)
            if _finite(value) and value >= 0:
                values.append(float(value))
        result[name] = ({"n": len(values), "first_mib": values[0], "last_mib": values[-1],
                         "growth_mib": values[-1] - values[0], "min_mib": min(values), "max_mib": max(values)}
                        if values else {"n": 0, "first_mib": None, "last_mib": None,
                                        "growth_mib": None, "min_mib": None, "max_mib": None})
    temperatures = []
    for row in rows:
        gpu = row.get("gpu")
        value = gpu.get("temp_c") if isinstance(gpu, dict) else None
        if _finite(value):
            temperatures.append(float(value))
    result["gpu_temperature_c"] = _variation(temperatures)
    return result


def _host_used(host: dict) -> float | None:
    """Calculate host memory use from measured total and available memory.

    Flow: Host sample supplied → Check total and available values → Return difference or null
    """
    total, available = host.get("total_mib"), host.get("available_mib")
    return total - available if _finite(total) and _finite(available) and total >= available else None


def _endpoint(probe: dict, name: str) -> tuple[Any, Any] | None:
    """Read one saved readiness probe response.

    Flow: Probe mapping and endpoint name supplied → Check saved status and body → Return response or null
    """
    value = probe.get(name)
    if isinstance(value, list) and len(value) == 2:
        return value[0], value[1]
    return None


def _recovery_safety(samples: list[dict] | None, phase_name: str,
                     started: float | None = None, finished: float | None = None) -> dict[str, Any]:
    """Summarize saved hardware and readiness samples for one recovery phase.

    Flow: Safety rows and phase supplied → Select tagged or in-window rows → Summarize health evidence
    """
    phase_key = phase_name.replace("-", "_")
    valid_window = (_finite(started) and _finite(finished) and finished >= started)
    if samples is None:
        rows = None
    else:
        tagged = [row for row in samples if isinstance(row, dict)
                  and isinstance(row.get("phase"), str)
                  and row["phase"].replace("-", "_") == phase_key]
        if valid_window:
            rows = [row for row in samples if isinstance(row, dict)
                    and _finite(row.get("time_monotonic_s"))
                    and started <= row["time_monotonic_s"] <= finished]
        elif tagged or not samples:
            rows = tagged
        else:
            rows = None
    selected = rows or []
    selected.sort(key=lambda row: row.get("time_monotonic_s", 0) if _finite(row.get("time_monotonic_s")) else 0)

    def values(container: str, field: str) -> list[float]:
        """Collect finite non-negative values from selected safety rows.

        Flow: Container and field supplied → Read selected rows → Return measured values
        """
        output = []
        for row in selected:
            block = row.get(container)
            value = block.get(field) if isinstance(block, dict) else None
            if _finite(value) and value >= 0:
                output.append(float(value))
        return output

    def count_matching(items: list[Any], predicate) -> dict[str, int | None]:
        """Count matching values while retaining unknown measurements.

        Flow: Values and predicate supplied → Count observed and matching values → Return counts or nulls
        """
        return {"observed": len(items) or None,
                "matching": sum(predicate(item) for item in items) if items else None}

    temperatures = values("gpu", "temp_c")
    throttle = [row["gpu"].get("thermal_throttle") for row in selected
                if isinstance(row.get("gpu"), dict)
                and type(row["gpu"].get("thermal_throttle")) is bool]
    readiness_probes = [row.get("health") for row in selected if isinstance(row.get("health"), dict)]
    health_responses = [(probe, _endpoint(probe, "health")) for probe in readiness_probes]
    ready_responses = [(probe, _endpoint(probe, "ready")) for probe in readiness_probes]
    health_seen = [(probe, response) for probe, response in health_responses if response is not None]
    ready_seen = [(probe, response) for probe, response in ready_responses if response is not None]

    def body(response: tuple[Any, Any] | None) -> dict:
        """Return a saved endpoint body when it is a mapping.

        Flow: Saved response supplied → Check body type → Return mapping or empty mapping
        """
        value = response[1] if response else None
        return value if isinstance(value, dict) else {}

    recovery_states = []
    registration_failures = []
    identities = []
    for probe in readiness_probes:
        health_response = _endpoint(probe, "health")
        health_body = body(health_response)
        recovery = health_body.get("recovery")
        if isinstance(recovery, dict):
            state = recovery.get("worker_state")
            if isinstance(state, str):
                recovery_states.append(state)
            failures = recovery.get("registration_failures")
            if _finite(failures) and failures >= 0:
                registration_failures.append(failures)
        engine_body = body(_endpoint(probe, "engine"))
        identity = engine_body.get("instance_id")
        if isinstance(identity, str) and identity:
            identities.append(identity)

    power_statuses = sorted({row["power"]["line_status"] for row in selected
                             if isinstance(row.get("power"), dict)
                             and isinstance(row["power"].get("line_status"), str)})
    clock_reasons = sorted({reason for row in selected
                            if isinstance(row.get("gpu"), dict)
                            for reason in (row["gpu"].get("clock_event_reasons")
                                           if isinstance(row["gpu"].get("clock_event_reasons"), list)
                                           else [row["gpu"].get("clock_event_reasons")])
                            if isinstance(reason, str) and reason})

    return {
        "sample_count": len(selected) if rows is not None else None,
        "window": {"started_monotonic_s": started if valid_window else None,
                   "finished_monotonic_s": finished if valid_window else None},
        "gpu_temperature_c": _variation(temperatures),
        "gpu_thermal_throttle": {
            "observed": len(throttle) or None,
            "true_samples": sum(value is True for value in throttle) if throttle else None,
            "false_samples": sum(value is False for value in throttle) if throttle else None,
        },
        "host_available_mib": _variation(values("host", "available_mib")),
        "host_swap_used_mib": _variation(values("host", "swap_used_mib")),
        "power_line_statuses": power_statuses or None,
        "gpu_clock_event_reasons": clock_reasons or None,
        "readiness": {
            "probe_samples": len(readiness_probes) or None,
            "health_ok": count_matching(
                health_seen,
                lambda pair: pair[1][0] == 200 and body(pair[1]).get("ok") is True),
            "ready_true": count_matching(
                ready_seen,
                lambda pair: pair[1][0] == 200 and body(pair[1]).get("ready") is True),
            "recovery_worker_running": count_matching(recovery_states, lambda state: state == "running"),
            "registration_failures_zero": count_matching(
                registration_failures, lambda value: value == 0),
            "engine_identity_present": count_matching(identities, lambda value: bool(value)),
        },
    }


def _read_json(path: Path, root: Path, issues: list[str]) -> dict | None:
    """Read one JSON mapping and record missing or corrupt files.

    Flow: File supplied → Read JSON → Check mapping → Return data or issue
    """
    label = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    if not path.is_file():
        issues.append(f"Missing file: {label}")
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        issues.append(f"Unreadable JSON: {label} ({type(error).__name__})")
        return None
    if not isinstance(value, dict):
        issues.append(f"JSON must contain a mapping: {label}")
        return None
    return value


def _read_jsonl(path: Path, root: Path, issues: list[str]) -> list[dict]:
    """Read valid JSON mappings and retain JSONL line errors.

    Flow: JSONL path supplied → Read each line → Keep mappings → Record invalid lines → Return records
    """
    label = path.relative_to(root).as_posix() if path.is_relative_to(root) else str(path)
    if not path.is_file():
        issues.append(f"Missing file: {label}")
        return []
    rows = []
    try:
        with path.open(encoding="utf-8") as stream:
            for number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    value = json.loads(line)
                except json.JSONDecodeError:
                    issues.append(f"Corrupt JSONL: {label}:{number}")
                    continue
                if isinstance(value, dict):
                    rows.append(value)
                else:
                    issues.append(f"JSONL record must contain a mapping: {label}:{number}")
    except (OSError, UnicodeError) as error:
        issues.append(f"Unreadable JSONL: {label} ({type(error).__name__})")
    return rows


def _inside(base: Path, value: Any, root: Path, issues: list[str], label: str) -> Path | None:
    """Resolve a relative artifact path inside its attempt and campaign.

    Flow: Path and boundaries supplied → Reject absolute or parent paths → Check containment → Return path or issue
    """
    if not isinstance(value, str) or not value.strip():
        issues.append(f"Missing relative path: {label}")
        return None
    normalized = value.replace("\\", "/")
    posix, windows = PurePosixPath(normalized), PureWindowsPath(value)
    if posix.is_absolute() or windows.is_absolute() or windows.drive or ".." in posix.parts:
        issues.append(f"Invalid relative path: {label}")
        return None
    try:
        path = (base / Path(*posix.parts)).resolve()
        path.relative_to(base.resolve())
        path.relative_to(root.resolve())
    except (OSError, ValueError):
        issues.append(f"Path escapes campaign or attempt: {label}")
        return None
    return path


def _suite_run_path(value: Any, suite_dir: Path, root: Path,
                    issues: list[str], label: str) -> Path | None:
    """Resolve a suite run directory inside its suite and campaign.

    Flow: Suite path supplied → Resolve location → Check both boundaries → Return path or issue
    """
    if not isinstance(value, str) or not value.strip():
        issues.append(f"Missing suite run path: {label}")
        return None
    path = Path(value)
    if PureWindowsPath(value).drive and not path.is_absolute():
        issues.append(f"Invalid suite run path: {label}")
        return None
    try:
        resolved = (path if path.is_absolute() else suite_dir / path).resolve()
        resolved.relative_to(suite_dir.resolve())
        resolved.relative_to(root.resolve())
    except (OSError, ValueError):
        issues.append(f"Suite run path escapes campaign or suite: {label}")
        return None
    return resolved


def _read_run(path: Path, root: Path, issues: list[str]) -> dict[str, Any]:
    """Read the four artifacts from one normal benchmark run.

    Flow: Run directory supplied → Read manifest, summary, and JSONL records → Summarize window → Return evidence
    """
    if not path.is_dir():
        issues.append(f"Missing run directory: {path.relative_to(root)}")
    manifest = _read_json(path / "manifest.json", root, issues) or {}
    summary = _read_json(path / "summary.json", root, issues)
    request_path = path / "requests.jsonl"
    records = _read_jsonl(request_path, root, issues)
    if not request_path.is_file():
        records = None
    samples = _read_jsonl(path / "samples.jsonl", root, issues)
    window = (summarize_windows(records, manifest.get("started_monotonic_s"),
                                manifest.get("finished_monotonic_s")) if records is not None else None)
    return {"run_dir_resolved": str(path), "manifest": manifest, "summary": summary,
            "records": records, "samples": samples, "window": window}


def _steady_bounds(attempt: dict) -> tuple[float | None, float | None]:
    """Find explicit or named steady phase boundaries for memory summaries.

    Flow: Attempt supplied → Read explicit or steady phase bounds → Return boundaries or null
    """
    session = attempt.get("session") or {}
    start, finish = session.get("steady_started_monotonic_s"), session.get("steady_finished_monotonic_s")
    if _finite(start) and _finite(finish) and finish >= start:
        return float(start), float(finish)
    windows = []
    for phase in attempt["phases"]:
        if "steady" not in f"{phase.get('name', '')} {phase.get('kind', '')}".lower():
            continue
        for run in phase.get("runs", []) or [phase]:
            window = (run.get("window") or {}).get("window") or {}
            if _finite(window.get("started_monotonic_s")) and _finite(window.get("finished_monotonic_s")):
                windows.append((window["started_monotonic_s"], window["finished_monotonic_s"]))
    return (min(row[0] for row in windows), max(row[1] for row in windows)) if windows else (None, None)


def check_artifacts(campaign_dir: str | Path) -> dict[str, Any]:
    """Check campaign, session, and run artifacts without changing them.

    Flow: Campaign directory supplied → Check metadata and paths → Read existing files → Return evidence and issues
    """
    root = Path(campaign_dir).resolve()
    issues: list[str] = []
    campaign = _read_json(root / "campaign.json", root, issues)
    if campaign and (type(campaign.get("schema_version")) is not int or campaign.get("schema_version") != 1):
        issues.append("campaign.json has an unsupported schema_version")
    if campaign and campaign.get("runtime") != "vllm":
        issues.append("campaign.json runtime must be vllm")
    if campaign:
        for field in ("calibration", "source_snapshot", "model", "created_utc"):
            if field == "source_snapshot" and "source" in campaign:
                continue
            if field not in campaign:
                issues.append(f"campaign.json is missing {field}")
    campaign_id = campaign.get("campaign_id") if campaign else None
    if not isinstance(campaign_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", campaign_id):
        issues.append("campaign_id is missing or invalid")
    expected = campaign.get("expected_sessions", 3) if campaign else 3
    if type(expected) is not int or not 1 <= expected <= 99:
        issues.append("expected_sessions is invalid")
        expected = 3

    session_dirs = {}
    try:
        children = list(root.iterdir())
    except OSError:
        children = []
        issues.append("Campaign directory cannot be read")
    for child in children:
        match = _SESSION.fullmatch(child.name)
        if child.name.startswith("session-") and not match:
            issues.append(f"Invalid session id: {child.name}")
        if match:
            number = int(match.group(1))
            try:
                child.resolve().relative_to(root)
            except (OSError, ValueError):
                issues.append(f"Session path escapes campaign: {child.name}")
                continue
            session_dirs[number] = child.resolve()

    attempts, present_sessions, valid_sessions = [], set(), set()
    for number, session_dir in sorted(session_dirs.items()):
        if number < 1 or number > expected:
            issues.append(f"Session id is outside expected_sessions: {session_dir.name}")
        try:
            folders = list(session_dir.iterdir())
        except OSError:
            folders = []
            issues.append(f"Session directory cannot be read: {session_dir.name}")
        for folder in sorted(folders, key=lambda item: item.name):
            if not folder.name.startswith("attempt-"):
                continue
            match = _ATTEMPT.fullmatch(folder.name)
            if not match:
                issues.append(f"Invalid attempt id: {folder.name}")
                continue
            try:
                folder.resolve().relative_to(session_dir.resolve())
            except (OSError, ValueError):
                issues.append(f"Attempt path escapes session: {folder.name}")
                continue

            session_path = folder / "session.json"
            session = _read_json(session_path, root, issues)
            if session:
                schema_ok = type(session.get("schema_version")) is int and session.get("schema_version") == 1
                number_ok = type(session.get("session_number")) is int and session.get("session_number") == number
                status_ok = isinstance(session.get("status"), str) and session.get("status") in {"running", "completed", "stopped", "failed"}
                if not schema_ok:
                    issues.append(f"Unsupported session schema: {session_path.relative_to(root).as_posix()}")
                if not number_ok:
                    issues.append(f"Session number does not match directory: {session_path.relative_to(root).as_posix()}")
                if not status_ok:
                    issues.append(f"Invalid session status: {session_path.relative_to(root).as_posix()}")
                if schema_ok and number_ok and status_ok:
                    present_sessions.add(number)
                    if session.get("status") == "completed":
                        valid_sessions.add(number)

            source_phases = session.get("phases", []) if session else []
            if not isinstance(source_phases, list):
                issues.append(f"phases must be a list: {session_path.relative_to(root).as_posix()}")
                source_phases = []
            phases = []
            for index, item in enumerate(source_phases):
                label = f"{session_path.relative_to(root).as_posix()} phases[{index}]"
                if not isinstance(item, dict):
                    issues.append(f"Phase must contain a mapping: {label}")
                    continue
                phase = dict(item)
                phase.setdefault("name", "unknown")
                phase.setdefault("kind", "unknown")
                no_run_expected = (
                    phase.get("run_dir") is None
                    and (phase.get("status") != "completed" or phase.get("kind") == "idle")
                )
                run_path = (None if no_run_expected else
                            _inside(folder, phase.get("run_dir"), root, issues, f"{label}.run_dir"))
                phase["run_dir_resolved"] = str(run_path) if run_path else None
                if phase["kind"] == "idea_suite":
                    suite = _read_json(run_path / "suite.json", root, issues) if run_path else None
                    phase["suite"], phase["runs"] = suite, []
                    suite_runs = suite.get("runs", []) if suite else []
                    if not isinstance(suite_runs, list):
                        issues.append(f"Suite runs must be a list: {label}")
                        suite_runs = []
                    for run_index, suite_run in enumerate(suite_runs):
                        if not isinstance(suite_run, dict):
                            issues.append(f"Suite run must contain a mapping: {label} runs[{run_index}]")
                            continue
                        suite_path = (_suite_run_path(suite_run.get("directory"), run_path, root, issues,
                                                      f"{label} runs[{run_index}]") if run_path else None)
                        if suite_path:
                            run = _read_run(suite_path, root, issues)
                            run.update(profile=suite_run.get("profile"), repeat=suite_run.get("repeat"))
                            phase["runs"].append(run)
                elif run_path:
                    phase.update(_read_run(run_path, root, issues))
                phases.append(phase)

            safety_path = _inside(folder, session.get("safety_samples") if session else None,
                                   root, issues, f"{session_path.relative_to(root).as_posix()}.safety_samples")
            safety = _read_jsonl(safety_path, root, issues) if safety_path else None
            attempt = {"session_number": number, "session_id": f"session-{number:02d}",
                       "attempt_id": match.group(1), "path": str(folder.resolve()),
                       "session": session, "status": (session or {}).get("status", "unknown"),
                       "phases": phases, "safety_records": safety}
            start, finish = _steady_bounds(attempt)
            attempt["memory"] = summarize_memory(safety or [], start, finish)
            attempts.append(attempt)

    missing = sorted(set(range(1, expected + 1)) - present_sessions)
    incomplete = sorted(present_sessions - valid_sessions)
    return {"campaign_dir": str(root), "campaign": campaign, "expected_sessions": expected,
            "present_sessions": sorted(present_sessions), "valid_sessions": sorted(valid_sessions),
            "incomplete_sessions": incomplete, "missing_sessions": missing,
            "attempts": attempts, "issues": issues}



def _phase_runs(phases: list[dict]) -> list[tuple[dict, dict]]:
    """Flatten normal phases and suite runs for common summaries.

    Flow: Phases supplied → Expand suite runs → Pair runs with phases → Return evidence
    """
    runs = []
    for phase in phases:
        if phase.get("kind") == "idea_suite":
            runs.extend((phase, run) for run in phase.get("runs", []) if run.get("records") is not None)
        elif phase.get("records") is not None:
            runs.append((phase, phase))
    return runs


def _timeout_summary(records: list[dict] | None) -> dict[str, Any]:
    """Count timeout responses and explicit abort confirmations.

    Flow: Request records supplied → Count HTTP timeouts and abort flags → Return separate counts
    """
    if records is None:
        return {"http_timeout_responses": None, "abort_confirmed": None,
                "abort_unconfirmed": None, "abort_confirmation_unknown": None,
                "timeout_abort_confirmed": None, "timeout_abort_unconfirmed": None,
                "timeout_abort_confirmation_unknown": None}
    timeouts = [row for row in records if row.get("status_code") in (408, 504)]
    return {"http_timeout_responses": len(timeouts),
            "abort_confirmed": sum(row.get("abort_confirmed") is True for row in records),
            "abort_unconfirmed": sum(row.get("abort_confirmed") is False for row in records),
            "abort_confirmation_unknown": sum(row.get("abort_confirmed") is None for row in records),
            "timeout_abort_confirmed": sum(row.get("abort_confirmed") is True for row in timeouts),
            "timeout_abort_unconfirmed": sum(row.get("abort_confirmed") is False for row in timeouts),
            "timeout_abort_confirmation_unknown": sum(row.get("abort_confirmed") is None for row in timeouts)}


def summarize_recovery(phases: list[dict],
                       safety_samples: list[dict] | None = None) -> dict[str, Any]:
    """Summarize burst, recovery, and saved health evidence without inferring engine aborts.

    HTTP means Hypertext Transfer Protocol. An HTTP timeout does not prove an engine abort.
    Flow: Phases and safety rows supplied → Pair cycles → Summarize requests and recovery health
    """
    runs = _phase_runs(phases)
    record_sets = [run["records"] for _, run in runs if run.get("records") is not None]
    records = [row for record_set in record_sets for row in record_set]
    result = _timeout_summary(records if record_sets else None)
    groups = {}
    for phase in phases:
        match = re.fullmatch(r"(burst|recovery)[-_](.+)", str(phase.get("name", "")))
        if not match:
            continue
        cycle_id = match.group(2)
        kind = match.group(1)
        candidates = phase.get("runs", []) if phase.get("kind") == "idea_suite" else [phase]
        for run in candidates:
            if isinstance(run, dict):
                groups.setdefault(cycle_id, {})[kind] = (phase, run)
    cycles = []
    for cycle_id, pair in sorted(groups.items()):
        burst, recovery = pair.get("burst"), pair.get("recovery")
        burst_manifest = burst[1].get("manifest", {}) if burst else {}
        burst_end = burst_manifest.get("finished_monotonic_s")
        recovery_phase_name = recovery[0].get("name") if recovery else f"recovery-{cycle_id}"
        health = _recovery_safety(safety_samples, str(recovery_phase_name))
        recovery_start = health["window"].get("started_monotonic_s")
        if recovery_start is None:
            observed_times = [row.get("time_monotonic_s") for row in (safety_samples or [])
                              if isinstance(row, dict) and isinstance(row.get("phase"), str)
                              and row["phase"].replace("-", "_") == str(recovery_phase_name).replace("-", "_")
                              and _finite(row.get("time_monotonic_s"))]
            recovery_start = min(observed_times) if observed_times else None
            observed_finish = max(observed_times) if observed_times else None
            health["window"]["started_monotonic_s"] = recovery_start
            health["window"]["finished_monotonic_s"] = observed_finish
            if observed_times and health["sample_count"] is None:
                health["sample_count"] = len(observed_times)
        gap = (float(recovery_start - burst_end)
               if _finite(burst_end) and _finite(recovery_start) and recovery_start >= burst_end else None)
        burst_records = burst[1].get("records") if burst else None
        recovery_records = recovery[1].get("records") if recovery else None
        cycles.append({
            "cycle": cycle_id,
            "burst": _timeout_summary(burst_records),
            "recovery": _timeout_summary(recovery_records),
            "recovery_safety": health,
            "first_recovery_sample_after_burst_s": gap,
        })
    return {**result, "http_timeout_proves_engine_abort": False, "cycles": cycles,
            "interpretation": "HTTP timeout responses do not prove that the engine aborted work."}


def _display(value: Any) -> str:
    """Format report values without replacing missing evidence with zero.

    Flow: Report value supplied → Format null or scalar → Return safe text
    """
    if value is None:
        return "null"
    if type(value) in (int, float):
        return f"{value:.3f}" if type(value) is float else str(value)
    return str(value).replace("|", "\\|").replace("\r", " ").replace("\n", " ")


def _report_runs(attempt: dict) -> list[tuple[str, dict, bool]]:
    """Name normal and suite runs for the report.

    Flow: Attempt phases supplied → Name suite profiles or normal phases → Return run labels
    """
    selected = []
    for phase, run in _phase_runs(attempt["phases"]):
        if phase.get("kind") == "idea_suite":
            label = f"idea_suite/{run.get('profile') or 'unknown'} repeat {run.get('repeat') or 'unknown'}"
            overload = run.get("profile") == "overload"
        else:
            label = str(phase.get("name", "unknown"))
            overload = phase.get("name") == "overload" or phase.get("kind") == "overload"
        selected.append((label, run, overload))
    return selected


def _session_rows(data: dict) -> list[dict[str, Any]]:
    """Aggregate scalar run values across sessions with medians and ranges.

    Do not average percentile values.
    Flow: Attempt summaries supplied → Collect values per session → Calculate medians and ranges → Return rows
    """
    gathered = {}
    for attempt in data["attempts"]:
        if attempt.get("status") != "completed":
            continue
        number = attempt["session_number"]
        for label, run, _ in _report_runs(attempt):
            window = run.get("window") or {}
            fields = {
                "requests.measured": window.get("requests", {}).get("measured"),
                "requests.completed": window.get("requests", {}).get("completed"),
                "throughput.completed_requests_per_s": window.get("throughput", {}).get("completed_requests_per_s"),
                "throughput.output_tokens_per_s": window.get("throughput", {}).get("output_tokens_per_s"),
                "latency_ms.total_ms.p50": window.get("latency_ms", {}).get("total_ms", {}).get("p50"),
                "latency_ms.first_output_ms.p50": window.get("latency_ms", {}).get("first_output_ms", {}).get("p50"),
            }
            for metric, value in fields.items():
                if _finite(value):
                    gathered.setdefault((label, metric), {}).setdefault(number, []).append(float(value))
        for metric in ("gpu_used_mib", "host_used_mib", "host_swap_used_mib",
                       "process_rss_mib", "process_pss_mib"):
            value = attempt.get("memory", {}).get(metric, {}).get("growth_mib")
            if _finite(value):
                gathered.setdefault(("steady_memory", f"{metric}.growth_mib"), {}).setdefault(number, []).append(float(value))
    result = []
    for (label, metric), by_session in sorted(gathered.items()):
        values = {number: statistics.median(items) for number, items in by_session.items()}
        known = list(values.values())
        result.append({"phase": label, "metric": metric, "known_sessions": len(known),
                       "session_values": [values.get(number) for number in range(1, data["expected_sessions"] + 1)],
                       "median": statistics.median(known), "min": min(known), "max": max(known)})
    return result


def write_report(campaign_dir: str | Path, output_path: str | Path | None = None) -> Path:
    """Write a Markdown report from checked campaign artifacts.

    Flow: Campaign directory supplied → Check artifacts → Render evidence → Write report → Return path
    """
    data = check_artifacts(campaign_dir)
    root = Path(data["campaign_dir"])
    target = Path(output_path) if output_path is not None else root / "report.md"
    if not target.is_absolute():
        target = root / target
    target.parent.mkdir(parents=True, exist_ok=True)
    campaign = data.get("campaign") or {}
    lines = ["# Stress campaign report", "",
             "GPU means graphics processing unit. HTTP means Hypertext Transfer Protocol.",
             "MiB means 1,048,576 bytes. p50 is the 50th percentile. Latency values use milliseconds.", "",
             f"Campaign: {_display(campaign.get('campaign_id'))}",
             f"Runtime: {_display(campaign.get('runtime'))}",
             f"Expected sessions: {data['expected_sessions']}",
             f"Session metadata present: {len(data['present_sessions'])}",
             f"Valid sessions (completed): {len(data['valid_sessions'])}", ""]
    if data["missing_sessions"]:
        missing = ", ".join(f"session-{number:02d}" for number in data["missing_sessions"])
        lines.append(f"Missing session evidence: {missing}.")
    if data["incomplete_sessions"]:
        incomplete = ", ".join(f"session-{number:02d}" for number in data["incomplete_sessions"])
        lines.append(f"Sessions without a completed attempt: {incomplete}.")

    for attempt in data["attempts"]:
        session = attempt.get("session") or {}
        lines += [f"## {attempt['session_id']} / attempt-{attempt['attempt_id']}", "",
                  f"Status: {_display(attempt.get('status'))}"]
        if session.get("stop_reason"):
            lines.append(f"Stop reason: {_display(session['stop_reason'])}")
        lines += [f"Engine instance identity: {_display(session.get('engine_instance_id'))}", "",
                  "| Phase | Status | Requests | Completed | HTTP 429 queue rejections | Completed requests/s | Total latency p50 ms |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for label, run, overload in _report_runs(attempt):
            window = run.get("window") or {}
            requests = window.get("requests", {})
            rates = window.get("throughput", {})
            total = window.get("latency_ms", {}).get("total_ms", {})
            rejected = window.get("overload_rejections", {}).get("http_429_queue_full")
            cells = (label, run.get("status", "available"), requests.get("measured"),
                     requests.get("completed"), rejected, rates.get("completed_requests_per_s"), total.get("p50"))
            lines.append("| " + " | ".join(map(_display, cells)) + " |")
            if overload:
                lines += ["", f"Expected overload rejections observed for {label}: {_display(rejected)} (HTTP 429 with queue_full or intake_full)."]
        lines += ["", "Steady-window memory:", "",
                  "| Measurement | Samples | First MiB | Last MiB | Growth MiB | Range MiB |",
                  "|---|---:|---:|---:|---:|---|"]
        for name in ("gpu_used_mib", "host_used_mib", "host_swap_used_mib",
                     "process_rss_mib", "process_pss_mib"):
            metric = attempt.get("memory", {}).get(name, {})
            spread = (f"{_display(metric.get('min_mib'))} to {_display(metric.get('max_mib'))}"
                      if metric.get("n") else "null")
            cells = (name, metric.get("n"), metric.get("first_mib"), metric.get("last_mib"),
                     metric.get("growth_mib"), spread)
            lines.append("| " + " | ".join(map(_display, cells)) + " |")
        temperature = attempt.get("memory", {}).get("gpu_temperature_c", {})
        temperature_text = (
            f"n={_display(temperature.get('n'))}, first={_display(temperature.get('first'))}, "
            f"last={_display(temperature.get('last'))}, min={_display(temperature.get('min'))}, "
            f"median={_display(temperature.get('median'))}, max={_display(temperature.get('max'))}, "
            f"delta={_display(temperature.get('delta'))}"
        )
        lines += ["", f"Steady-window GPU temperature, in degrees Celsius: {temperature_text}.", ""]
        recovery = summarize_recovery(attempt["phases"], attempt.get("safety_records"))
        lines += ["", "Recovery evidence:", "",
                  f"HTTP timeout responses: {_display(recovery['http_timeout_responses'])}.",
                  f"Explicit abort confirmations: {_display(recovery['abort_confirmed'])}.",
                  f"Timeouts with abort confirmation: {_display(recovery['timeout_abort_confirmed'])}.",
                  recovery["interpretation"], ""]
        if recovery["cycles"]:
            lines += ["| Cycle | Burst HTTP timeouts | Recovery HTTP timeouts | First recovery safety sample after burst end s |",
                      "|---:|---:|---:|---:|"]
            for cycle in recovery["cycles"]:
                burst, after = cycle["burst"] or {}, cycle["recovery"] or {}
                cells = (cycle["cycle"], burst.get("http_timeout_responses"),
                         after.get("http_timeout_responses"), cycle["first_recovery_sample_after_burst_s"])
                lines.append("| " + " | ".join(map(_display, cells)) + " |")
            lines += ["", "| Recovery phase | Safety samples | GPU temperature min/median/max degrees Celsius | Thermal throttle true/known | Health okay/observed | Ready true/observed | Recovery worker running/observed | Registration failures zero/observed | Power states | Host available min MiB | Swap used max MiB |",
                      "|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|"]
            for cycle in recovery["cycles"]:
                safety = cycle["recovery_safety"]
                readiness = safety["readiness"]
                temperature = safety["gpu_temperature_c"]
                throttle = safety["gpu_thermal_throttle"]
                health_ok = readiness["health_ok"]
                ready = readiness["ready_true"]
                worker = readiness["recovery_worker_running"]
                failures = readiness["registration_failures_zero"]
                cells = (
                    f"recovery-{cycle['cycle']}", safety.get("sample_count"),
                    f"{_display(temperature.get('min'))} / {_display(temperature.get('median'))} / {_display(temperature.get('max'))}",
                    f"{_display(throttle.get('true_samples'))}/{_display(throttle.get('observed'))}",
                    f"{_display(health_ok.get('matching'))}/{_display(health_ok.get('observed'))}",
                    f"{_display(ready.get('matching'))}/{_display(ready.get('observed'))}",
                    f"{_display(worker.get('matching'))}/{_display(worker.get('observed'))}",
                    f"{_display(failures.get('matching'))}/{_display(failures.get('observed'))}",
                    ", ".join(safety.get("power_line_statuses") or []) or None,
                    safety["host_available_mib"].get("min"),
                    safety["host_swap_used_mib"].get("max"),
                )
                lines.append("| " + " | ".join(map(_display, cells)) + " |")
        lines.append("")

    lines += ["## Three-session scalar medians and ranges", "",
              "Each session contributes its median across available attempts. The report does not average percentile values.", "",
              "| Phase | Metric | Known sessions | Session values | Median | Observed range |",
              "|---|---|---:|---|---:|---|"]
    for row in _session_rows(data):
        values = ", ".join(f"S{index}: {_display(value)}" for index, value in enumerate(row["session_values"], 1))
        cells = (row["phase"], row["metric"], row["known_sessions"], values, row["median"],
                 f"{_display(row['min'])} to {_display(row['max'])}")
        lines.append("| " + " | ".join(map(_display, cells)) + " |")
    lines += ["", "## Artifact issues", ""]
    lines.extend(f"- {_display(issue)}" for issue in data["issues"])
    if not data["issues"]:
        lines.append("No artifact issues were found.")
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target

