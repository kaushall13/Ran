"""Check stress report summaries through saved campaign artifacts.

JSON means JavaScript Object Notation. JSONL stores one JSON record per line.
Flow: Write campaign artifacts → Read evidence → Check literal report values
"""
import json

from benchmark.stress_report import check_artifacts, summarize_memory, summarize_recovery, write_report


def _write_json(path, value):
    """Write one JSON artifact.

    Flow: Path and mapping supplied → Create parent directory → Write JSON data
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def _write_jsonl(path, rows, corrupt=False):
    """Write JSONL records and an optional corrupt line.

    Flow: Path and records supplied → Create parent directory → Write records → Add optional corrupt line
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(row) + "\n" for row in rows)
    if corrupt:
        text += "{bad json\n"
    path.write_text(text, encoding="utf-8")


def _campaign(root):
    """Create campaign metadata with three expected sessions.

    Flow: Root supplied → Create campaign directory → Write metadata → Return root
    """
    root.mkdir(parents=True, exist_ok=True)
    _write_json(root / "campaign.json", {
        "schema_version": 1, "campaign_id": "campaign-test", "runtime": "vllm",
        "expected_sessions": 3, "calibration": None, "source_snapshot": {},
        "model": {"name": "test"}, "created_utc": "2026-10-22T00:00:00Z",
    })
    return root


def _run(attempt, name, rows, started=10.0, finished=20.0, corrupt=False):
    """Write a normal run and return its phase reference.

    Flow: Attempt and records supplied → Write four run artifacts → Return relative phase
    """
    directory = attempt / "runs" / name
    _write_json(directory / "manifest.json", {
        "schema_version": 2, "started_monotonic_s": started,
        "finished_monotonic_s": finished,
    })
    _write_json(directory / "summary.json", {"stop_reason": None})
    _write_jsonl(directory / "requests.jsonl", rows, corrupt)
    _write_jsonl(directory / "samples.jsonl", [])
    return {"name": name, "kind": "run", "status": "completed",
            "run_dir": f"runs/{name}"}


def _attempt(root, number=1, phases=None, status="completed", safety=None,
             engine_instance_id=None):
    """Write one session attempt with safety samples.

    Flow: Campaign and session values supplied → Create attempt → Write session and safety artifacts → Return path
    """
    attempt = root / f"session-{number:02d}" / "attempt-test"
    attempt.mkdir(parents=True, exist_ok=True)
    _write_jsonl(attempt / "safety_samples.jsonl", safety or [])
    _write_json(attempt / "session.json", {
        "schema_version": 1, "session_number": number, "status": status,
        "created_utc": "2026-10-22T00:00:00Z", "finished_utc": None,
        "stop_reason": None, "engine_instance_id": engine_instance_id,
        "phases": phases or [], "safety_samples": "safety_samples.jsonl",
    })
    return attempt


def test_missing_files_and_incomplete_attempt_are_reported(tmp_path):
    """Keep a running attempt visible when its run files are incomplete.

    Flow: Partial campaign written → Check artifacts → Assert missing files and sessions
    """
    root = _campaign(tmp_path / "campaign")
    attempt = _attempt(root, status="running")
    (attempt / "runs" / "partial").mkdir(parents=True)
    _write_json(attempt / "session.json", {
        "schema_version": 1, "session_number": 1, "status": "running",
        "phases": [{"name": "steady", "kind": "steady", "status": "running",
                    "run_dir": "runs/partial"}],
        "safety_samples": "safety_samples.jsonl",
    })
    result = check_artifacts(root)
    assert result["attempts"][0]["status"] == "running"
    assert result["present_sessions"] == [1]
    assert result["valid_sessions"] == []
    assert result["incomplete_sessions"] == [1]
    assert result["missing_sessions"] == [2, 3]
    assert any("Missing file: session-01/attempt-test/runs/partial/summary.json" in issue
               for issue in result["issues"])
    report = write_report(root).read_text(encoding="utf-8")
    assert "Missing session evidence: session-02, session-03." in report
    assert "Valid sessions (completed): 0" in report
    assert "Sessions without a completed attempt: session-01." in report
    assert "Status: running" in report


def test_stopped_attempt_reports_stop_reason_without_pending_path_issues(tmp_path):
    """Report a stopped attempt without false path or source errors.

    Flow: Write stopped phases → Check saved evidence → Render report
    """
    root = _campaign(tmp_path / "campaign")
    campaign_path = root / "campaign.json"
    campaign = json.loads(campaign_path.read_text(encoding="utf-8"))
    campaign.pop("source_snapshot")
    campaign["source"] = {"revision": "test"}
    _write_json(campaign_path, campaign)
    phases = [
        {"name": "steady", "kind": "benchmark", "status": "stopped", "run_dir": None},
        {"name": "burst_1", "kind": "benchmark", "status": "pending", "run_dir": None},
        {"name": "recovery_1", "kind": "idle", "status": "pending", "run_dir": None},
        {"name": "idle", "kind": "idle", "status": "pending", "run_dir": None},
    ]
    attempt = _attempt(root, phases=phases, status="stopped")
    session_path = attempt / "session.json"
    session = json.loads(session_path.read_text(encoding="utf-8"))
    session["stop_reason"] = "gpu_memory_limit"
    _write_json(session_path, session)

    result = check_artifacts(root)
    assert result["issues"] == []
    report = write_report(root).read_text(encoding="utf-8")
    assert "Stop reason: gpu_memory_limit" in report
    assert "Missing relative path" not in report


def test_tail_coverage_and_expected_overload_rejection(tmp_path):
    """Report covered percentiles and count the expected overload rejection.

    Flow: Campaign with short, full, and overload runs written → Check summaries → Assert literal metrics
    """
    root = _campaign(tmp_path / "campaign")
    attempt = root / "session-01" / "attempt-test"
    rows = [{"outcome": "completed", "status_code": 200, "total_ms": value,
             "scheduled_monotonic_s": 12.0, "completion_tokens": 1}
            for value in range(1, 400)]
    short = _run(attempt, "short", rows)
    full_rows = [{"outcome": "completed", "status_code": 200, "total_ms": value,
                  "scheduled_monotonic_s": 12.0, "completion_tokens": 1}
                 for value in range(1, 2001)]
    full = _run(attempt, "full", full_rows)
    overload = _run(attempt, "overload", [
        {"outcome": "queue_full", "status_code": 429, "scheduled_monotonic_s": 12.0},
    ])
    _attempt(root, phases=[short, full, overload])
    result = check_artifacts(root)
    phases = {phase["name"]: phase for phase in result["attempts"][0]["phases"]}
    short_latency = phases["short"]["window"]["latency_ms"]["total_ms"]
    full_latency = phases["full"]["window"]["latency_ms"]["total_ms"]
    assert short_latency["n"] == 399
    assert (short_latency["p10"], short_latency["p50"], short_latency["p90"]) == (40.0, 200.0, 360.0)
    assert short_latency["p95"] is None
    assert short_latency["tail_coverage"]["p95"] == "insufficient_samples"
    assert (full_latency["p95"], full_latency["p99"]) == (1900.0, 1980.0)
    assert phases["overload"]["window"]["overload_rejections"]["http_429_queue_full"] == 1
    report = write_report(root).read_text(encoding="utf-8")
    assert "Expected overload rejections observed for overload: 1" in report


def test_corrupt_jsonl_keeps_valid_records(tmp_path):
    """Keep valid requests when one JSONL line is corrupt.

    Flow: Campaign with corrupt request log written → Check artifacts → Assert valid row and issue
    """
    root = _campaign(tmp_path / "campaign")
    attempt = root / "session-01" / "attempt-test"
    phase = _run(attempt, "steady", [{"outcome": "completed", "total_ms": 25.0}], corrupt=True)
    _attempt(root, phases=[phase])
    result = check_artifacts(root)
    run = result["attempts"][0]["phases"][0]
    assert len(run["records"]) == 1
    assert run["window"]["requests"]["completed"] == 1
    assert any(issue.startswith("Corrupt JSONL: session-01/attempt-test/runs/steady/requests.jsonl:2")
               for issue in result["issues"])


def test_memory_growth_and_unknown_data(tmp_path):
    """Report measured memory growth and preserve missing measurements as null.

    Flow: Steady run and safety samples written → Check memory summary → Assert growth and null fields
    """
    root = _campaign(tmp_path / "campaign")
    safety = [
        {"time_monotonic_s": 10.0, "gpu": {"used_mib": 100.0, "temp_c": 50.0},
         "host": {"total_mib": 1000.0, "available_mib": 700.0},
         "processes": {"rss_mib": 50.0, "pss_mib": 30.0}},
        {"time_monotonic_s": 15.0, "gpu": {"used_mib": 110.0, "temp_c": 60.0},
         "host": {"total_mib": 1000.0, "available_mib": 650.0, "swap_used_mib": 20.0},
         "processes": {"rss_mib": 55.0, "pss_mib": 35.0}},
        {"time_monotonic_s": 20.0, "gpu": {"used_mib": 125.0, "temp_c": 70.0},
         "host": {"total_mib": 1000.0, "available_mib": 600.0, "swap_used_mib": 25.0},
         "processes": {"rss_mib": 60.0, "pss_mib": 40.0}},
    ]
    attempt = root / "session-01" / "attempt-test"
    phase = _run(attempt, "steady", [])
    _attempt(root, phases=[phase], safety=safety)
    result = check_artifacts(root)
    memory = result["attempts"][0]["memory"]
    assert memory["sample_count"] == 3
    assert memory["gpu_used_mib"]["growth_mib"] == 25.0
    assert memory["host_used_mib"]["growth_mib"] == 100.0
    assert memory["process_rss_mib"]["growth_mib"] == 10.0
    assert memory["process_pss_mib"]["growth_mib"] == 10.0
    assert memory["host_swap_used_mib"]["growth_mib"] == 5.0
    assert memory["gpu_temperature_c"] == {
        "n": 3, "first": 50.0, "last": 70.0, "min": 50.0,
        "median": 60.0, "max": 70.0, "delta": 20.0,
    }
    unknown = summarize_memory([], 10.0, 20.0)
    assert unknown["sample_count"] == 0
    assert unknown["gpu_used_mib"]["growth_mib"] is None
    assert unknown["host_used_mib"]["first_mib"] is None
    assert unknown["process_pss_mib"]["growth_mib"] is None
    assert unknown["gpu_temperature_c"]["median"] is None


def test_http_timeout_does_not_prove_engine_abort_and_reports_recovery_health(tmp_path):
    """Keep timeout evidence separate from recovery health samples.

    Flow: Burst records and recovery safety rows written → Check summary → Assert saved evidence
    """
    root = _campaign(tmp_path / "campaign")
    attempt = root / "session-01" / "attempt-test"
    burst = _run(attempt, "burst_1", [
        {"outcome": "execution_timeout", "status_code": 504, "abort_confirmed": None},
    ], started=10.0, finished=20.0)
    recovery = {"name": "recovery_1", "kind": "idle", "status": "completed",
                "run_dir": None}
    safety = [
        {"time_monotonic_s": 21.0, "phase": "recovery_1",
         "gpu": {"temp_c": 61.0, "thermal_throttle": False,
                 "clock_event_reasons": []},
         "host": {"available_mib": 100.0, "swap_used_mib": 10.0},
         "power": {"line_status": "online"},
         "health": {
             "health": [200, {"ok": True, "recovery": {
                 "worker_state": "running", "registration_failures": 0}}],
             "ready": [200, {"ready": True}],
             "engine": [200, {"instance_id": "engine-instance-1"}],
         }},
        {"time_monotonic_s": 26.0, "phase": "recovery_1",
         "gpu": {"temp_c": 70.0, "thermal_throttle": True,
                 "clock_event_reasons": ["thermal_slowdown"]},
         "host": {"available_mib": 80.0, "swap_used_mib": 12.0},
         "power": {"line_status": "online"},
         "health": {
             "health": [200, {"ok": True, "recovery": {
                 "worker_state": "failed", "registration_failures": 1}}],
             "ready": [503, {"ready": False}],
             "engine": [200, {"instance_id": "engine-instance-1"}],
         }},
    ]
    _attempt(root, phases=[burst, recovery], safety=safety,
             engine_instance_id="engine-instance-1")
    result = check_artifacts(root)
    recovery_summary = summarize_recovery(
        result["attempts"][0]["phases"], result["attempts"][0]["safety_records"])
    assert recovery_summary["http_timeout_responses"] == 1
    assert recovery_summary["abort_confirmed"] == 0
    assert recovery_summary["abort_confirmation_unknown"] == 1
    assert recovery_summary["timeout_abort_confirmed"] == 0
    assert recovery_summary["timeout_abort_confirmation_unknown"] == 1
    assert recovery_summary["http_timeout_proves_engine_abort"] is False
    cycle = recovery_summary["cycles"][0]
    assert cycle["first_recovery_sample_after_burst_s"] == 1.0
    assert cycle["recovery_safety"]["sample_count"] == 2
    assert cycle["recovery_safety"]["gpu_temperature_c"]["delta"] == 9.0
    assert cycle["recovery_safety"]["gpu_thermal_throttle"]["true_samples"] == 1
    assert cycle["recovery_safety"]["readiness"]["ready_true"] == {
        "observed": 2, "matching": 1,
    }
    assert cycle["recovery_safety"]["readiness"]["recovery_worker_running"] == {
        "observed": 2, "matching": 1,
    }
    assert cycle["recovery_safety"]["readiness"]["registration_failures_zero"] == {
        "observed": 2, "matching": 1,
    }
    assert cycle["recovery_safety"]["power_line_statuses"] == ["online"]
    assert cycle["recovery_safety"]["host_available_mib"]["min"] == 80.0
    assert cycle["recovery_safety"]["host_swap_used_mib"]["max"] == 12.0
    report = write_report(root).read_text(encoding="utf-8")
    assert "Engine instance identity: engine-instance-1" in report
    assert "First recovery safety sample after burst end s" in report
    assert "| recovery-1 | 2 | 61.000 / 65.500 / 70.000 | 1/2 | 2/2 | 1/2 | 1/2 | 1/2 | online | 80.000 | 12.000 |" in report


def test_session_rollup_uses_median_and_observed_range(tmp_path):
    """Aggregate scalar values across three sessions with a median and range.

    Flow: Three session artifacts written → Build report → Assert session median and range
    """
    root = _campaign(tmp_path / "campaign")
    for number, latency in ((1, 10.0), (2, 20.0), (3, 90.0)):
        attempt = root / f"session-{number:02d}" / "attempt-test"
        phase = _run(attempt, "steady", [
            {"outcome": "completed", "total_ms": latency, "scheduled_monotonic_s": 12.0}
        ])
        _attempt(root, number, [phase])
    report = write_report(root).read_text(encoding="utf-8")
    assert "| steady | latency_ms.total_ms.p50 | 3 | S1: 10.000, S2: 20.000, S3: 90.000 | 20.000 | 10.000 to 90.000 |" in report


def test_relative_paths_and_session_ids_are_checked(tmp_path):
    """Reject paths that leave the attempt and malformed session ids.

    Flow: Escaping path and invalid session folder written → Check artifacts → Assert path issues
    """
    root = _campaign(tmp_path / "campaign")
    _attempt(root, phases=[{"name": "unsafe", "kind": "run", "status": "running",
                            "run_dir": "../../outside"}], status="running")
    (root / "session-bad").mkdir()
    result = check_artifacts(root)
    assert any(issue == "Invalid relative path: session-01/attempt-test/session.json phases[0].run_dir"
               for issue in result["issues"])
    assert any(issue == "Invalid session id: session-bad" for issue in result["issues"])
    assert result["attempts"][0]["phases"][0]["run_dir_resolved"] is None




def test_idea_suite_uses_saved_absolute_run_directories(tmp_path):
    """Read suite runs from their saved absolute directories.

    Flow: Suite run artifacts and absolute directory saved → Check campaign → Assert run evidence and no path issue
    """
    root = _campaign(tmp_path / "campaign")
    attempt = root / "session-01" / "attempt-test"
    suite_dir = attempt / "idea-suite"
    suite_run = suite_dir / "runs" / "run-1"
    _write_json(suite_run / "manifest.json", {
        "schema_version": 2, "started_monotonic_s": 10.0,
        "finished_monotonic_s": 20.0,
    })
    _write_json(suite_run / "summary.json", {"stop_reason": None})
    _write_jsonl(suite_run / "requests.jsonl", [
        {"outcome": "queue_full", "status_code": 429, "scheduled_monotonic_s": 12.0},
    ])
    _write_jsonl(suite_run / "samples.jsonl", [])
    _write_json(suite_dir / "suite.json", {
        "status": "completed",
        "runs": [{"directory": str(suite_run), "profile": "overload", "repeat": 1}],
    })
    _attempt(root, phases=[{"name": "idea_suite", "kind": "idea_suite",
                            "status": "completed", "run_dir": "idea-suite"}])

    result = check_artifacts(root)
    phase = result["attempts"][0]["phases"][0]
    assert phase["runs"][0]["window"]["overload_rejections"]["http_429_queue_full"] == 1
    assert not any("suite run path escapes" in issue for issue in result["issues"])
