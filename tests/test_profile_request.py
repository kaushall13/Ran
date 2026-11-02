import json
from pathlib import Path

import pytest

from experiments.profile_request import (
    _benchmark_targets,
    _ordered_traces,
    build_nsys_command,
    correlate_service_records,
    load_profile_plan,
    _profile_rows,
    request_summary,
    write_report,
)
from telemetry.metrics import RequestRecord


def test_profile_plans_use_fixed_suite_cases_and_two_queue_blockers():
    assert load_profile_plan("short")["target"]["case_id"] == "fact-extraction"
    assert load_profile_plan("long-prefill")["target"]["case_id"] == "long-prefill-short-answer"
    assert load_profile_plan("long-decode")["target"]["case_id"] == "short-prefill-long-decode"

    plan = load_profile_plan("admission-wait")
    assert plan["target"]["case_id"] == "fact-extraction"
    assert [row["case_id"] for row in plan["blockers"]] == [
        "admission-blocker-1", "admission-blocker-2",
    ]
    assert all(row["max_tokens"] == 256 for row in plan["blockers"])


def test_benchmark_targets_use_unique_profile_names():
    plans = [
        {"name": "short", "target": {"case_id": "fact-extraction"}},
        {"name": "admission-wait", "target": {"case_id": "fact-extraction"}},
    ]
    assert [item["case_id"] for item in _benchmark_targets(plans)] == [
        "short", "admission-wait",
    ]


def test_profile_plan_rejects_unknown_case():
    with pytest.raises(ValueError, match="unsupported profile case"):
        load_profile_plan("unknown")


def test_nsys_command_captures_each_fixed_nvtx_range():
    worker = ["python", "-m", "experiments.profile_request", "_worker"]
    command = build_nsys_command("nsys", Path("trace"), worker, 4)
    assert "--capture-range=nvtx" in command
    assert "--nvtx-capture=idea6_capture" in command
    assert "--capture-range-end=repeat:4:defer" in command
    assert "--trace=cuda,nvtx,osrt,python-gil" in command
    assert "--cuda-trace-scope=process-tree" in command
    assert command[-len(worker):] == worker

    with pytest.raises(ValueError, match="capture count"):
        build_nsys_command("nsys", __import__("pathlib").Path("trace"), worker, 0)


def test_service_records_join_by_run_and_client_request_identity():
    record = RequestRecord(run_id="run-1", client_request_id="request-1")
    correlate_service_records([record], [
        {"run_id": "other-run", "client_request_id": "request-1", "queue_wait_ms": 91.0},
        {"run_id": "run-1", "client_request_id": "request-1",
         "queue_wait_ms": 12.5, "upstream_ms": 31.0},
    ])
    assert record.queue_wait_ms == 12.5
    assert record.upstream_ms == 31.0


def test_trace_files_sort_in_capture_order(tmp_path):
    base = tmp_path / "request-profile"
    paths = [tmp_path / "request-profile.2.nsys-rep",
             tmp_path / "request-profile.1.nsys-rep",
             tmp_path / "request-profile.nsys-rep"]
    for path in paths:
        path.touch()
    assert _ordered_traces(base) == [paths[2], paths[1], paths[0]]


def test_profile_rows_require_same_run_and_aligned_trace_count(tmp_path):
    (tmp_path / "requests.jsonl").write_text(
        json.dumps({"run_id": "run-1", "client_request_id": "request-1",
                    "case_id": "short", "outcome": "completed"}) + "\n" +
        json.dumps({"run_id": "run-1", "client_request_id": "request-2",
                    "case_id": "long-decode", "outcome": "completed"}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "service_requests.jsonl").write_text(
        json.dumps({"run_id": "run-1", "client_request_id": "request-1",
                    "queue_wait_ms": 0.0}) + "\n" +
        json.dumps({"run_id": "other-run", "client_request_id": "request-2",
                    "queue_wait_ms": 99.0}) + "\n",
        encoding="utf-8",
    )
    worker = {"run_id": "run-1", "cases": [
        {"name": "short", "target_client_request_id": "request-1"},
        {"name": "long-decode", "target_client_request_id": "request-2"},
    ]}

    rows = _profile_rows(tmp_path, worker, [Path("results/idea6/request-profile.1.nsys-rep")])

    assert [row["target"]["service_record_found"] for row in rows] == [True, False]
    assert [row["target"]["trace"] for row in rows] == [None, None]


def test_request_summary_preserves_unknowns_and_separate_stage_values():
    summary = request_summary(None, None, None)
    assert summary["client_total_ms"] is None
    assert summary["queue_wait_ms"] is None
    assert summary["trace"] is None
    assert summary["service_record_found"] is False

    client = RequestRecord(run_id="run", client_request_id="request",
                           case_id="fact-extraction", outcome="completed", total_ms=50.0)
    stages = {"queue_wait_ms": 7.0, "upload_ms": None, "tokenization_ms": 4.0,
              "upstream_ms": 30.0, "max_send_ms": 2.0}
    summary = request_summary(client, stages, "results/trace.nsys-rep")
    assert summary["client_total_ms"] == 50.0
    assert summary["queue_wait_ms"] == 7.0
    assert summary["upload_ms"] is None
    assert summary["upstream_ms"] == 30.0
    assert summary["trace"] == "results/trace.nsys-rep"
    assert summary["service_record_found"] is True


def test_report_shows_unknown_measurements_as_unknown(tmp_path):
    run = tmp_path / "profile-one"
    run.mkdir()
    (run / "summary.json").write_text(json.dumps({
        "profiles": [{"name": "short", "target": {
            "outcome": "completed", "client_total_ms": None,
            "client_first_output_ms": 0.0, "upload_ms": None,
            "tokenization_ms": None, "queue_wait_ms": 0.0,
            "upstream_ms": None, "send_ms": None, "trace": None,
        }}],
    }), encoding="utf-8")
    report = write_report(tmp_path).read_text(encoding="utf-8")
    assert "| short | completed | unknown | 0.00 | unknown | unknown | 0.00 | unknown | unknown | missing |" in report
