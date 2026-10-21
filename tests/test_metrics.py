"""Check request records, measured latency, outcomes, and run-window throughput.

JSON means JavaScript Object Notation.
Use controlled samples. Check null measurements without assigning false zero values.
Keep warmup and failed requests outside successful latency summaries.

Flow: Controlled records supplied → Schema and file writes checked → Latency boundaries
checked → Outcome counts checked → Explicit run-window rates checked
"""
import json

import pytest

from benchmark.metrics import (RequestMetrics, latency_summary, percentile, summarize,
                               summarize_outcomes, throughput)
from telemetry.metrics import (RecoveryRecord, RequestRecord, TelemetryRecord, record,
                               record_outcome, record_recovery, summary)


@pytest.mark.parametrize("quantile, expected", [(-10, 1), (0, 1), (1, 1), (50, 4),
                                               (95, 9), (100, 9), (110, 9)])
def test_percentile_preserves_unsorted_input(quantile, expected):
    """Check nearest-rank boundaries with unsorted samples and repeated values.

    Flow: Unsorted samples supplied → Percentile selected → Expected value checked → Original
    sample order checked
    """
    samples = [9, 4, 1, 4]
    assert percentile(samples, quantile) == expected
    assert samples == [9, 4, 1, 4]
    assert percentile([], quantile) is None


def test_latency_summary_excludes_null_and_preserves_samples():
    """Check known sample counts, selected percentiles, and input preservation.

    Flow: Unsorted samples and null supplied → Summary calculated → Known count and values
    checked → Original samples checked
    """
    samples = [9, None, 4, 1, 4]
    result = latency_summary(samples, (0, 50, 95, 100))
    assert result == {"n": 4, "mean": 4.5, "p0": 1, "p50": 4, "p95": 9, "p100": 9,
                      "tail_reliability": {"p95": "insufficient_samples"}}
    assert samples == [9, None, 4, 1, 4]
    empty = latency_summary([None])
    assert empty["n"] == 0
    assert empty["mean"] is None
    assert empty["p95"] is None
    assert empty["tail_reliability"]["p99"] == "insufficient_samples"


def test_tail_labels_describe_minimum_sample_coverage():
    """Check sample coverage thresholds without treating them as confidence guarantees.

    Flow: Samples near each threshold supplied → Tail labels calculated → Coverage boundaries
    and known percentiles checked
    """
    assert latency_summary(range(99))["tail_reliability"]["p95"] == "insufficient_samples"
    result = latency_summary(range(100))
    assert result["p95"] == 94
    assert result["tail_reliability"] == {
        "p95": "minimum_sample_coverage", "p99": "insufficient_samples"}
    assert latency_summary(range(499))["tail_reliability"]["p99"] == "insufficient_samples"
    result = latency_summary(range(500))
    assert result["p99"] == 494
    assert result["tail_reliability"]["p99"] == "minimum_sample_coverage"


def test_shared_record_defaults_and_chunk_ownership():
    """Check shared aliases, null measurement defaults, and separate chunk storage.

    Flow: Record aliases checked → Empty record created → Unknown values checked → Caller chunk
    list changed → Stored chunks checked
    """
    assert RequestMetrics is RequestRecord
    assert TelemetryRecord is RequestRecord
    value = RequestRecord()
    assert value.schema_version == 5
    assert value.outcome is None
    for name in ("total_ms", "ttft_ms", "tpot_ms", "tokens", "vram_mb", "gpu_util",
                 "throughput_tps", "completion_tokens", "engine_ttft_ms"):
        assert getattr(value, name) is None
    gaps = [2.0]
    value = RequestRecord(chunk_gaps_ms=gaps)
    gaps.append(10.0)
    assert value.chunk_gaps_ms == [2.0]
    assert RequestRecord().chunk_gaps_ms == []


@pytest.mark.parametrize("field, value", [("total_ms", float("nan")),
                                         ("engine_tpot_ms", float("inf")),
                                         ("first_output_ms", -1), ("completion_tokens", True),
                                         ("prompt_tokens", -1), ("chunk_gaps_ms", [None]),
                                         ("warmup", 1), ("record_kind", "other")])
def test_invalid_measurements_fail_before_record_write(field, value):
    """Reject invalid record measurements and flags at construction.

    Flow: Invalid field supplied → Record construction attempted → ValueError checked
    """
    with pytest.raises(ValueError):
        RequestRecord(**{field: value})


def test_record_writer_rechecks_mutated_fields(tmp_path):
    """Reject a nonfinite value added after record construction.

    Flow: Checked record created → Measurement changed to infinity → File write attempted →
    ValueError checked → Absent output file checked
    """
    value = RequestRecord(outcome="completed", total_ms=2)
    value.total_ms = float("inf")
    path = tmp_path / "records.jsonl"
    with pytest.raises(ValueError):
        record(value, path)
    assert not path.exists()


def test_service_outcome_uses_shared_schema_and_preserves_null(tmp_path):
    """Normalize a service outcome and reject unknown fields before writing.

    Flow: Service outcome supplied → Shared record written → Schema and null values checked →
    Unknown field supplied → TypeError checked → Existing record count checked
    """
    path = tmp_path / "records.jsonl"
    record_outcome(path, {"request_id": "one", "outcome": "queue_timeout",
                          "finished_monotonic_s": 12.0, "abort_confirmed": None})
    row = json.loads(path.read_text())
    assert row["record_kind"] == "service"
    assert row["schema_version"] == 5
    assert row["request_id"] == "one"
    assert row["total_ms"] is None
    assert row["completion_tokens"] is None
    with pytest.raises(TypeError):
        record_outcome(path, {"unrecognized_measurement": 3})
    assert len(path.read_text().splitlines()) == 1


def test_old_records_remain_readable_and_token_fields_are_checked():
    """Read legacy records and validate schema 4 admission fields.

    Flow: Version 3 record loaded → Missing new fields remain null → Valid admission cost checked → Invalid cost rejected
    """
    legacy = RequestRecord(schema_version=3, outcome="completed")
    assert legacy.admission_prompt_tokens is None
    value = RequestRecord(admission_prompt_tokens=5, requested_output_tokens=3,
                          token_cost=8, reserved_tokens=8, tokenization_ms=1.5)
    assert value.token_cost == value.admission_prompt_tokens + value.requested_output_tokens
    with pytest.raises(ValueError, match="token_cost"):
        RequestRecord(admission_prompt_tokens=5, requested_output_tokens=3, token_cost=7)
    with pytest.raises(ValueError, match="tokenization_ms"):
        RequestRecord(tokenization_ms=float("nan"))


def test_delivery_record_validation():
    """Check delivery fields, legacy nulls, and response flag consistency.

    Flow: New delivery measurements supplied → Valid state checked → Missing legacy fields checked → Invalid values rejected
    """
    value = RequestRecord(max_send_ms=12.5, response_started=True,
                          response_completed=True)
    assert value.max_send_ms == 12.5
    assert RequestRecord(schema_version=4).response_started is None
    for fields in ({"max_send_ms": -1}, {"max_send_ms": float("inf")},
                   {"response_started": 1}, {"response_completed": True},
                   {"response_started": False, "response_completed": True}):
        with pytest.raises(ValueError):
            RequestRecord(**fields)


def test_recovery_events_use_a_sibling_file_and_stay_out_of_request_summary(tmp_path):
    """Store recovery events separately from request outcomes and latency.

    Flow: Request outcome written → Recovery event appended to sibling file → Request summary remains unchanged
    """
    path = tmp_path / "requests.sglang.jsonl"
    record_outcome(path, {"request_id": "a" * 32, "runtime": "sglang", "outcome": "abort_unconfirmed"})
    recovery_path = record_recovery(path, {
        "event": "recovered", "runtime": "sglang", "request_id": "a" * 32,
        "instance_id": "b" * 32, "attempt": 2, "elapsed_pending_ms": 20.0,
        "confirmed": True, "reserved_tokens": 12, "retained_tokens": 0,
    })
    assert recovery_path.name == "requests.sglang.recovery.jsonl"
    assert len(path.read_text().splitlines()) == 1
    assert len(recovery_path.read_text().splitlines()) == 1
    assert summary(path)["outcomes"]["counts"]["abort_unconfirmed"] == 1


@pytest.mark.parametrize("fields", [
    {"event": "unknown"},
    {"attempt": True},
    {"confirmed": True, "retained_tokens": 1},
    {"confirmed": False, "retained_tokens": 1},
    {"elapsed_pending_ms": float("inf")},
])
def test_recovery_record_rejects_invalid_state(fields):
    """Reject invalid retry labels, counts, and ownership measurements.

    Flow: Valid recovery fields supplied → One field changed → Record validation rejects the state
    """
    base = {"request_id": "a" * 32, "instance_id": "b" * 32,
            "reserved_tokens": 2, "retained_tokens": 2}
    with pytest.raises(ValueError):
        RecoveryRecord(**(base | fields))


def test_latency_excludes_failures_warmup_and_unknown_outcomes():
    """Separate successful latency from failures, warmup, and unknown outcomes.

    Flow: Mixed request outcomes supplied → Summary calculated → Success samples checked →
    Failure and unknown counts checked → Warmup exclusion checked
    """
    records = [RequestRecord(outcome="completed", total_ms=90, first_output_ms=30),
               RequestRecord(outcome="completed", total_ms=10),
               RequestRecord(outcome="queue_timeout", total_ms=500),
               RequestRecord(total_ms=700),
               RequestRecord(outcome="completed", total_ms=1, warmup=True)]
    result = summarize(records)
    assert result["n"] == 4
    assert result["successful_requests"] == 2
    assert result["total_ms"]["n"] == 2
    assert result["total_ms"]["mean"] == 50
    assert result["total_ms"]["p50"] == 10
    assert result["first_output_ms"]["n"] == 1
    assert result["queue_wait_ms"]["mean"] is None
    assert result["outcomes"] == {"n": 4,
        "counts": {"completed": 2, "queue_timeout": 1, "unknown": 1},
        "completed": 2, "failed": 1, "unknown": 1, "excluded_warmup": 1}
    assert summarize_outcomes(records) == result["outcomes"]


def test_benchmark_and_file_summaries_agree(tmp_path):
    """Check shared file summaries and explicitly supplied legacy measurements.

    Flow: Successful records supplied → Benchmark summary calculated → Shared records written
    → File summary calculated → Timing values and summary agreement checked
    """
    records = [RequestRecord(outcome="completed", total_ms=value, ttft_ms=value / 2,
                             tpot_ms=2, throughput_tps=3)
               for value in (90, 40, 10, 40)]
    path = tmp_path / "records.jsonl"
    for value in records:
        record(value, path)
    result = summarize(records)
    assert result["total_ms"]["mean"] == 45
    assert result["total_ms"]["p50"] == 40
    assert result["ttft_ms"]["mean"] == 22.5
    assert result["mean_tpot_ms"] == 2
    assert result["mean_tpot_ms_n"] == 4
    assert result["mean_throughput_tps"] == 3
    assert summary(path) == result


def test_empty_files_and_missing_measurements_remain_unknown(tmp_path):
    """Check empty file behavior and unknown measurements in an incomplete record.

    Flow: Missing and empty files supplied → Empty results checked → Incomplete record written
    → Unknown outcome and null latency checked
    """
    path = tmp_path / "records.jsonl"
    assert summary(path) == {}
    path.write_text("\n", encoding="utf-8")
    assert summary(path) == {}
    path.write_text("{}\n", encoding="utf-8")
    result = summary(path)
    assert result["outcomes"]["unknown"] == 1
    assert result["total_ms"]["n"] == 0
    assert result["total_ms"]["mean"] is None
    assert result["mean_tpot_ms"] is None
    assert summarize([])["n"] == 0


def test_throughput_uses_run_window_and_known_token_counts():
    """Calculate rates over the run window while preserving missing token counts.

    Flow: Successes, failure, and warmup supplied → Window rates calculated → Completion rate
    checked → Partial token rate checked → Missing count supplied → Null complete rate checked
    """
    records = [RequestRecord(outcome="completed", completion_tokens=20),
               RequestRecord(outcome="completed", completion_tokens=0),
               RequestRecord(outcome="queue_timeout", completion_tokens=100),
               RequestRecord(outcome="completed", completion_tokens=100, warmup=True)]
    assert throughput(records, 10, 15) == {
        "elapsed_s": 5, "completed_requests": 2, "known_token_requests": 2,
        "requests_per_s": 0.4, "output_tokens_per_s": 4, "known_output_tokens_per_s": 4}
    records.append(RequestRecord(outcome="completed"))
    partial = throughput(records, 10, 15)
    assert partial["requests_per_s"] == 0.6
    assert partial["output_tokens_per_s"] is None
    assert partial["known_output_tokens_per_s"] == 4
    assert partial["known_token_requests"] == 2
    unknown = throughput([RequestRecord(outcome="completed")], 10, 15)
    assert unknown["known_output_tokens_per_s"] is None
    assert throughput([], 10, 15)["requests_per_s"] == 0


@pytest.mark.parametrize("start, finish", [(1, 1), (2, 1), (float("nan"), 2),
                                           (1, float("inf")), (True, 2)])
def test_throughput_rejects_invalid_window(start, finish):
    """Reject windows that cannot define a measured rate.

    Flow: Invalid run window supplied → Rate calculation attempted → ValueError checked
    """
    with pytest.raises(ValueError):
        throughput([], start, finish)
