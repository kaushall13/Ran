"""Summarize measured latency, request outcomes, and run-window throughput.

TTFT means time to first token. TPOT means time per output token after the first token.
Keep unknown measurements as null values. Exclude warmup from measured summaries.
Use successful requests for latency. Use all measured outcomes for failure counts.

Flow: Shared records supplied → Exclude warmup → Count outcomes → Summarize request and
count latency → Calculate throughput over an explicit run window
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from math import ceil, isfinite
from typing import Any

from telemetry.metrics import RequestRecord

RequestMetrics = RequestRecord
SUCCESS_OUTCOMES = ("completed", "success")


def _records(values: Iterable[RequestRecord | Mapping[str, Any]]) -> list[RequestRecord]:
    """Convert field mappings to shared records and check existing records.

    Flow: Records or mappings supplied → Create missing record objects → Recheck stored fields
    → Return checked list
    """
    records = [value if isinstance(value, RequestRecord) else RequestRecord(**value)
               for value in values]
    for value in records:
        value.__post_init__()
    return records


def percentile(xs: list[float], q: float) -> float | None:
    """Return a nearest-rank percentile without changing the input samples.

    Empty input returns null. Values outside the percentile range select a boundary sample.

    Flow: Samples and percentile supplied → Check finite inputs → Sort a copy → Select
    nearest-rank sample → Return value or null
    """
    if not isfinite(q):
        raise ValueError("percentile must be finite")
    if any(type(value) not in (int, float) or not isfinite(value) for value in xs):
        raise ValueError("percentile samples must be finite numbers")
    return _percentile_sorted(sorted(xs), q)


def _percentile_sorted(ordered: list[float], q: float) -> float | None:
    """Select a nearest-rank sample from values that the caller sorted.

    Empty input returns null. This function does not sort or change the samples.

    Flow: Sorted samples and percentile supplied → Check empty input and boundaries → Calculate
    nearest rank → Return selected value or null
    """
    if not ordered:
        return None
    if q <= 0:
        return float(ordered[0])
    if q >= 100:
        return float(ordered[-1])
    rank = ceil(q / 100.0 * len(ordered))
    return float(ordered[max(0, min(rank - 1, len(ordered) - 1))])


def latency_summary(samples: Iterable[float | None], quantiles: tuple[int, ...] = (50, 95, 99)) -> dict:
    """Summarize known latency samples after one sort.

    Minimum sample coverage requires 100 samples for p95 and 500 for p99.
    These thresholds do not establish confidence or a tail guarantee.

    Flow: Samples and percentile choices supplied → Exclude null values → Check finite latency
    → Sort once → Calculate mean and percentiles → Label tail coverage → Return summary
    """
    values = [value for value in samples if value is not None]
    if any(type(value) not in (int, float) or not isfinite(value) or value < 0 for value in values):
        raise ValueError("latency samples must be finite and nonnegative")
    if any(type(q) not in (int, float) or not isfinite(q) for q in quantiles):
        raise ValueError("percentiles must be finite numbers")
    ordered = sorted(values)
    n = len(ordered)
    coverage = {f"p{q}": ("minimum_sample_coverage" if n >= threshold else "insufficient_samples")
                for q, threshold in ((95, 100), (99, 500)) if q in quantiles}
    return {"n": n, "mean": sum(ordered) / n if n else None,
            **{f"p{q}": _percentile_sorted(ordered, q) for q in quantiles},
            "tail_reliability": coverage}


def summarize_outcomes(records: Iterable[RequestRecord | Mapping[str, Any]]) -> dict:
    """Count measured outcomes without treating unknown outcomes as successes.

    Flow: Records supplied → Check fields → Exclude warmup → Count each outcome → Separate
    completion, failure, and unknown counts → Return counts
    """
    return _outcome_counts(_records(records))


def _outcome_counts(rows: list[RequestRecord]) -> dict:
    """Count outcomes from records that the caller checked.

    Flow: Checked records supplied → Exclude warmup → Count outcomes → Separate completion,
    failure, and unknown counts → Return counts
    """
    measured = [row for row in rows if not row.warmup]
    counts = Counter(row.outcome or "unknown" for row in measured)
    completed = sum(counts.get(name, 0) for name in SUCCESS_OUTCOMES)
    unknown = counts.get("unknown", 0)
    return {"n": len(measured), "counts": dict(sorted(counts.items())),
            "completed": completed, "failed": len(measured) - completed - unknown,
            "unknown": unknown, "excluded_warmup": len(rows) - len(measured)}


def summarize(metrics: Iterable[RequestRecord | Mapping[str, Any]]) -> dict:
    """Report successful latency separately from all measured request outcomes.

    Legacy timing fields remain separately named. Missing values do not increase a sample count.

    Flow: Records supplied → Check fields → Count measured outcomes → Select request and count
    samples → Summarize timing boundaries → Return summary and coverage
    """
    rows = _records(metrics)
    outcomes = _outcome_counts(rows)
    successful = [row for row in rows if not row.warmup and row.outcome in SUCCESS_OUTCOMES]
    result = {"n": outcomes["n"], "successful_requests": len(successful), "outcomes": outcomes}
    for name in ("total_ms", "first_output_ms", "queue_wait_ms", "upstream_ms",
                 "engine_ttft_ms", "engine_tpot_ms"):
        result[name] = latency_summary(getattr(row, name) for row in successful)
    count_attempts = [row for row in rows if not row.warmup and
                      (row.tokenization_ms is not None or row.admission_prompt_tokens is not None)]
    counted = [row for row in count_attempts if row.admission_prompt_tokens is not None]
    failed_counts = [row for row in count_attempts if row.admission_prompt_tokens is None]
    result["tokenization_ms"] = latency_summary(row.tokenization_ms for row in counted)
    result["failed_tokenization_ms"] = latency_summary(row.tokenization_ms for row in failed_counts)
    result["tokenization_coverage"] = {
        "attempted": len(count_attempts),
        "counted": len(counted),
        "failed": len(failed_counts),
        "not_attempted": outcomes["n"] - len(count_attempts),
    }
    result["ttft_ms"] = latency_summary((row.ttft_ms for row in successful), (50, 95))
    for name, output in (("tpot_ms", "mean_tpot_ms"), ("throughput_tps", "mean_throughput_tps")):
        known = [getattr(row, name) for row in successful if getattr(row, name) is not None]
        result[output] = sum(known) / len(known) if known else None
        result[output + "_n"] = len(known)
    return result


def throughput(records: Iterable[RequestRecord | Mapping[str, Any]],
               started_monotonic_s: float, finished_monotonic_s: float) -> dict:
    """Calculate completed request and output-token rates over the supplied run window.

    Supply records from this run window. Missing token counts keep the complete token rate null.
    The known-token rate covers only requests with reported counts.

    Flow: Run records and window supplied → Check positive finite window → Exclude warmup and
    failures → Count completions and known tokens → Divide by elapsed time → Return rates
    """
    if (type(started_monotonic_s) not in (int, float)
            or type(finished_monotonic_s) not in (int, float)
            or not isfinite(started_monotonic_s) or not isfinite(finished_monotonic_s)
            or finished_monotonic_s <= started_monotonic_s):
        raise ValueError("run window must be finite and positive")
    successful = [row for row in _records(records)
                  if not row.warmup and row.outcome in SUCCESS_OUTCOMES]
    elapsed = finished_monotonic_s - started_monotonic_s
    counts = [row.completion_tokens if row.completion_tokens is not None else row.tokens
              for row in successful]
    known = [value for value in counts if value is not None]
    known_rate = sum(known) / elapsed if known or not successful else None
    return {"elapsed_s": elapsed, "completed_requests": len(successful),
            "known_token_requests": len(known), "requests_per_s": len(successful) / elapsed,
            "output_tokens_per_s": known_rate if len(known) == len(successful) else None,
            "known_output_tokens_per_s": known_rate}
