"""Check runtime labels, compatibility callbacks, and shared record files.

Flow: Runtime settings supplied → Check labels → Run explicit measurement callback → Check
known percentiles and record summaries
"""
from benchmark.metrics import percentile, summarize
from benchmark.runner import run_single
from benchmark.workloads import MEDIUM_PROMPTS, SIMPLE_PROMPTS
from runtimes.vllm.api import build_response, route_hardcoded
from runtimes.vllm.serve import load_config
from telemetry.metrics import TelemetryRecord, record, summary


def test_api_tags_model() -> None:
    """Check configured model and runtime labels.

    Flow: Load runtime settings → Read labels → Build response → Check labels
    """
    cfg = load_config("runtimes/vllm/configs/qwen3.5-0.8b.yaml")
    model, runtime = route_hardcoded(cfg)
    resp = build_response("hi", "hello", cfg, {"total_ms": 1.0})
    assert (model, runtime) == ("qwen3.5-0.8b", "vllm")
    assert resp["model"] == "qwen3.5-0.8b" and resp["runtime"] == "vllm"


def test_workloads_present() -> None:
    """Check that compatibility workloads contain prompts.

    Flow: Read prompt sets → Check minimum case counts
    """
    assert len(SIMPLE_PROMPTS) >= 5 and len(MEDIUM_PROMPTS) >= 5


def test_percentile_and_summarize() -> None:
    """Check missing percentiles and supplied compatibility measurements.

    Flow: Check percentiles → Run explicit callback → Check records → Check summary
    """
    assert percentile([], 95) is None
    assert percentile([1, 2, 3, 4], 50) == 2.0
    assert percentile([1, 2, 3, 4], 100) == 4.0
    rows = run_single(
        {"logical_name": "qwen3.5-0.8b", "runtime": "vllm"},
        ["a", "b"],
        generate_fn=lambda p: ("t", 10.0, 1.0, 12.0, 5),
    )
    assert len(rows) == 2 and rows[0].model == "qwen3.5-0.8b"
    s = summarize(rows)
    assert s["n"] == 2 and s["total_ms"]["p50"] == 12.0


def test_telemetry_record_roundtrip(tmp_path) -> None:
    """Check successful measurement values after file serialization.

    Flow: Create successful record → Write shared schema → Read summary → Check known latency
    """
    p = tmp_path / "t.jsonl"
    record(
        TelemetryRecord(outcome="completed", ttft_ms=5, total_ms=10, model="qwen3.5-0.8b", runtime="vllm"),
        p,
    )
    s = summary(p)
    assert s["n"] == 1 and s["total_ms"]["mean"] == 10.0
