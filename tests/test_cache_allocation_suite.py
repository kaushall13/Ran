"""Check Idea 9 inputs, metric semantics, gates, and artifact boundaries.

Flow: Controlled study mappings and metric snapshots supplied → Run offline checks → Assert exact evidence classes
"""
import asyncio
import json
import re

import pytest

from benchmark import cache_allocation_suite as suite


def _study_config(idea8_path):
    """Build the fixed study mapping with one temporary Idea 8 path."""
    return {
        "version": 1,
        "idea8_study": str(idea8_path),
        "pilot_request_counts": [96, 192, 384],
        "points": [{"id": name, "max_num_seqs": seqs, "prompt_tokens": tokens}
                   for name, seqs, tokens in suite.EXPECTED_POINTS],
        "controls": dict(suite.FIXED_CONTROLS),
        "thermal_scope_decision": suite.THERMAL_SCOPE_DECISION,
    }


def _metrics(*, hits=0, requests=0, include_histogram=False):
    """Build exact labels and optional zero-valued native histograms."""
    lines = [
        'vllm:kv_cache_usage_perc{model_name="model",engine="0"} 0',
        'vllm:num_requests_running{model_name="model",engine="0"} 0',
        'vllm:num_requests_waiting{model_name="model",engine="0"} 0',
        'vllm:prefix_cache_queries_total{model_name="model",engine="0"} 0',
        f'vllm:prefix_cache_hits_total{{model_name="model",engine="0"}} {hits}',
        'vllm:num_preemptions_total{model_name="model",engine="0"} 0',
        f'vllm:request_success_total{{model_name="model",engine="0",finished_reason="stop"}} {requests}',
    ]
    if include_histogram:
        labels = 'model_name="model",engine="0"'
        for base in suite.METRIC_PREFIXES:
            for boundary in suite.RESIDENCY_BUCKETS:
                lines.append(f'{base}_bucket{{{labels},le="{boundary}"}} 0')
            lines.extend([f'{base}_count{{{labels}}} 0', f'{base}_sum{{{labels}}} 0'])
    return "\n".join(lines) + "\n"


def test_load_allocation_study_checks_fixed_points_and_controls(tmp_path, monkeypatch):
    """Accept fixed point inputs and reject a confounded prompt matrix."""
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    source = tmp_path / "idea8.json"
    source.write_text("{}", encoding="utf-8")
    config = _study_config(source)
    assert suite.load_allocation_study(config)["_idea8_path"] == source.resolve()
    config["points"][1]["prompt_tokens"] = 1024
    with pytest.raises(ValueError, match="five-point matrix"):
        suite.load_allocation_study(config)


@pytest.mark.parametrize("prompt_tokens,shared_tokens", [
    (1024, 544), (2048, 1632), (3072, 2176),
])
def test_point_workload_uses_exact_length_and_aligned_prefix(prompt_tokens, shared_tokens):
    """Build exact point prompts before checking them against native tokenization.

    Flow: Fixed source and tokenizer supplied → Build point workload → Check prompt lengths and prefix alignment
    """
    from benchmark.prefix_suite import _lcp

    class WordTokenizer:
        def __init__(self):
            self.ids = {}

        def encode(self, text, add_special_tokens=True):
            pieces = re.findall(r"\n+| [A-Za-z0-9]+|[A-Za-z0-9]+|[^\w\s]|\s+", text)
            if add_special_tokens:
                pieces.insert(0, "<BOS>")
            return [self.ids.setdefault(piece, len(self.ids)) for piece in pieces]

    source = {
        "shared_prefix_tokens": 2176,
        "hash_granularity": 544,
        "families": [{"prompts": {"B": {"prompt": "Source marker.\nBody sentence."}}}],
        "warmup_cases": [],
    }
    point = {"id": f"point-{prompt_tokens}", "max_num_seqs": 8,
             "prompt_tokens": prompt_tokens}
    workload = suite._workload_for_point(source, point, WordTokenizer(), 2)

    assert workload["prompt_tokens"] == prompt_tokens
    assert workload["shared_prefix_tokens"] == shared_tokens
    for family in workload["families"]:
        prompts = family["prompts"]
        assert len(prompts["A"]["local_tokens"]) == prompt_tokens
        assert len(prompts["B"]["local_tokens"]) == prompt_tokens
        assert _lcp(prompts["A"]["local_tokens"],
                    prompts["B"]["local_tokens"]) == shared_tokens
    assert all(len(item["local_tokens"]) == prompt_tokens
               for item in [*workload["warmup_cases"], *workload["churn_cases"]])


def test_prepare_keeps_unpassed_idea8_gate_pending(tmp_path, monkeypatch):
    """Preserve the blocked prerequisite and avoid GPU collection."""
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    artifact_root = tmp_path / "Ideas" / "phase2" / "artifacts"
    monkeypatch.setattr(suite, "ARTIFACT_ROOT", artifact_root)
    idea8_path = artifact_root / "idea-8" / "study.json"
    idea8_path.parent.mkdir(parents=True)
    idea8_path.write_text(json.dumps({"status": "blocked", "pilot_status": "pending"}),
                          encoding="utf-8")
    study_dir = asyncio.run(suite.prepare_allocation_study(
        _study_config(idea8_path), artifact_root,
    ))
    manifest = json.loads((study_dir / "study.json").read_text())
    assert manifest["status"] == "pending"
    assert manifest["tasks"] == []
    result = asyncio.run(suite.collect_next_leg(study_dir))
    assert result["status"] == "pending"
    assert result["reason"] == "Idea 8 pilot has not passed"


def test_snapshot_keeps_exact_metrics_and_known_zero_histograms():
    """Keep present zero buckets distinct from absent histogram series."""
    snapshot = suite.snapshot_allocation_metrics(
        _metrics(include_histogram=True), "model", monotonic_s=1.0,
    )
    assert snapshot["time_monotonic_s"] == 1.0
    assert "vllm:kv_block_reuse_gap_seconds_count" in snapshot["present_series"]
    assert all(item["value"] == 0 for item in snapshot["samples"]
               if item["name"].endswith(("_count", "_bucket")))
    absent = suite.snapshot_allocation_metrics(_metrics(), "model")
    assert "vllm:kv_block_reuse_gap_seconds_count" not in absent["present_series"]


def test_snapshot_accepts_native_vllm_engine_index_label():
    """Accept the numeric engine index emitted by a single-engine vLLM server."""
    text = _metrics(include_histogram=True)
    snapshot = suite.snapshot_allocation_metrics(text, "model")
    assert {item["labels"]["engine"] for item in snapshot["samples"]} == {"0"}


@pytest.mark.parametrize("text", [
    _metrics().replace('engine="0"', 'engine="other"'),
    _metrics().replace(
        'vllm:prefix_cache_hits_total{model_name="model",engine="0"} 0',
        'vllm:prefix_cache_hits_total{model_name="model",engine="0"} 0\n'
        'vllm:prefix_cache_hits_total{model_name="model",engine="0"} 0',
    ),
    _metrics().replace(
        'vllm:num_requests_running{model_name="model",engine="0"} 0',
        'vllm:num_requests_running{model_name="model",engine="0"} 0\n'
        'vllm:num_requests_running{model_name="model",engine="0"} 0',
    ),
])
def test_snapshot_rejects_wrong_identity_and_duplicate_samples(text):
    """Reject wrong engine labels and duplicate Prometheus series."""
    with pytest.raises(ValueError):
        suite.snapshot_allocation_metrics(text, "model")


def test_allocation_delta_preserves_missing_and_rejects_counter_reset():
    """Keep missing series explicit and reject a counter decrease."""
    before = suite.snapshot_allocation_metrics(_metrics(hits=4), "model")
    after = suite.snapshot_allocation_metrics(_metrics(hits=4).replace(
        "vllm:num_requests_waiting{model_name=\"model\",engine=\"0\"} 0\n", ""), "model")
    delta = suite.allocation_delta(before, after)
    assert any(item["name"] == "vllm:num_requests_waiting"
               for item in delta["missing_series"])
    reset = suite.snapshot_allocation_metrics(_metrics(hits=2), "model")
    with pytest.raises(ValueError, match="counter reset"):
        suite.allocation_delta(before, reset)


def test_histogram_requires_fixed_bounds_and_matching_infinity_count():
    """Reject incomplete buckets and a mismatched positive-infinity count."""
    text = _metrics(include_histogram=True)
    with pytest.raises(ValueError, match="unknown histogram bucket"):
        suite.snapshot_allocation_metrics(text.replace(
            f'le="{suite.RESIDENCY_BUCKETS[0]}"', 'le="999"', 1), "model")
    bad = text.replace(
        'vllm:kv_block_lifetime_seconds_bucket{model_name="model",engine="0",le="+Inf"} 0',
        'vllm:kv_block_lifetime_seconds_bucket{model_name="model",engine="0",le="+Inf"} 1',
    )
    with pytest.raises(ValueError, match=r"\+Inf bucket"):
        suite.snapshot_allocation_metrics(bad, "model")


def test_lifecycle_gate_requires_both_histogram_counts():
    """Require lifetime and reuse-gap progress without claiming a named prefix eviction."""
    result = suite.lifecycle_progress({"series": {
        "vllm:kv_block_lifetime_seconds_count": [{"value": 2}],
        "vllm:kv_block_reuse_gap_seconds_count": [{"value": 1}],
    }})
    assert result == {"status": "passed", "lifetime_count_delta": 2,
                      "reuse_gap_count_delta": 1,
                      "proves_specific_prefix_eviction": False}
    no_progress = suite.lifecycle_progress({"series": {}})
    assert no_progress["status"] == "no_progress"
    assert no_progress["lifetime_count_delta"] is None


def test_cache_layout_reads_group_capacity_and_memory_from_real_log():
    """Parse actual historical startup evidence without using it as a new measurement."""
    from pathlib import Path

    log = Path("Ideas/phase2/artifacts/idea-6-capacity-20261103/support/S8/process-logs/engine.log")
    result = suite.inspect_cache_layout(log.read_text(encoding="utf-8"), {"max_num_seqs": 8})
    assert result["cache_group_sizes_blocks"] == [544, 544, 544, 544]
    assert result["cache_capacity_tokens"] == 167936
    assert result["cache_pool_gib"] == 3.57
    assert result["per_group_active_block_counts"] is None


def test_candidate_fallback_requires_explicit_32_support_failure():
    """Use sixteen only when thirty-two is explicitly unsupported."""
    study = {"points": {
        "seq-8-prompt-2048": {"pilot_status": "passed"},
        "seq-16-prompt-2048": {"pilot_status": "passed"},
        "seq-32-prompt-2048": {"pilot_status": "no_progress"},
    }, "support": {"16": {"status": "supported"}, "32": {"status": "supported"}},
       "tasks": [], "status": "prepared", "candidate_sequence_capacity": None}
    suite._schedule_confirmations(study)
    assert study["candidate_sequence_capacity"] is None
    study["support"]["32"]["status"] = "unsupported"
    suite._schedule_confirmations(study)
    assert study["candidate_sequence_capacity"] == 16
    assert [item["task_id"] for item in study["tasks"]] == [
        "confirmation-01-A", "confirmation-01-B", "confirmation-02-A",
        "confirmation-02-B", "confirmation-03-A", "confirmation-03-B",
    ]


def test_run_checker_rejects_artifacts_outside_study(tmp_path, monkeypatch):
    """Keep offline validators inside the Idea 9 artifact root."""
    artifact_root = tmp_path / "Ideas" / "phase2" / "artifacts"
    artifact_root.mkdir(parents=True)
    monkeypatch.setattr(suite, "ROOT", tmp_path)
    monkeypatch.setattr(suite, "ARTIFACT_ROOT", artifact_root)
    outside = tmp_path / "attempt"
    outside.mkdir()
    with pytest.raises(ValueError, match="inside its study artifact"):
        suite.check_allocation_run(outside, artifact_root / "study")
