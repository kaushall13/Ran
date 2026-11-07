"""Check Idea 12 prompt-lookup inputs, counters, gates, and report rebuilding.

GPU means graphics processing unit. YAML means YAML Ain't Markup Language.
Flow: Fixed recipe and raw evidence supplied → Check study gates → Verify rebuilt values
"""
import json
from pathlib import Path

import pytest
import yaml

import experiments.prompt_lookup as prompt_lookup


def _metric(name: str, value: float, labels: str = '{model_name="qwen"}') -> dict:
    return {"name": name, "labels": labels, "value": value}


def test_recipe_accepts_only_fixed_controls(tmp_path, monkeypatch):
    """Accept the checked recipe and reject changed study controls."""
    root = tmp_path / "repo"
    (root / "configs").mkdir(parents=True)
    (root / "runtimes" / "vllm" / "configs").mkdir(parents=True)
    service = root / "configs" / "service.yaml"
    model = root / "runtimes" / "vllm" / "configs" / "qwen3.5-0.8b.yaml"
    service.write_text("service: {}\n", encoding="utf-8")
    model.write_text("runtime: vllm\n", encoding="utf-8")
    monkeypatch.setattr(prompt_lookup, "ROOT", root)
    monkeypatch.setattr(prompt_lookup, "MODEL_CONFIG", model)
    recipe = yaml.safe_load(prompt_lookup.RECIPE_PATH.read_text(encoding="utf-8"))
    recipe["service_source"] = "configs/service.yaml"
    recipe["model_source"] = "runtimes/vllm/configs/qwen3.5-0.8b.yaml"
    path = root / "recipe.yaml"
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")

    loaded = prompt_lookup.load_prompt_lookup_config(path)
    assert loaded["engine_controls"]["async_scheduling"] is False
    assert loaded["engine_controls"]["enable_prefix_caching"] is False

    recipe["max_temperature_c"] = 100
    path.write_text(yaml.safe_dump(recipe), encoding="utf-8")
    with pytest.raises(ValueError, match="fixed Idea 12 control"):
        prompt_lookup.load_prompt_lookup_config(path)


def test_corpus_has_disjoint_fixed_workloads(monkeypatch):
    """Build stable named groups with exact token targets and distinct case identifiers."""
    monkeypatch.setattr(prompt_lookup, "_fit_prompt",
                        lambda _tokenizer, tail, target: (tail, [7] * target))
    corpus = prompt_lookup._make_corpus(object(), 1024)

    assert {name: len(rows) for name, rows in corpus.items()} == {
        "copy": 40, "ordinary": 40, "near_copy": 4, "support": 8, "warmup": 32,
    }
    identifiers = [row["case_id"] for rows in corpus.values() for row in rows]
    assert len(identifiers) == len(set(identifiers))
    assert all(row["prompt_tokens"] == 1024 and len(row["prompt_token_ids"]) == 1024
               for rows in corpus.values() for row in rows)


def test_frozen_corpus_json_limit_accepts_token_vectors_over_two_mebibytes(tmp_path):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps({"payload": "x" * (2 * 1024 * 1024)}), encoding="utf-8")
    assert prompt_lookup._read_json(path)["payload"].startswith("x")


def test_speculative_deltas_match_full_metric_labels_and_preserve_missing():
    """Compute accepted and rejected token counts without converting missing values to zero."""
    before = [_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 4),
              _metric(prompt_lookup.METRIC_NAMES["accepted_tokens"], 2),
              _metric(prompt_lookup.METRIC_NAMES["draft_rounds"], 2),
              _metric(prompt_lookup.METRIC_NAMES["accepted_positions"], 2)]
    after = [_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 14),
             _metric(prompt_lookup.METRIC_NAMES["accepted_tokens"], 8),
             _metric(prompt_lookup.METRIC_NAMES["draft_rounds"], 5),
             _metric(prompt_lookup.METRIC_NAMES["accepted_positions"], 8)]

    result = prompt_lookup.speculative_deltas(before, after, "engine-1")

    assert result["draft_tokens"]["total"] == 10
    assert result["accepted_tokens"]["total"] == 6
    assert result["rejected_draft_tokens"] == 4
    assert result["acceptance_fraction"] == pytest.approx(0.6)
    assert prompt_lookup.speculative_deltas(None, after)["draft_tokens"] is None


def test_rejection_coverage_waits_for_screening_without_zero_filling_missing_counters():
    pending = prompt_lookup._rejection_coverage(
        {"ngram-k1": None, "ngram-k2": 0},
        {"ngram-k1": [None, 0], "ngram-k2": [0], "ngram-k4": [None]},
    )
    assert pending["status"] == "unverified"
    assert pending["conditions"]["ngram-k1"] == {
        "rejected_draft_tokens": 0, "known_observations": 1,
        "missing_observations": 2, "status": "unverified",
    }

    observed = prompt_lookup._rejection_coverage(
        {"ngram-k1": None}, {"ngram-k1": [0, 2]})
    assert observed["status"] == "observed"
    assert observed["conditions"]["ngram-k1"]["rejected_draft_tokens"] == 2


def test_screening_selects_only_candidates_with_passed_support_and_rejection():
    study = {"candidate_support": {"ngram-k1": "token_parity_unverified",
                                   "ngram-k2": "passed", "ngram-k4": "passed"}}
    candidates = prompt_lookup._passed_candidates(study)
    assert candidates == ["ngram-k2", "ngram-k4"]
    scores = {
        "ngram-k2": {"copy-screen": {"matched_cases": 8, "matched_total_ms_p50": 100}},
        "ngram-k4": {"copy-screen": {"matched_cases": 8, "matched_total_ms_p50": 103}},
    }
    coverage = {"conditions": {"ngram-k2": {"status": "observed"},
                                "ngram-k4": {"status": "observed"}}}
    selection = prompt_lookup._screening_selection(scores, candidates, True, coverage)
    assert selection["condition"] == "ngram-k2"
    assert selection["ranked"] is True


def test_screening_leaves_all_candidates_unselected_without_rejection():
    coverage = {"conditions": {"ngram-k1": {"status": "unverified"}}}
    selection = prompt_lookup._screening_selection(
        {"ngram-k1": {"copy-screen": {"matched_cases": 8, "matched_total_ms_p50": 100}}},
        ["ngram-k1"], True, coverage)
    assert selection["condition"] is None
    assert "unverified" in selection["reason"]


@pytest.mark.parametrize("before,after", [
    ([_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 1)],
     [_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 2, '{model_name="other"}')]),
    ([_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 3)],
     [_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 2)]),
    ([_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 0),
      _metric(prompt_lookup.METRIC_NAMES["accepted_tokens"], 0)],
     [_metric(prompt_lookup.METRIC_NAMES["draft_tokens"], 1),
      _metric(prompt_lookup.METRIC_NAMES["accepted_tokens"], 2)]),
])
def test_speculative_deltas_reject_label_changes_resets_and_overacceptance(before, after):
    with pytest.raises(ValueError):
        prompt_lookup.speculative_deltas(before, after)


def test_token_difference_reports_first_mismatch_and_length_changes():
    assert prompt_lookup._first_token_difference([1, 2, 3], [1, 9, 3]) == {
        "position": 1, "baseline_token": 2, "candidate_token": 9,
    }
    assert prompt_lookup._first_token_difference([1], [1, 2]) == {
        "position": 1, "baseline_token": None, "candidate_token": 2,
    }
    assert prompt_lookup._first_token_difference([1, 2], [1, 2]) is None


def test_condition_gate_allows_disclosed_software_slowdown_but_rejects_hardware():
    config = {"max_temperature_c": 80, "max_gpu_memory_fraction": 0.92}
    gpu = {"temp_c": 64, "host_temp_c": 64, "used_mib": 1000,
           "total_mib": 10000, "thermal_throttle": True,
           "software_thermal_slowdown": True, "hardware_thermal_slowdown": False,
           "software_power_cap": True}
    prompt_lookup._condition_controls({"power": {"line_status": "online"}, "gpu": gpu}, config)
    gpu["hardware_thermal_slowdown"] = True
    with pytest.raises(RuntimeError, match="hardware thermal slowdown"):
        prompt_lookup._condition_controls({"power": {"line_status": "online"}, "gpu": gpu}, config)


def test_verify_readback_returns_checked_settings_synchronously(monkeypatch):
    expected = {"speculative_config": None, "async_scheduling": False,
                "enable_prefix_caching": False}
    monkeypatch.setattr(prompt_lookup, "read_vllm_speculative_settings", lambda _pid: expected)
    assert prompt_lookup._verify_readback(None, 321, {"candidate_draft_tokens": None}) == expected


def test_pending_report_states_missing_live_data(tmp_path, monkeypatch):
    """Write a pending report without presenting absent performance as zero."""
    folder = tmp_path / "idea-12-prompt-lookup-test"
    folder.mkdir()
    study = {"study_id": "test", "status": "initialized", "candidate_support": {
        "baseline": "pending", "ngram-k1": "pending", "ngram-k2": "pending", "ngram-k4": "pending",
    }, "support_attempts": [], "screening_selection": {}, "selected_candidate": None,
        "performance_legs": []}
    (folder / "study.json").write_text(json.dumps(study), encoding="utf-8")
    report = tmp_path / "report.md"
    monkeypatch.setattr(prompt_lookup, "REPORT_PATH", report)
    monkeypatch.setattr(prompt_lookup, "_check_source_vectors", lambda _folder: {})
    monkeypatch.setattr(prompt_lookup, "compare_study", lambda _folder: {
        "status": "incomplete", "pairs": [], "missing_legs": ["leg-01-A"],
    })

    result = prompt_lookup.write_report(folder)
    text = result.read_text(encoding="utf-8")

    assert "support pending" in text
    assert "No latency or throughput result is available" in text
    assert "not reported as zero" in text


def test_study_path_symlink_is_detected(tmp_path):
    root = tmp_path / "study"
    root.mkdir()
    target = root / "real"
    target.mkdir()
    link = root / "link"
    link.symlink_to(target, target_is_directory=True)
    assert prompt_lookup._has_symlink_component(link, root)
