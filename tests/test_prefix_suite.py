"""Check native prefix workload and counter evidence."""

import json
import re

import pytest

from benchmark.prefix_suite import (
    FIXED_CONTROLS,
    _check_leg_samples,
    _check_owned_cleanup,
    _checked_hardware_conditions,
    _check_workload_vectors,
    _fit_prompt,
    _lcp,
    _parse_metrics,
    _parse_support_log,
    check_prefix_delta,
    load_prefix_study,
)


def _counter_snapshot(queries, hits, preemptions=0):
    labels = 'model_name="qwen3.5-0.8b-vllm",engine="0"'
    return {
        "queries": {
            "name": "vllm:prefix_cache_queries_total",
            "labels": labels,
            "value": queries,
        },
        "hits": {
            "name": "vllm:prefix_cache_hits_total",
            "labels": labels,
            "value": hits,
        },
        "preemptions": {
            "name": "vllm:num_preemptions_total",
            "labels": labels,
            "value": preemptions,
        },
    }


def _family(name, marker):
    shared = [marker, 2, 3, 4]
    values = {
        "A": shared + [5, 6],
        "B": shared + [7, 8],
        "Z": [marker + 1, 20, 21, 22, 23, 24],
        "D": [marker + 2, 30, 31, 32, 33, 34],
    }
    return {
        "family_id": name,
        "prompts": {
            role: {
                "native_tokens": tokens,
                "native_count": 6,
                "local_tokens": list(tokens),
                "max_tokens": 32,
            }
            for role, tokens in values.items()
        },
    }


def _small_workload():
    warmups = [
        {
            "case_id": "warmup-01",
            "native_tokens": [40, 41, 42, 43, 44, 45],
            "native_count": 6,
            "local_tokens": [40, 41, 42, 43, 44, 45],
            "max_tokens": 32,
        },
        {
            "case_id": "warmup-02",
            "native_tokens": [50, 51, 52, 53, 54, 55],
            "native_count": 6,
            "local_tokens": [50, 51, 52, 53, 54, 55],
            "max_tokens": 32,
        },
    ]
    return {
        "shared_prefix_tokens": 4,
        "prompt_tokens": 6,
        "hash_granularity": 2,
        "pilot_families": [_family("pilot-01", 10)],
        "families": [_family("family-01", 20)],
        "warmup_cases": warmups,
    }


def _resolved():
    return {
        "version": "0.30.0",
        "enable_prefix_caching": True,
        "prefix_match_unit": None,
        "prefix_caching_hash_algo": "sha256",
        "prefix_cache_retention_interval": 0,
        "block_size": 16,
        "max_num_seqs": 8,
        "max_num_batched_tokens": 2048,
        "enable_chunked_prefill": True,
    }


def test_load_prefix_study_records_idea7_scope_decision():
    study = load_prefix_study("Ideas/phase2/configs/idea-8-prefix-study.yaml")

    assert study["prior_gate_status"] == "scope_decision"
    assert "user explicitly authorized Idea 8" in study["prior_gate_evidence"]
    assert study["controls"] == FIXED_CONTROLS
    assert study["_source_hashes"]["source_suite"]


def test_prompt_suffix_starts_diverging_at_the_shared_prefix_boundary():
    class WordTokenizer:
        def __init__(self):
            self.ids = {}

        def encode(self, text, add_special_tokens=True):
            pieces = re.findall(r"\n| [A-Za-z]+|[A-Za-z]+|.", text)
            if add_special_tokens:
                pieces.insert(0, "<BOS>")
            return [self.ids.setdefault(piece, len(self.ids)) for piece in pieces]

    tokenizer = WordTokenizer()
    prefix_tokens = tokenizer.encode("Record x", add_special_tokens=True)
    _, primer = _fit_prompt(tokenizer, "Record x", "Primer note", 8)
    _, probe = _fit_prompt(tokenizer, "Record x", "Probe note", 8)

    assert len(primer) == len(probe) == 8
    assert _lcp(primer, probe) == len(prefix_tokens)


def test_load_prefix_study_rejects_unapproved_control_changes():
    study = load_prefix_study("Ideas/phase2/configs/idea-8-prefix-study.yaml")
    study = {key: value for key, value in study.items() if not key.startswith("_")}
    study["controls"]["max_num_seqs"] = 4

    with pytest.raises(ValueError, match="fixed Idea 8"):
        load_prefix_study(study)


def test_support_resolves_equal_hybrid_groups_and_token_lengths():
    result = _parse_support_log(
        "enable_prefix_caching=True\n"
        "Mamba cache mode is set to 'align'\n"
        "kv cache group sizes [544, 544, 544, 544]\n"
        "kv lcm block sizes 544\n",
        _resolved(),
        {"cache.py": "a" * 64},
    )

    assert result["hash_granularity"] == 544
    assert result["resume_alignment"] == 544
    assert result["shared_prefix_tokens"] == 2176
    assert result["prompt_tokens"] == 2240


def test_support_rejects_missing_or_inconsistent_hybrid_boundaries():
    with pytest.raises(RuntimeError, match="cache layout"):
        _parse_support_log("enable_prefix_caching=True", _resolved(), {})
    with pytest.raises(RuntimeError, match="group alignment"):
        _parse_support_log(
            "enable_prefix_caching=True\n"
            "Mamba cache mode is set to 'align'\n"
            "kv cache group sizes [544, 544]\n"
            "kv lcm block sizes 16\n",
            _resolved(),
            {},
        )


def test_native_metrics_keep_only_exact_local_series():
    labels = 'model_name="qwen3.5-0.8b-vllm",engine="0"'
    parsed = _parse_metrics(
        f"vllm:prefix_cache_queries_total{{{labels}}} 2240\n"
        f"vllm:prefix_cache_hits_total{{{labels}}} 544\n"
        f"vllm:num_preemptions_total{{{labels}}} 0\n"
        f"vllm:external_prefix_cache_hits_total{{{labels}}} 999\n"
        f"vllm:prefix_cache_queries_created{{{labels}}} 1\n"
    )

    assert parsed["queries"]["value"] == 2240
    assert parsed["hits"]["value"] == 544
    assert parsed["preemptions"]["value"] == 0
    assert parsed["queries"]["labels"] == "{" + labels + "}"


def test_native_metrics_reject_mismatched_labels_and_duplicate_series():
    labels = 'model_name="qwen",engine="0"'
    with pytest.raises(ValueError, match="ambiguous"):
        _parse_metrics(
            f"vllm:prefix_cache_queries_total{{{labels}}} 5\n"
            f"vllm:prefix_cache_queries_total{{{labels},worker=\"1\"}} 5\n"
            f"vllm:prefix_cache_hits_total{{{labels}}} 0\n"
            f"vllm:num_preemptions_total{{{labels}}} 0\n"
        )
    with pytest.raises(ValueError, match="mismatched"):
        _parse_metrics(
            f"vllm:prefix_cache_queries_total{{{labels}}} 5\n"
            f"vllm:prefix_cache_hits_total{{{labels},worker=\"1\"}} 0\n"
            f"vllm:num_preemptions_total{{{labels}}} 0\n"
        )


def test_warm_delta_requires_verified_aligned_reuse():
    before = _counter_snapshot(0, 0)
    after = _counter_snapshot(2240, 1088)

    result = check_prefix_delta(before, after, 2240, "warm", 2176, 544)

    assert result["hits"] == 1088
    assert result["hit_fraction"] == pytest.approx(1088 / 2240)


def test_cold_delta_rejects_hits_and_query_mismatch():
    before = _counter_snapshot(0, 0)
    with pytest.raises(ValueError, match="cold or unrelated"):
        check_prefix_delta(
            before, _counter_snapshot(2240, 544), 2240, "cold", 2176, 544,
        )
    with pytest.raises(ValueError, match="queried-token"):
        check_prefix_delta(
            before, _counter_snapshot(2239, 0), 2240, "cold", 2176, 544,
        )


def test_prefix_token_relationships_require_equal_native_and_local_vectors():
    assert _check_workload_vectors(_small_workload())["all_relationships_verified"] is True
    workload = _small_workload()
    workload["families"][0]["prompts"]["B"]["native_tokens"][3] = 99
    workload["families"][0]["prompts"]["B"]["local_tokens"][3] = 99

    with pytest.raises(ValueError, match="shared token prefix"):
        _check_workload_vectors(workload)


def test_unrelated_prompts_must_diverge_before_the_hash_unit():
    workload = _small_workload()
    shared = workload["families"][0]["prompts"]["A"]["native_tokens"][:]
    workload["warmup_cases"][0]["native_tokens"] = shared
    workload["warmup_cases"][0]["local_tokens"] = shared

    with pytest.raises(ValueError, match="unrelated prompts"):
        _check_workload_vectors(workload)


def test_leg_sample_evidence_checks_gpu_admission_identity_and_power(tmp_path):
    leg_dir = tmp_path / "leg"
    run_dir = leg_dir / "runs" / "one"
    run_dir.mkdir(parents=True)
    identity = {"gateway_pid": 123}
    support = {"prompt_tokens": 2240}
    gpu = {"used_mib": 100, "total_mib": 1000, "temp_c": 43,
           "thermal_throttle": False}
    health = {
        "ok": True, "process_id": 123, "abort_pending": 0,
        "admission": {"in_flight": 0, "queued": 0, "reserved_tokens_in_flight": 0},
    }
    rows = [
        {"health": health, "power": {"line_status": "online"}, "error": None, "critical": None},
        {"health": health, "power": {"line_status": "online"}, "error": None, "critical": None},
    ]
    (run_dir / "samples.jsonl").write_text(json.dumps(gpu) + "\n")
    (leg_dir / "admission.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))

    result = _check_leg_samples(leg_dir, run_dir, identity, support)

    assert result == {"gpu_samples": 1, "admission_samples": 2, "power_samples": 2}
    rows[1]["health"] = {**health, "process_id": 999}
    (leg_dir / "admission.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="identity"):
        _check_leg_samples(leg_dir, run_dir, identity, support)


def test_hardware_gate_rejects_active_throttle_and_temperature_limit(monkeypatch):
    import benchmark.prefix_suite as prefix_suite

    safe = {"power": {"line_status": "online"}, "gpu": {
        "thermal_throttle": False, "temp_c": 43, "used_mib": 100,
        "total_mib": 1000,
    }}
    monkeypatch.setattr(prefix_suite, "_hardware_conditions", lambda **_kwargs: safe)
    assert _checked_hardware_conditions() == safe

    software_slowdown = {**safe, "gpu": {
        **safe["gpu"], "thermal_throttle": True,
        "software_thermal_slowdown": True, "hardware_thermal_slowdown": False,
    }}
    monkeypatch.setattr(prefix_suite, "_hardware_conditions",
                        lambda **_kwargs: software_slowdown)
    assert _checked_hardware_conditions() == software_slowdown

    monkeypatch.setattr(prefix_suite, "_hardware_conditions", lambda **_kwargs: {
        **safe, "gpu": {**safe["gpu"], "thermal_throttle": True,
                         "software_thermal_slowdown": True,
                         "hardware_thermal_slowdown": True},
    })
    with pytest.raises(RuntimeError, match="safety limit"):
        _checked_hardware_conditions()

    monkeypatch.setattr(prefix_suite, "_hardware_conditions", lambda **_kwargs: {
        **safe, "gpu": {**safe["gpu"], "temp_c": 85},
    })
    with pytest.raises(RuntimeError, match="safety limit"):
        _checked_hardware_conditions()


def test_leg_cleanup_pids_must_match_the_saved_service_identity():
    leg = {
        "identity": {"engine_pid": 10, "gateway_pid": 11, "instance_id": "service"},
        "cleanup": {"owned_processes": {
            "engine": {"pid": 10, "returncode": -15},
            "gateway": {"pid": 11, "returncode": -15},
        }},
    }

    assert _check_owned_cleanup(leg) == leg["identity"]
    leg["cleanup"]["owned_processes"]["engine"]["pid"] = 99
    with pytest.raises(ValueError, match="owned process identity"):
        _check_owned_cleanup(leg)
