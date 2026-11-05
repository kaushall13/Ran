"""Check Idea 11's frozen quantization target and checkpoint integrity rules."""
import json

import pytest
import torch
from safetensors.torch import save_file

from experiments.quantize_weights import (
    target_inventory,
    update_safetensors_index_total_size,
    verify_unchanged_tensors,
)
from evaluation.precision import (
    _baseline_candidate,
    _cache_configuration,
    _cache_observation,
    _cell_metrics,
    _gpu_run_summary,
)


def _targets():
    values = {}
    for layer in range(24):
        for projection in ("gate", "up", "down"):
            values[f"model.language_model.layers.{layer}.mlp.{projection}_proj.weight"] = {
                "shape": [2, 128], "dtype": "BF16", "bytes": 512,
            }
    for layer in range(6):
        for projection in ("q", "k", "v", "o"):
            values[f"model.language_model.layers.{layer}.self_attn.{projection}_proj.weight"] = {
                "shape": [2, 128], "dtype": "BF16", "bytes": 512,
            }
    return values


def test_target_inventory_requires_the_frozen_96_group_compatible_matrices():
    targets = _targets()
    assert len(target_inventory(targets)) == 96
    with pytest.raises(ValueError, match="expected 96"):
        target_inventory(dict(list(targets.items())[:-1]))
    invalid = dict(targets)
    invalid[next(iter(invalid))] = {"shape": [2, 127], "dtype": "BF16", "bytes": 508}
    with pytest.raises(ValueError, match="group-128"):
        target_inventory(invalid)


def test_verify_unchanged_tensors_allows_only_targets_and_documented_mtp(tmp_path):
    source, candidate = tmp_path / "source", tmp_path / "candidate"
    source.mkdir()
    candidate.mkdir()
    original = _targets()
    source_tensors = {name: torch.ones(item["shape"], dtype=torch.bfloat16)
                      for name, item in original.items()}
    source_tensors["model.language_model.embed_tokens.weight"] = torch.tensor([[1, 2]], dtype=torch.bfloat16)
    source_tensors["mtp.aux.weight"] = torch.tensor([[3, 4]], dtype=torch.bfloat16)
    save_file(source_tensors, str(source / "model.safetensors"))
    candidate_tensors = {
        name.removesuffix(".weight") + ".weight_packed": torch.zeros((2, 64), dtype=torch.int32)
        for name in original
    }
    candidate_tensors.update({
        name.removesuffix(".weight") + ".weight_scale": torch.ones((2, 1), dtype=torch.float32)
        for name in original
    })
    candidate_tensors.update({
        name.removesuffix(".weight") + ".weight_shape": torch.tensor([2, 128], dtype=torch.int64)
        for name in original
    })
    candidate_tensors["model.language_model.embed_tokens.weight"] = source_tensors[
        "model.language_model.embed_tokens.weight"]
    save_file(candidate_tensors, str(candidate / "model.safetensors"))
    (candidate / "config.json").write_text(json.dumps({"tie_word_embeddings": True}))

    result = verify_unchanged_tensors(source, candidate, set(original))
    assert result["unchanged_tensor_count"] == 1
    assert result["mtp_omissions"] == ["mtp.aux.weight"]


def test_verify_unchanged_tensors_rejects_non_target_changes(tmp_path):
    source, candidate = tmp_path / "source", tmp_path / "candidate"
    source.mkdir()
    candidate.mkdir()
    source_tensors = _targets()
    stored = {name: torch.ones(item["shape"], dtype=torch.bfloat16)
              for name, item in source_tensors.items()}
    stored["ordinary.weight"] = torch.tensor([[1, 2]], dtype=torch.bfloat16)
    save_file(stored, str(source / "model.safetensors"))
    packed = {name.removesuffix(".weight") + ".weight_packed": torch.zeros((2, 64), dtype=torch.int32)
              for name in source_tensors}
    packed.update({name.removesuffix(".weight") + ".weight_scale": torch.ones((2, 1))
                   for name in source_tensors})
    packed.update({name.removesuffix(".weight") + ".weight_shape": torch.tensor([2, 128])
                   for name in source_tensors})
    packed["ordinary.weight"] = torch.tensor([[9, 2]], dtype=torch.bfloat16)
    save_file(packed, str(candidate / "model.safetensors"))
    (candidate / "config.json").write_text(json.dumps({"tie_word_embeddings": False}))
    with pytest.raises(ValueError, match="changed an unquantized tensor"):
        verify_unchanged_tensors(source, candidate, set(source_tensors))


def test_safetensors_index_total_size_matches_restored_tensor_payloads(tmp_path):
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    save_file({"weight": torch.ones(2, dtype=torch.bfloat16)},
              str(checkpoint / "model.safetensors"))
    index = {"metadata": {"total_size": 100},
             "weight_map": {"weight": "model.safetensors"}}
    index_path = checkpoint / "model.safetensors.index.json"
    index_path.write_text(json.dumps(index))

    result = update_safetensors_index_total_size(checkpoint, update=True)

    assert result == {"previous_total_size": 100, "total_size": 4,
                      "tensor_count": 1, "updated": True}
    assert json.loads(index_path.read_text())["metadata"]["total_size"] == 4
    assert update_safetensors_index_total_size(checkpoint, update=False)["updated"] is False


def test_cell_metrics_rebuilds_rates_and_requires_native_cache_evidence(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    cases = [{"case_id": "case-1", "token_ids": [1, 2, 3]}]
    counters = [
        {"name": "vllm:prefix_cache_queries_total", "labels": "{engine=\"v1\"}", "value": 0},
        {"name": "vllm:prefix_cache_hits_total", "labels": "{engine=\"v1\"}", "value": 0},
        {"name": "vllm:num_preemptions_total", "labels": "{engine=\"v1\"}", "value": 0},
    ]
    manifest = {"run_status": "completed", "started_monotonic_s": 2.0,
                "finished_monotonic_s": 3.0,
                "measurement": {"engine_metrics_before": counters,
                                "engine_metrics_after": [dict(item, value=3 if "queries" in item["name"] else 0)
                                                          for item in counters]}}
    row = {"case_id": "case-1", "outcome": "completed", "prompt_tokens": 3,
           "completion_tokens": 4, "first_output_ms": 12.0, "total_ms": 40.0}
    (run / "manifest.json").write_text(json.dumps(manifest))
    (run / "requests.jsonl").write_text(json.dumps(row) + "\n")

    result = _cell_metrics(run, cases)

    assert result["requests_per_s"] == 1.0
    assert result["generated_tokens_per_s"] == 4.0
    assert result["cache"]["status"] == "confirmed_zero_hits"
    assert _cache_observation(run, 4)["status"] == "unverified"


def test_pair_change_order_always_returns_baseline_then_candidate():
    baseline, candidate = {"condition": "baseline"}, {"condition": "candidate"}

    assert _baseline_candidate(baseline, candidate) == (baseline, candidate)
    assert _baseline_candidate(candidate, baseline) == (baseline, candidate)


def test_cache_configuration_reads_token_and_state_capacity():
    measurement = {"engine_metrics_before": [{
        "name": "vllm:cache_config_info",
        "labels": '{cache_dtype="auto",kv_cache_size_tokens="123",'
                  'num_gpu_blocks="3",mamba_ssm_cache_dtype="float32",'
                  'mamba_cache_dtype="auto",kv_cache_max_concurrency="4.0"}',
        "value": 1.0,
    }]}

    assert _cache_configuration(measurement) == {
        "status": "available", "kv_cache_tokens": 123, "gpu_blocks": 3,
        "kv_cache_dtype": "auto", "mamba_cache_dtype": "auto",
        "mamba_state_dtype": "float32", "maximum_concurrency": "4.0",
    }


def test_gpu_run_summary_checks_host_temperature_and_reports_clock_masks(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    sample = {"time_monotonic_s": 1.0, "used_mib": 100.0, "total_mib": 1000.0,
              "temp_c": 60.0, "host_temp_c": 61.0, "thermal_throttle": True,
              "software_thermal_slowdown": True, "software_power_cap": True,
              "hardware_thermal_slowdown": False, "clock_event_reasons": "0x24",
              "host_clock_event_reasons": "0x24"}
    (run / "samples.jsonl").write_text(json.dumps(sample) + "\n")

    result = _gpu_run_summary(run)

    assert result["host_temperature_max_c"] == 61.0
    assert result["clock_event_reason_counts"] == {"0x24": 1}
    assert result["software_thermal_slowdown_samples"] == 1
    (run / "samples.jsonl").write_text(json.dumps(dict(sample, host_temp_c=81.0)) + "\n")
    with pytest.raises(ValueError, match="temperature"):
        _gpu_run_summary(run)
