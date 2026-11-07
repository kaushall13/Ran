"""Check live vLLM scheduler setting readback."""
import json
import pytest

from runtimes.vllm.readback import (
    read_vllm_cache_metrics_settings, read_vllm_quantization_settings,
    read_vllm_scheduler_settings, read_vllm_speculative_settings,
)

NGRAM_CONFIG = {"method": "ngram", "num_speculative_tokens": 2,
                "prompt_lookup_min": 2, "prompt_lookup_max": 4}
SPECULATIVE_CONTROLS = ["python", "--max-model-len", "4096",
                        "--no-async-scheduling", "--no-enable-prefix-caching"]


def _process(tmp_path, arguments: list[str]) -> int:
    process_id = 123
    process = tmp_path / str(process_id)
    process.mkdir()
    (process / "cmdline").write_bytes(b"\0".join(item.encode() for item in arguments) + b"\0")
    return process_id


def test_read_vllm_scheduler_settings_returns_exact_values(tmp_path):
    process_id = _process(tmp_path, [
        "python", "-m", "vllm", "--max-num-seqs", "8",
        "--max-num-batched-tokens=2048", "--enable-chunked-prefill",
    ])
    assert read_vllm_scheduler_settings(process_id, tmp_path) == {
        "max_num_seqs": 8,
        "max_num_batched_tokens": 2048,
        "enable_chunked_prefill": True,
    }


@pytest.mark.parametrize("arguments", [
    ["python", "--max-num-seqs", "8", "--max-num-batched-tokens", "2048"],
    ["python", "--max-num-seqs", "8", "--max-num-seqs", "8",
     "--max-num-batched-tokens", "2048", "--enable-chunked-prefill"],
    ["python", "--max-num-seqs", "8", "--max-num-batched-tokens", "2048",
     "--enable-chunked-prefill", "--no-enable-chunked-prefill"],
    ["python", "--max-num-seqs", "8", "--max-num-batched-tokens", "0",
     "--enable-chunked-prefill"],
])
def test_read_vllm_scheduler_settings_rejects_missing_duplicate_or_invalid_values(
    arguments, tmp_path,
):
    process_id = _process(tmp_path, arguments)
    with pytest.raises(ValueError):
        read_vllm_scheduler_settings(process_id, tmp_path)


def test_read_vllm_scheduler_settings_rejects_oversized_command_line(tmp_path):
    process_id = _process(tmp_path, ["python", "x" * 128])
    with pytest.raises(ValueError, match="size limit"):
        read_vllm_scheduler_settings(process_id, tmp_path, maximum_bytes=64)


def test_read_vllm_cache_metrics_settings_returns_exact_values(tmp_path):
    """Read one exact metrics flag pair from the owned process arguments."""
    process_id = _process(tmp_path, [
        "python", "-m", "vllm", "--kv-cache-metrics",
        "--kv-cache-metrics-sample=1.0",
    ])
    assert read_vllm_cache_metrics_settings(process_id, tmp_path) == {
        "kv_cache_metrics": True, "kv_cache_metrics_sample": 1.0,
    }


@pytest.mark.parametrize("arguments", [
    ["python", "--kv-cache-metrics-sample", "1.0"],
    ["python", "--kv-cache-metrics", "--kv-cache-metrics"],
    ["python", "--kv-cache-metrics", "--kv-cache-metrics-sample", "1.0",
     "--kv-cache-metrics-sample", "0.5"],
    ["python", "--kv-cache-metrics", "--kv-cache-metrics-sample", "0"],
    ["python", "--kv-cache-metrics", "--kv-cache-metrics-sample", "nan"],
])
def test_read_vllm_cache_metrics_settings_rejects_invalid_arguments(arguments, tmp_path):
    """Reject missing, duplicate, or invalid cache metric process flags."""
    process_id = _process(tmp_path, arguments)
    with pytest.raises(ValueError):
        read_vllm_cache_metrics_settings(process_id, tmp_path)


def test_read_vllm_quantization_settings_returns_exact_baseline_and_candidate(tmp_path):
    """Read the exact checkpoint and treatment flags from owned process arguments."""
    process_id = _process(tmp_path, ["python", "-m", "vllm", "--model=/weights/model",
                                    "--dtype", "bfloat16"])
    assert read_vllm_quantization_settings(process_id, tmp_path) == {
        "model_path": "/weights/model", "dtype": "bfloat16", "quantization": None,
    }
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()
    process_id = _process(candidate_root, ["python", "-m", "vllm", "--model", "/weights/packed",
                                    "--dtype=bfloat16", "--quantization", "compressed-tensors"])
    assert read_vllm_quantization_settings(process_id, candidate_root) == {
        "model_path": "/weights/packed", "dtype": "bfloat16",
        "quantization": "compressed-tensors",
    }


@pytest.mark.parametrize("arguments", [
    ["python", "--dtype", "bfloat16"],
    ["python", "--model", "/one", "--model", "/two", "--dtype", "bfloat16"],
    ["python", "--model", "/one", "--dtype", "bfloat16", "--quantization"],
    ["python", "--model", "/one", "--dtype", "bfloat16", "--quantization", "awq"],
])
def test_read_vllm_quantization_settings_rejects_incomplete_or_invalid_arguments(
    arguments, tmp_path,
):
    process_id = _process(tmp_path, arguments)
    with pytest.raises(ValueError):
        read_vllm_quantization_settings(process_id, tmp_path)


def test_read_vllm_quantization_settings_rejects_oversized_command_line(tmp_path):
    process_id = _process(tmp_path, ["python", "--model", "/weights/" + "x" * 128,
                                    "--dtype", "bfloat16"])
    with pytest.raises(ValueError, match="size limit"):
        read_vllm_quantization_settings(process_id, tmp_path, maximum_bytes=64)


def test_read_vllm_speculative_settings_returns_baseline_and_candidate(tmp_path):
    """Read explicit common controls and optional prompt lookup."""
    baseline_id = _process(tmp_path, SPECULATIVE_CONTROLS)
    assert read_vllm_speculative_settings(baseline_id, tmp_path) == {
        "speculative_config": None, "async_scheduling": False,
        "enable_prefix_caching": False,
    }
    candidate_root = tmp_path / "candidate"
    candidate_root.mkdir()
    candidate_id = _process(candidate_root, SPECULATIVE_CONTROLS + [
        "--speculative-config", json.dumps(NGRAM_CONFIG),
    ])
    assert read_vllm_speculative_settings(candidate_id, candidate_root) == {
        "speculative_config": {"method": "ngram", "num_speculative_tokens": 2,
                               "prompt_lookup_min": 2, "prompt_lookup_max": 4},
        "async_scheduling": False, "enable_prefix_caching": False,
    }


@pytest.mark.parametrize("flag", ["--speculative-config=", "--speculative_config=", "-sc="])
def test_read_vllm_speculative_settings_recognizes_native_json_aliases(flag, tmp_path):
    """Recognize native aliases so speculation cannot appear as an absent field."""
    process_id = _process(tmp_path, SPECULATIVE_CONTROLS + [flag + json.dumps(NGRAM_CONFIG)])
    assert read_vllm_speculative_settings(process_id, tmp_path)["speculative_config"] == {
        "method": "ngram", "num_speculative_tokens": 2,
        "prompt_lookup_min": 2, "prompt_lookup_max": 4,
    }


def test_read_vllm_speculative_settings_accepts_enabled_controls_without_speculation(tmp_path):
    """Read positive native toggles when the baseline has no draft mapping."""
    process_id = _process(tmp_path, ["python", "--async-scheduling", "--enable-prefix-caching"])
    assert read_vllm_speculative_settings(process_id, tmp_path) == {
        "speculative_config": None, "async_scheduling": True,
        "enable_prefix_caching": True,
    }


@pytest.mark.parametrize("arguments", [
    ["python", "--no-async-scheduling"],
    SPECULATIVE_CONTROLS + ["--no-async-scheduling"],
    SPECULATIVE_CONTROLS + ["--async_scheduling"],
    SPECULATIVE_CONTROLS + ["--enable-prefix-caching"],
    SPECULATIVE_CONTROLS + ["--no-enable-prefix-caching=false"],
    SPECULATIVE_CONTROLS + ["--no-enable-prefix-caching", "false"],
    SPECULATIVE_CONTROLS + ["--speculative-config"],
    SPECULATIVE_CONTROLS + ["--speculative-config="],
    SPECULATIVE_CONTROLS + ["--speculative-config", "{"],
    SPECULATIVE_CONTROLS + ["--speculative-config", "null"],
    SPECULATIVE_CONTROLS + ["--speculative-config", "[]"],
    SPECULATIVE_CONTROLS + ["--speculative-config", json.dumps(NGRAM_CONFIG),
                            "-sc", json.dumps(NGRAM_CONFIG)],
    SPECULATIVE_CONTROLS + ["--speculative-config.method", "ngram"],
    SPECULATIVE_CONTROLS + ["--speculative-c", json.dumps(NGRAM_CONFIG)],
    SPECULATIVE_CONTROLS + ["--speculative_c=" + json.dumps(NGRAM_CONFIG)],
    SPECULATIVE_CONTROLS + ["--spec-method", "ngram"],
    SPECULATIVE_CONTROLS + ["--spec-model", "/unapproved/draft"],
    SPECULATIVE_CONTROLS + ["--spec-tokens", "2"],
    SPECULATIVE_CONTROLS + ["--config", "engine.yaml"],
    SPECULATIVE_CONTROLS + ["--config=engine.yaml"],
    SPECULATIVE_CONTROLS + ["--speculative-config.method", "ngram"],
    SPECULATIVE_CONTROLS + ["--speculative-config", '{"method":"ngram","method":"ngram"}'],
    SPECULATIVE_CONTROLS + ["--speculative-config", json.dumps(dict(NGRAM_CONFIG, prompt_lookup_min=True))],
    SPECULATIVE_CONTROLS + ["--speculative-config", json.dumps(dict(NGRAM_CONFIG, prompt_lookup_min=5))],
    SPECULATIVE_CONTROLS + ["--speculative-config", json.dumps(dict(NGRAM_CONFIG, num_speculative_tokens=4097))],
    ["python", "--max-model-len", "3", "--no-async-scheduling", "--no-enable-prefix-caching",
     "--speculative-config", json.dumps(NGRAM_CONFIG)],
    ["python", "--async-scheduling", "--no-enable-prefix-caching",
     "--speculative-config", json.dumps(NGRAM_CONFIG)],
    SPECULATIVE_CONTROLS + ["--max-model-len", "4096"],
])
def test_read_vllm_speculative_settings_rejects_ambiguous_or_invalid_arguments(arguments, tmp_path):
    """Reject incomplete controls, duplicate settings, invalid JSON, and invalid drafts."""
    process_id = _process(tmp_path, arguments)
    with pytest.raises(ValueError):
        read_vllm_speculative_settings(process_id, tmp_path)


def test_read_vllm_speculative_settings_rejects_oversized_command_line(tmp_path):
    """Reject an owned command line that exceeds the configured bound."""
    process_id = _process(tmp_path, SPECULATIVE_CONTROLS + ["x" * 128])
    with pytest.raises(ValueError, match="size limit"):
        read_vllm_speculative_settings(process_id, tmp_path, maximum_bytes=64)
