"""Check live vLLM scheduler setting readback."""
import pytest

from runtimes.vllm.readback import (
    read_vllm_cache_metrics_settings, read_vllm_quantization_settings,
    read_vllm_scheduler_settings,
)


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
