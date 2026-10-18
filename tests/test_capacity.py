"""Check hybrid memory estimates with explicit dimensions and tensor headers.

Flow: Build small model fixture → Read checked spec → Calculate allocations → Compare exact expected bytes
"""
import json
import math
import struct

import pytest

from benchmark.capacity import (estimate_attention_kv, estimate_linear_state, estimate_weights,
                                lower_bound_ms, read_model_spec)


@pytest.fixture
def model_dir(tmp_path):
    """Create real model dimensions with a small, valid tensor payload.

    Flow: Write hybrid configuration → Write tensor header and payload → Write index → Return directory
    """
    text = {"model_type": "qwen3_5_text", "num_hidden_layers": 24,
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "num_key_value_heads": 2, "num_attention_heads": 8, "head_dim": 256,
            "linear_num_key_heads": 16, "linear_num_value_heads": 16,
            "linear_key_head_dim": 128, "linear_value_head_dim": 128,
            "linear_conv_kernel_dim": 4, "dtype": "bfloat16", "mamba_ssm_dtype": "float32"}
    text["layer_types"] *= 6
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": text}))
    header = {"model.language_model.weight": {"dtype": "BF16", "shape": [2, 3], "data_offsets": [0, 12]},
              "model.visual.weight": {"dtype": "F32", "shape": [], "data_offsets": [12, 16]}}
    encoded = json.dumps(header).encode()
    name = "model.safetensors"
    (tmp_path / name).write_bytes(struct.pack("<Q", len(encoded)) + encoded + bytes(16))
    index = {"metadata": {"total_size": 16}, "weight_map": {key: name for key in header}}
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    return tmp_path


def test_hybrid_cache_and_state_dimensions(model_dir):
    """Check the full-attention cache and two linear-state precision cases.

    Flow: Read spec → Estimate cache and state → Compare exact bytes and precision scaling
    """
    spec = read_model_spec(model_dir)
    assert spec["full_attention_layers"] == 6
    assert spec["linear_attention_layers"] == 18
    kv = estimate_attention_kv(spec, 4096)
    assert kv["bytes"] == 50_331_648
    assert estimate_attention_kv(spec, 4096, sequences=2, dtype_bytes=1)["bytes"] == kv["bytes"]
    state = estimate_linear_state(spec)
    assert state["recurrent_bytes"] == 18_874_368
    assert state["conv_bytes"] == 663_552
    assert state["bytes"] == 19_537_920
    smaller = estimate_linear_state(spec, state_dtype_bytes=2)
    assert smaller["recurrent_bytes"] == state["recurrent_bytes"] // 2
    assert smaller["conv_bytes"] == state["conv_bytes"]
    assert estimate_linear_state(spec, sequences=2)["bytes"] == state["bytes"] * 2


def test_weights_use_real_tensor_dtypes(model_dir):
    """Check storage bytes without assuming one weight dtype.

    Flow: Read mixed dtype headers → Estimate weights → Check tensor bytes and component split
    """
    weights = estimate_weights(read_model_spec(model_dir))
    assert weights["bytes"] == 16
    assert weights["component_bytes"] == {"text": 12, "vision": 4, "other": 0}
    assert weights["dtype_elements"] == {"BF16": 6, "F32": 1}
    assert not weights["runtime_allocation_included"]


@pytest.mark.parametrize("field,value", [("model_type", "llama"), ("layer_types", ["full_attention"]),
                                          ("linear_key_head_dim", 0), ("num_key_value_heads", 3),
                                          ("dtype", "unknown"), ("mamba_ssm_dtype", None)])
def test_unsupported_or_inconsistent_text_config(model_dir, field, value):
    """Reject unsupported architecture, layers, dimensions, and precision.

    Flow: Change one model field → Read spec → Require ValueError
    """
    path = model_dir / "config.json"
    config = json.loads(path.read_text())
    config["text_config"][field] = value
    path.write_text(json.dumps(config))
    with pytest.raises(ValueError):
        read_model_spec(model_dir)


def test_absent_weights_remain_unknown(model_dir):
    """Keep missing tensor storage as unknown instead of zero.

    Flow: Remove tensor files and index → Read spec → Require unknown weight bytes
    """
    (model_dir / "model.safetensors").unlink()
    (model_dir / "model.safetensors.index.json").unlink()
    assert estimate_weights(read_model_spec(model_dir))["bytes"] is None


@pytest.mark.parametrize("arguments", [(0, 1, 1, 1), (1, 0, 1, 1), (1, 1, 0, 1),
                                       (math.nan, 1, 1, 1), (-1, 1, 1, 1), (True, 1, 1, 1)])
def test_capacity_input_checks(model_dir, arguments):
    """Reject invalid counts and invalid roofline work or rates.

    Flow: Read spec → Apply invalid count → Require rejection → Check invalid roofline inputs
    """
    with pytest.raises(ValueError):
        estimate_attention_kv(read_model_spec(model_dir), 0)
    if arguments in ((0, 1, 1, 1), (1, 0, 1, 1)):
        assert lower_bound_ms(*arguments) >= 0
    else:
        with pytest.raises(ValueError):
            lower_bound_ms(*arguments)


def test_roofline_uses_maximum_of_two_limits():
    """Check decimal rate units and the larger physical lower bound.

    Flow: Set known transfer and compute work → Calculate bound → Compare milliseconds
    """
    assert lower_bound_ms(1e9, 1e12, 100, 10) == pytest.approx(100)
    assert lower_bound_ms(1e9, 1e12, 10, 100) == pytest.approx(100)
    assert lower_bound_ms(0, 0, 1, 1) == 0
