"""Estimate the current hybrid model's weights and request state without device imports.

KV cache means stored attention keys and values. GPU means graphics processing unit.
Use checked tensor headers for weights. Estimate full-attention cache and linear state separately.
State estimates exclude cache blocks, padding, workspaces, graph buffers, and speculative state.
Flow: Read model configuration and headers → Check layer types → Estimate separate allocations → Compare measured limits
"""
from __future__ import annotations

import json
import math
from pathlib import Path

from telemetry.environment import read_safetensors_headers

_FLOAT_BYTES = {"float16": 2, "bfloat16": 2, "float32": 4, "float64": 8}


def _positive_integer(value: int, name: str) -> int:
    """Reject noninteger or nonpositive model dimensions and counts.

    Flow: Value received → Check integer type and positive range → Return value or raise ValueError
    """
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return value


def read_model_spec(model_path: str | Path) -> dict:
    """Read the supported Qwen3.5 text architecture and checked weight headers.

    Flow: Read configuration → Select text configuration → Check explicit layers and dimensions → Read headers → Return spec
    If architecture or layer data is unsupported: Raise ValueError
    """
    root = Path(model_path).resolve()
    config = json.loads((root / "config.json").read_text())
    if not isinstance(config, dict) or config.get("model_type") not in ("qwen3_5", "qwen3_5_text"):
        raise ValueError("capacity estimates support only Qwen3.5 text architecture")
    text = config.get("text_config", config)
    if not isinstance(text, dict) or text.get("model_type") != "qwen3_5_text":
        raise ValueError("unsupported text architecture")
    layers = text.get("layer_types")
    count = _positive_integer(text.get("num_hidden_layers"), "num_hidden_layers")
    if (not isinstance(layers, list) or len(layers) != count
            or any(layer not in ("full_attention", "linear_attention") for layer in layers)):
        raise ValueError("layer_types must explicitly describe every supported text layer")
    fields = ("num_key_value_heads", "num_attention_heads", "head_dim")
    if "linear_attention" in layers:
        fields += ("linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
                   "linear_value_head_dim", "linear_conv_kernel_dim")
    for field in fields:
        _positive_integer(text.get(field), field)
    if text["num_attention_heads"] % text["num_key_value_heads"]:
        raise ValueError("attention heads must divide into key/value head groups")
    if "linear_attention" in layers and text["linear_num_value_heads"] % text["linear_num_key_heads"]:
        raise ValueError("linear value heads must divide into key head groups")
    if text.get("dtype", text.get("torch_dtype")) not in _FLOAT_BYTES:
        raise ValueError("unsupported model state dtype")
    if "linear_attention" in layers and text.get("mamba_ssm_dtype") not in _FLOAT_BYTES:
        raise ValueError("missing or unsupported recurrent state dtype")
    return {"model_path": str(root), "config": config, "text_config": text,
            "layer_types": list(layers), "full_attention_layers": layers.count("full_attention"),
            "linear_attention_layers": layers.count("linear_attention"),
            "weights": read_safetensors_headers(root)}


def estimate_weights(spec: dict) -> dict:
    """Return tensor storage bytes from checked headers. Include all saved model components.

    Flow: Read tensor metadata → Group text, vision, and other weights → Return bytes and measurement method
    """
    weights = spec["weights"]
    components = {"text": 0, "vision": 0, "other": 0}
    for name, tensor in weights["tensors"].items():
        group = "text" if "language_model" in name else "vision" if "visual" in name else "other"
        components[group] += tensor["bytes"]
    return {"bytes": weights["total_bytes"], "method": "checked_safetensors_tensor_headers",
            "component_bytes": components if weights["total_bytes"] is not None else None,
            "dtype_elements": weights["dtype_elements"], "runtime_allocation_included": False}


def estimate_attention_kv(spec: dict, context_tokens: int, sequences: int = 1,
                          dtype_bytes: int = 2) -> dict:
    """Estimate full-attention cache bytes for a context and sequence count.

    Flow: Check context, count, and dtype → Calculate key and value bytes per layer → Multiply full layers → Return estimate
    """
    context_tokens = _positive_integer(context_tokens, "context_tokens")
    sequences = _positive_integer(sequences, "sequences")
    dtype_bytes = _positive_integer(dtype_bytes, "dtype_bytes")
    text = spec["text_config"]
    per_layer = 2 * context_tokens * sequences * text["num_key_value_heads"] * text["head_dim"] * dtype_bytes
    layers = spec["full_attention_layers"]
    return {"bytes": per_layer * layers, "bytes_per_full_attention_layer": per_layer,
            "full_attention_layers": layers, "context_tokens": context_tokens,
            "sequences": sequences, "dtype_bytes": dtype_bytes,
            "method": "unblocked_full_attention_kv_lower_bound"}


def estimate_linear_state(spec: dict, sequences: int = 1, state_dtype_bytes: int = 4) -> dict:
    """Estimate recurrent state and minimum convolution history separately.

    Convolution history uses the model dtype and kernel length minus one.
    This matches the installed vLLM state shape without speculative tokens.
    Flow: Check count and precision → Calculate recurrent matrix and convolution history → Multiply linear layers → Return estimate
    """
    sequences = _positive_integer(sequences, "sequences")
    state_dtype_bytes = _positive_integer(state_dtype_bytes, "state_dtype_bytes")
    text = spec["text_config"]
    layers = spec["linear_attention_layers"]
    conv_dtype_bytes = _FLOAT_BYTES[text.get("dtype", text.get("torch_dtype"))]
    recurrent = conv = 0
    if layers:
        recurrent = (text["linear_num_value_heads"] * text["linear_value_head_dim"]
                     * text["linear_key_head_dim"] * state_dtype_bytes)
        channels = (2 * text["linear_num_key_heads"] * text["linear_key_head_dim"]
                    + text["linear_num_value_heads"] * text["linear_value_head_dim"])
        conv = channels * (text["linear_conv_kernel_dim"] - 1) * conv_dtype_bytes
    multiplier = layers * sequences
    return {"bytes": (recurrent + conv) * multiplier, "recurrent_bytes": recurrent * multiplier,
            "conv_bytes": conv * multiplier, "bytes_per_linear_layer_per_sequence": recurrent + conv,
            "linear_attention_layers": layers, "sequences": sequences,
            "state_dtype_bytes": state_dtype_bytes, "conv_dtype_bytes": conv_dtype_bytes,
            "configured_state_dtype": text.get("mamba_ssm_dtype"),
            "method": "vllm_non_speculative_linear_state_lower_bound"}


def lower_bound_ms(bytes_moved: float, flops: float, bandwidth_gbps: float,
                    compute_tflops: float) -> float:
    """Return the larger compute or memory lower bound in milliseconds.

    Bandwidth uses decimal gigabytes per second. Compute uses decimal tera operations per second.
    Flow: Check work and rates → Calculate memory and compute times → Return larger bound
    """
    values = (bytes_moved, flops, bandwidth_gbps, compute_tflops)
    if any(type(value) not in (int, float) or not math.isfinite(value) for value in values):
        raise ValueError("roofline inputs must be finite numbers")
    if bytes_moved < 0 or flops < 0 or bandwidth_gbps <= 0 or compute_tflops <= 0:
        raise ValueError("work must be nonnegative and rates must be positive")
    return max(bytes_moved / (bandwidth_gbps * 1e9), flops / (compute_tflops * 1e12)) * 1000
