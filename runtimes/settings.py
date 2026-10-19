"""Check engine settings without importing a device library.

GPU means graphics processing unit.
Require one GPU. Resolve model paths from the repository root before server startup.

Flow: Engine mapping received → Check model labels and limits → Require one device → Check
precision → Resolve model path
"""
import math
from pathlib import Path


def check_engine_settings(cfg: dict) -> None:
    """Reject invalid model names, ports, memory fractions, and engine capacity values.

    Flow: Settings received → Check required text → Check port and capacities → Check device
    count and memory fraction → Check precision → Resolve model path
    If settings fail: Raise ValueError
    """
    for key in ("logical_name", "model_path", "served_model_name"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"{key} must contain text")
    for key, default in (("port", 8001), ("max_model_len", 4096), ("max_num_seqs", 2)):
        value = cfg.get(key, default)
        if type(value) is not int or value <= 0 or (key == "port" and value > 65535):
            raise ValueError(f"invalid engine setting: {key}")
    max_prompt_tokens = cfg.get("max_prompt_tokens")
    if (max_prompt_tokens is not None
            and (type(max_prompt_tokens) is not int or not 1 <= max_prompt_tokens <= cfg.get("max_model_len", 4096))):
        raise ValueError("max_prompt_tokens must be within the model context")
    if cfg.get("tensor_parallel_size", 1) != 1:
        raise ValueError("this service requires one GPU")
    fraction = cfg.get("gpu_memory_utilization", 0.85)
    if not math.isfinite(fraction) or not 0 < fraction < 1:
        raise ValueError("gpu_memory_utilization must be between zero and one")
    if cfg.get("dtype", "bfloat16") not in ("bfloat16", "float16", "auto"):
        raise ValueError("unsupported dtype")
    cfg["model_path"] = str(Path(__file__).resolve().parents[1] / cfg["model_path"])
