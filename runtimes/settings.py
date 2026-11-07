"""Check engine settings without importing a device library.

GPU means graphics processing unit.
CPU means central processing unit.
Require one GPU. Resolve model paths from the repository root before server startup.

Flow: Engine mapping received → Check model labels and limits → Require one device → Check
precision → Resolve model path
"""
import importlib
import math
import subprocess
import sys
from pathlib import Path

ENGINE_VERSIONS = {"vllm": "0.30.0", "sglang": "0.5.21"}
ENGINE_SETTING_KEYS = {
    "runtime", "logical_name", "model_path", "served_model_name", "dtype",
    "gpu_memory_utilization", "max_model_len", "tensor_parallel_size", "port",
    "max_num_seqs", "max_prompt_tokens", "enforce_eager", "attention_backend",
    "max_num_batched_tokens", "enable_chunked_prefill", "kv_cache_metrics",
    "kv_cache_metrics_sample", "quantization",
    "speculative_config", "async_scheduling", "enable_prefix_caching",
}


def check_speculative_settings(cfg: dict) -> None:
    """Check the optional CPU prompt-lookup fields and common controls.

    Flow: Settings supplied → Check backend and boolean controls → Check exact draft mapping →
    Reject unsupported methods, bounds, or scheduling
    """
    fields = {"speculative_config", "async_scheduling", "enable_prefix_caching"}
    if cfg.get("runtime") == "sglang" and fields.intersection(cfg):
        raise ValueError("speculative experiment settings are supported only by vLLM")
    for key in ("async_scheduling", "enable_prefix_caching"):
        if key in cfg and type(cfg[key]) is not bool:
            raise ValueError(f"{key} must be a boolean")
    if "speculative_config" not in cfg:
        return
    speculative = cfg["speculative_config"]
    required = {"method", "num_speculative_tokens", "prompt_lookup_min", "prompt_lookup_max"}
    if not isinstance(speculative, dict) or set(speculative) != required:
        raise ValueError("speculative_config must contain exactly the checked ngram fields")
    if speculative["method"] != "ngram":
        raise ValueError("speculative_config method must be ngram")
    context = cfg.get("max_model_len", 4096)
    if type(context) is not int or context <= 0:
        raise ValueError("invalid engine setting: max_model_len")
    for key in ("num_speculative_tokens", "prompt_lookup_min", "prompt_lookup_max"):
        value = speculative[key]
        if type(value) is not int or not 1 <= value <= context:
            raise ValueError(f"speculative_config {key} must be a positive integer within the model context")
    if speculative["prompt_lookup_min"] > speculative["prompt_lookup_max"]:
        raise ValueError("speculative_config lookup bounds are reversed")
    if cfg.get("async_scheduling") is True:
        raise ValueError("CPU ngram speculation does not support asynchronous scheduling")


def check_engine_settings(cfg: dict) -> None:
    """Reject invalid model names, ports, memory fractions, and engine capacity values.

    Flow: Settings received → Check required text → Check port and capacities → Check device
    count and memory fraction → Check precision → Resolve model path
    If settings fail: Raise ValueError
    """
    unknown = set(cfg) - ENGINE_SETTING_KEYS
    if unknown:
        raise ValueError(f"unsupported engine setting: {sorted(unknown)[0]}")
    for key in ("logical_name", "model_path", "served_model_name"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            raise ValueError(f"{key} must contain text")
    for key, default in (("port", 8001), ("max_model_len", 4096), ("max_num_seqs", 2)):
        value = cfg.get(key, default)
        if type(value) is not int or value <= 0 or (key == "port" and value > 65535):
            raise ValueError(f"invalid engine setting: {key}")
    check_speculative_settings(cfg)
    if cfg.get("runtime") == "sglang" and {
        "max_num_batched_tokens", "enable_chunked_prefill"
    }.intersection(cfg):
        raise ValueError("chunked-prefill settings are supported only by vLLM")
    if cfg.get("runtime") == "sglang" and {
        "kv_cache_metrics", "kv_cache_metrics_sample"
    }.intersection(cfg):
        raise ValueError("cache metrics are supported only by vLLM")
    if "max_num_batched_tokens" in cfg:
        budget = cfg["max_num_batched_tokens"]
        if type(budget) is not int or budget < cfg.get("max_num_seqs", 2):
            raise ValueError("max_num_batched_tokens must be an integer at least max_num_seqs")
    if "enable_chunked_prefill" in cfg and type(cfg["enable_chunked_prefill"]) is not bool:
        raise ValueError("enable_chunked_prefill must be a boolean")
    if "kv_cache_metrics" in cfg and type(cfg["kv_cache_metrics"]) is not bool:
        raise ValueError("kv_cache_metrics must be a boolean")
    if "kv_cache_metrics_sample" in cfg:
        sample = cfg["kv_cache_metrics_sample"]
        if (cfg.get("kv_cache_metrics") is not True
                or type(sample) not in (int, float) or not math.isfinite(sample)
                or not 0 < sample <= 1):
            raise ValueError("kv_cache_metrics_sample requires enabled metrics and must be in (0, 1]")
    max_prompt_tokens = cfg.get("max_prompt_tokens")
    if (max_prompt_tokens is not None
            and (type(max_prompt_tokens) is not int or not 1 <= max_prompt_tokens <= cfg.get("max_model_len", 4096))):
        raise ValueError("max_prompt_tokens must be within the model context")
    if type(cfg.get("tensor_parallel_size", 1)) is not int or cfg.get("tensor_parallel_size", 1) != 1:
        raise ValueError("this service requires one GPU")
    fraction = cfg.get("gpu_memory_utilization", 0.85)
    if (type(fraction) not in (int, float) or not math.isfinite(fraction)
            or not 0 < fraction < 1):
        raise ValueError("gpu_memory_utilization must be between zero and one")
    if cfg.get("dtype", "bfloat16") not in ("bfloat16", "float16", "auto"):
        raise ValueError("unsupported dtype")
    if cfg.get("quantization") not in (None, "compressed-tensors"):
        raise ValueError("unsupported vLLM quantization format")
    if cfg.get("runtime") == "sglang" and cfg.get("quantization") is not None:
        raise ValueError("compressed-tensors quantization is supported only by vLLM")
    if "enforce_eager" in cfg and type(cfg["enforce_eager"]) is not bool:
        raise ValueError("enforce_eager must be a boolean")
    if "attention_backend" in cfg and (not isinstance(cfg["attention_backend"], str)
                                        or not cfg["attention_backend"].strip()):
        raise ValueError("attention_backend must contain text")
    cfg["model_path"] = str(Path(__file__).resolve().parents[1] / cfg["model_path"])


def build_launch_spec(runtime: str, cfg: dict, interpreter: str | Path | None = None) -> dict:
    """Check the pinned engine version and return its exact local launch command.

    Flow: Runtime and settings supplied → Check configuration → Probe selected interpreter →
    Build command with the existing runtime mapping → Return evidence
    If version or settings are unsupported: Raise ValueError
    """
    if runtime not in ENGINE_VERSIONS:
        raise ValueError("unsupported engine runtime")
    checked = dict(cfg)
    checked.setdefault("runtime", runtime)
    checked.setdefault("quantization", None)
    if checked["runtime"] != runtime:
        raise ValueError("runtime setting does not match selected engine")
    check_engine_settings(checked)
    if "speculative_config" in checked:
        checked["speculative_config"] = dict(checked["speculative_config"])
    selected = str(interpreter or sys.executable)
    probe = subprocess.run(
        [selected, "-I", "-c", "from importlib.metadata import version; import sys; print(version(sys.argv[1]))", runtime],
        capture_output=True, text=True, timeout=10, check=True,
    )
    version = probe.stdout.strip()
    if version != ENGINE_VERSIONS[runtime]:
        raise ValueError(f"unsupported {runtime} version: {version}")
    module = importlib.import_module(f"runtimes.{runtime}.serve")
    command = module.build_server_command(checked, selected)
    return {"runtime": runtime, "engine_version": version, "interpreter": selected,
            "settings": {key: checked[key] for key in
                         ("logical_name", "model_path", "served_model_name", "dtype",
                          "quantization", "max_model_len",
                          "max_num_seqs", "gpu_memory_utilization", "enforce_eager",
                          "max_num_batched_tokens", "enable_chunked_prefill",
                          "kv_cache_metrics", "kv_cache_metrics_sample", "speculative_config",
                          "async_scheduling", "enable_prefix_caching")
                         if key in checked},
            "command": command}
