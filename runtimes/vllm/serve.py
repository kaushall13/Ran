"""Load model settings and run standalone inference.

GPU means graphics processing unit. CUDA is the NVIDIA GPU programming platform.
YAML means YAML Ain't Markup Language.
The server command uses local cancellation control and explicit engine capacity.
Standalone timing values remain legacy estimates. Use Phase 2 measurements for performance claims.

Flow: Module imported → Environment prepared → Caller loads settings → Standalone model runs
or server command is built → Output returned
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def ensure_env() -> None:
    """Select the environment compiler before the system compiler. Set engine compatibility options.

    Flow: Environment compatibility option assigned → Environment compiler directory checked →
    Search path updated when required
    """
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    nvcc_dir = Path(sys.prefix) / "lib" / ver / "site-packages" / "nvidia" / "cu13" / "bin"
    if nvcc_dir.is_dir() and str(nvcc_dir) not in os.environ.get("PATH", ""):
        os.environ["PATH"] = str(nvcc_dir) + os.pathsep + os.environ.get("PATH", "")


ensure_env()


def load_config(path: str | Path) -> dict:
    """Load, validate, and apply defaults to a model YAML configuration.

    Flow: Configuration file read → Required names checked → Engine defaults assigned → Settings
    returned
    If required names are absent: Raise ValueError
    """
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    required = ("logical_name", "model_path", "served_model_name")
    missing = [k for k in required if k not in cfg]
    if missing:
        raise ValueError(f"config {path} missing keys: {missing}")
    cfg.setdefault("dtype", "bfloat16")
    cfg.setdefault("gpu_memory_utilization", 0.85)
    cfg.setdefault("max_model_len", 4096)
    cfg.setdefault("tensor_parallel_size", 1)
    return cfg


def load_model(cfg: dict) -> Any:
    """Initialize vLLM with the configured model and GPU/runtime settings.

    Flow: Settings supplied → Selected engine library imported → Model and device settings
    assigned → Engine created
    If engine library is absent: Raise RuntimeError
    """
    server_fields = ("max_num_batched_tokens", "enable_chunked_prefill",
                     "kv_cache_metrics", "kv_cache_metrics_sample", "quantization",
                     "speculative_config", "async_scheduling", "enable_prefix_caching")
    if any(key in cfg for key in server_fields):
        if {"kv_cache_metrics", "kv_cache_metrics_sample"}.intersection(cfg):
            raise ValueError("cache metric settings are supported only by the checked server launcher")
        from runtimes.settings import check_engine_settings
        checked = dict(cfg)
        checked.setdefault("runtime", "vllm")
        check_engine_settings(checked)
    try:
        from vllm import LLM
    except ImportError as e:  # pragma: no cover - needs GPU container
        raise RuntimeError(
            "vLLM is not installed on this host. Run inside WSL2/Docker "
            "(see runtimes/vllm/requirements.txt)."
        ) from e
    kwargs = dict(
        model=cfg["model_path"],
        dtype=cfg.get("dtype", "bfloat16"),
        gpu_memory_utilization=cfg.get("gpu_memory_utilization", 0.85),
        max_model_len=cfg.get("max_model_len", 4096),
        tensor_parallel_size=cfg.get("tensor_parallel_size", 1),
    )
    if cfg.get("quantization") is not None:
        kwargs["quantization"] = cfg["quantization"]
    if "max_num_batched_tokens" in cfg:
        kwargs["max_num_batched_tokens"] = cfg["max_num_batched_tokens"]
    if "enable_chunked_prefill" in cfg:
        kwargs["enable_chunked_prefill"] = cfg["enable_chunked_prefill"]
    if "speculative_config" in cfg:
        kwargs["speculative_config"] = dict(cfg["speculative_config"])
    for key in ("async_scheduling", "enable_prefix_caching"):
        if key in cfg:
            kwargs[key] = cfg[key]
    return LLM(**kwargs)


def generate(
    llm: Any,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
) -> tuple[str, float, float, float]:
    """Run standalone inference and return text with legacy timing estimates.

    Flow: Prompt and sampling settings supplied → Engine generates output → Elapsed time read →
    Legacy timing estimates calculated → Text and estimates returned
    """
    try:
        from vllm import SamplingParams
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("vLLM is not installed.") from e
    params = SamplingParams(max_tokens=max_tokens, temperature=temperature)
    t0 = time.perf_counter()
    outputs = llm.generate([prompt], params)
    total_ms = (time.perf_counter() - t0) * 1000.0
    out = outputs[0].outputs[0]
    text = out.text
    # vLLM RequestMetrics carry first-token timing when available; fall back.
    ttft_ms = total_ms
    metrics = getattr(out, "metrics", None)
    if metrics is not None and getattr(metrics, "first_token_time", None):
        ttft_ms = (metrics.first_token_time - t0) * 1000.0
    n_tokens = max(1, len(out.token_ids))
    tpot_ms = (total_ms - ttft_ms) / max(1, n_tokens - 1) if n_tokens > 1 else 0.0
    return text, ttft_ms, tpot_ms, total_ms


def main() -> None:
    """Read model settings and run standalone inference. Print output and legacy timing estimates.

    Flow: Command arguments read → Settings loaded → Model loaded → Generation runs → Output and
    legacy timing estimates printed
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompt", default="What is 2+2?")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()
    cfg = load_config(args.config)
    llm = load_model(cfg)
    text, ttft, tpot, total = generate(llm, args.prompt, args.max_tokens)
    print(f"model={cfg['logical_name']} runtime=vllm")
    print(f"ttft_ms={ttft:.1f} tpot_ms={tpot:.2f} total_ms={total:.1f}")
    print(text)



def build_server_command(cfg: dict, interpreter: str = sys.executable) -> list[str]:
    """Build the pinned server argument list. Check model settings before engine startup.

    Flow: Model settings checked → Selected interpreter and server arguments assigned → Engine
    capacity assigned → Eager option added when selected → Argument list returned
    """
    from runtimes.settings import check_engine_settings
    check_engine_settings(cfg)
    if cfg.get("runtime", "vllm") != "vllm":
        raise ValueError("engine runtime does not match vLLM launcher")
    if "attention_backend" in cfg:
        raise ValueError("attention_backend is not mapped by the vLLM launcher")
    command = [interpreter, "-m", "runtimes.vllm.server", "--model", cfg["model_path"],
               "--served-model-name", cfg["served_model_name"], "--host", "127.0.0.1",
               "--port", str(cfg.get("port", 8001)), "--dtype", cfg.get("dtype", "bfloat16"),
               "--gpu-memory-utilization", str(cfg.get("gpu_memory_utilization", 0.85)),
               "--max-model-len", str(cfg.get("max_model_len", 4096)),
               "--tensor-parallel-size", "1", "--max-num-seqs", str(cfg.get("max_num_seqs", 2))]
    if cfg.get("quantization") is not None:
        command.extend(("--quantization", cfg["quantization"]))
    if "max_num_batched_tokens" in cfg:
        command.extend(("--max-num-batched-tokens", str(cfg["max_num_batched_tokens"])))
    if "enable_chunked_prefill" in cfg:
        command.append("--enable-chunked-prefill" if cfg["enable_chunked_prefill"]
                       else "--no-enable-chunked-prefill")
    if "speculative_config" in cfg:
        command.extend(("--speculative-config", json.dumps(
            cfg["speculative_config"], separators=(",", ":"), sort_keys=True)))
    for key in ("async_scheduling", "enable_prefix_caching"):
        if key in cfg:
            option = key.replace("_", "-")
            command.append(f"--{option}" if cfg[key] else f"--no-{option}")
    if cfg.get("kv_cache_metrics") is True:
        command.extend(("--kv-cache-metrics", "--kv-cache-metrics-sample",
                        str(cfg.get("kv_cache_metrics_sample", 0.01))))
    if cfg.get("enforce_eager", True):
        command.append("--enforce-eager")
    return command


if __name__ == "__main__":
    main()
