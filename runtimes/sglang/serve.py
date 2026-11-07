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
import os
import sys
import time
from pathlib import Path
from typing import Any

import yaml


def ensure_env() -> None:
    """Select the environment compiler before the system compiler. Set engine compatibility options.

    Flow: Environment paths checked → Available compiler directory selected → Search path
    updated when required
    """
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    sp = Path(sys.prefix) / "lib" / ver / "site-packages"
    for cand in (sp / "nvidia" / "cu13" / "bin", sp / "nvidia" / "cu12" / "bin"):
        if cand.is_dir() and str(cand) not in os.environ.get("PATH", ""):
            os.environ["PATH"] = str(cand) + os.pathsep + os.environ.get("PATH", "")
            break


ensure_env()


def load_config(path: str | Path) -> dict:
    """Read required model settings and apply engine defaults.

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
    """Load the selected model through the engine library. Import device dependencies only for this operation.

    Flow: Settings supplied → Selected engine library imported → Model and device settings
    assigned → Engine created
    If engine library is absent: Raise RuntimeError
    """
    if {"speculative_config", "async_scheduling", "enable_prefix_caching"}.intersection(cfg):
        raise ValueError("speculative experiment settings are supported only by vLLM")
    if cfg.get("quantization") is not None:
        raise ValueError("compressed-tensors quantization is supported only by vLLM")
    if {"max_num_batched_tokens", "enable_chunked_prefill"}.intersection(cfg):
        raise ValueError("chunked-prefill settings are supported only by vLLM")
    if {"kv_cache_metrics", "kv_cache_metrics_sample"}.intersection(cfg):
        raise ValueError("cache metrics are supported only by vLLM")
    try:
        from sglang.srt.entrypoints.engine import Engine
    except ImportError as e:  # pragma: no cover - needs GPU runtime
        raise RuntimeError(
            "SGLang SRT is not installed. Use .venv-sglang "
            "(see runtimes/sglang/requirements.txt)."
        ) from e
    kwargs: dict[str, Any] = dict(
        model_path=cfg["model_path"],
        dtype=cfg.get("dtype", "bfloat16"),
        mem_fraction_static=cfg.get("gpu_memory_utilization", 0.85),
        context_length=cfg.get("max_model_len", 4096),
        tp_size=cfg.get("tensor_parallel_size", 1),
        trust_remote_code=True,
    )
    if cfg.get("attention_backend"):
        kwargs["attention_backend"] = cfg["attention_backend"]
    return Engine(**kwargs)


def generate(
    engine: Any,
    prompt: str,
    max_tokens: int = 128,
    temperature: float = 0.0,
) -> tuple[str, float, float, float]:
    """Run standalone inference and return text with legacy timing estimates.

    Flow: Prompt and sampling settings supplied → Engine generates output → Elapsed time read →
    Legacy timing estimates calculated → Text and estimates returned
    """
    t0 = time.perf_counter()
    out = engine.generate(
        prompt,
        sampling_params={
            "max_new_tokens": max_tokens,
            "temperature": temperature,
        },
    )
    total_ms = (time.perf_counter() - t0) * 1000.0
    text = out.get("text", "") if isinstance(out, dict) else getattr(out, "text", "")
    # SGLang meta_info carries server-side timings when available.
    ttft_ms = total_ms
    meta = out.get("meta_info", {}) if isinstance(out, dict) else {}
    if isinstance(meta, dict):
        ttft = meta.get("time_to_first_token_s") or meta.get("ttft_s")
        if ttft:
            ttft_ms = float(ttft) * 1000.0
    n_tokens = meta.get("completion_tokens", 0) if isinstance(meta, dict) else 0
    if n_tokens and n_tokens > 1:
        tpot_ms = (total_ms - ttft_ms) / (n_tokens - 1)
    else:
        tpot_ms = 0.0
    return text, ttft_ms, tpot_ms, total_ms


def main() -> None:
    """Read model settings, run standalone inference, and print the output.

    Flow: Command arguments read → Settings loaded → Model loaded → Generation runs → Output and
    legacy timing estimates printed
    On generation exit: Shut down engine
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--prompt", default="What is 2+2?")
    ap.add_argument("--max-tokens", type=int, default=128)
    args = ap.parse_args()
    cfg = load_config(args.config)
    engine = load_model(cfg)
    try:
        text, ttft, tpot, total = generate(engine, args.prompt, args.max_tokens)
        print(f"model={cfg['logical_name']} runtime=sglang")
        print(f"ttft_ms={ttft:.1f} tpot_ms={tpot:.2f} total_ms={total:.1f}")
        print(text)
    finally:
        engine.shutdown()



def build_server_command(cfg: dict, interpreter: str = sys.executable) -> list[str]:
    """Build the pinned server argument list. Check model settings before engine startup.

    Flow: Model settings checked → Selected interpreter and server arguments assigned → Engine
    capacity assigned → Eager option added when selected → Argument list returned
    """
    from runtimes.settings import check_engine_settings
    if {"speculative_config", "async_scheduling", "enable_prefix_caching"}.intersection(cfg):
        raise ValueError("speculative experiment settings are supported only by vLLM")
    if cfg.get("quantization") is not None:
        raise ValueError("compressed-tensors quantization is supported only by vLLM")
    if {"max_num_batched_tokens", "enable_chunked_prefill"}.intersection(cfg):
        raise ValueError("chunked-prefill settings are supported only by vLLM")
    if {"kv_cache_metrics", "kv_cache_metrics_sample"}.intersection(cfg):
        raise ValueError("cache metrics are supported only by vLLM")
    check_engine_settings(cfg)
    if cfg.get("runtime", "sglang") != "sglang":
        raise ValueError("engine runtime does not match SGLang launcher")
    command = [interpreter, "-m", "runtimes.sglang.server", "--model-path", cfg["model_path"],
               "--served-model-name", cfg["served_model_name"], "--host", "127.0.0.1",
               "--port", str(cfg.get("port", 8002)), "--dtype", cfg.get("dtype", "bfloat16"),
               "--mem-fraction-static", str(cfg.get("gpu_memory_utilization", 0.85)),
               "--context-length", str(cfg.get("max_model_len", 4096)),
               "--tp-size", "1", "--max-running-requests", str(cfg.get("max_num_seqs", 2)),
               "--attention-backend", cfg.get("attention_backend", "triton")]
    if cfg.get("enforce_eager", True):
        command.append("--disable-cuda-graph")
    return command


if __name__ == "__main__":
    main()
