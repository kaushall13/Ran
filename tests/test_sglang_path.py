"""SGLang path: config-driven, tags match, vLLM files untouched."""
import pathlib

from runtimes.sglang.api import build_response, route_hardcoded
from runtimes.sglang.serve import load_config as sglang_load_config


def test_sglang_config() -> None:
    cfg = sglang_load_config("runtimes/sglang/configs/qwen3.5-0.8b.yaml")
    assert cfg["logical_name"] == "qwen3.5-0.8b"
    assert cfg["runtime"] == "sglang"
    assert cfg["port"] == 8002


def test_sglang_api_tags() -> None:
    cfg = sglang_load_config("runtimes/sglang/configs/qwen3.5-0.8b.yaml")
    model, runtime = route_hardcoded(cfg)
    assert (model, runtime) == ("qwen3.5-0.8b", "sglang")
    resp = build_response("hi", "hello", cfg, {"total_ms": 1.0})
    assert resp["model"] == "qwen3.5-0.8b" and resp["runtime"] == "sglang"


def test_sglang_runtime_files_do_not_import_vllm() -> None:
    for name in ("serve.py", "client.py", "api.py"):
        src = pathlib.Path("runtimes/sglang") / name
        assert "vllm" not in src.read_text(encoding="utf-8").lower()


def test_all_three_sglang_configs_present() -> None:
    for size in ("0.8b", "2b", "4b"):
        cfg = sglang_load_config(f"runtimes/sglang/configs/qwen3.5-{size}.yaml")
        assert cfg["runtime"] == "sglang"
