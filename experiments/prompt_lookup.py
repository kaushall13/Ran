"""Run the checked Idea 12 prompt-lookup study.

CPU means central processing unit. GPU means graphics processing unit.
JSON means JavaScript Object Notation. YAML means YAML Ain't Markup Language.
SHA256 means Secure Hash Algorithm with a 256-bit result.
NVTX means NVIDIA Tools Extension.
Flow: Check recipe → Freeze model, cases, and settings → Check support → Screen draft lengths → Collect paired legs → Rebuild report
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import hashlib
import httpx
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import uuid

import yaml

from benchmark.controlled_comparison import _campaign_lock
from benchmark.runner import BenchmarkClient, engine_metrics, load_experiment_config, run_experiment
from benchmark.stress_suite import (
    _wait_ready, load_stress_config, preflight,
    start_services, stop_recorded_process_groups, stop_services,
)
from experiments.compiled_execution import _cache_environment, _host_conditions
from inference.config import ROOT, load_service_config
from runtimes.settings import build_launch_spec
from runtimes.vllm.readback import read_vllm_speculative_settings
from telemetry.environment import capture_environment, capture_model_revision, capture_power_state
from telemetry.gpu import sample_during_run, sample_gpu, thermal_throttle_permitted

PHASE2 = ROOT / "Ideas" / "phase2"
ARTIFACT_ROOT = PHASE2 / "artifacts"
RECIPE_PATH = PHASE2 / "configs" / "idea-12-prompt-lookup.yaml"
REPORT_PATH = ROOT / "Ideas" / "Metric" / "idea-12-prompt-lookup-report.md"
MODEL_CONFIG = ROOT / "runtimes" / "vllm" / "configs" / "qwen3.5-0.8b.yaml"
MODEL_PATH = ROOT / "models" / "qwen" / "qwen3.5-0.8b"
ENGINE_PYTHON = ROOT / ".venv" / "bin" / "python"
MAX_RECIPE_BYTES = 1024 * 1024
MAX_JSON_BYTES = 16 * 1024 * 1024
MAX_TEMPERATURE_C = 80.0
MAX_MEMORY_FRACTION = 0.92
METRIC_NAMES = {
    "draft_rounds": "vllm:spec_decode_num_drafts_total",
    "draft_tokens": "vllm:spec_decode_num_draft_tokens_total",
    "accepted_tokens": "vllm:spec_decode_num_accepted_tokens_total",
    "accepted_positions": "vllm:spec_decode_num_accepted_tokens_per_pos_total",
}
CONDITION_ORDER = ["A", "A", "A", "B", "B", "A", "A", "B"]
SOURCE_FILES = (
    "experiments/prompt_lookup.py", "experiments/compiled_execution.py",
    "experiments/profile_request.py", "benchmark/controlled_comparison.py",
    "benchmark/runner.py", "benchmark/loadgen.py", "benchmark/metrics.py",
    "benchmark/stress_suite.py", "benchmark/workloads.py", "runtimes/settings.py",
    "runtimes/vllm/serve.py", "runtimes/vllm/server.py", "runtimes/vllm/api.py",
    "runtimes/vllm/readback.py", "inference/api.py", "inference/cancellation.py",
    "inference/client.py", "inference/concurrency.py", "inference/config.py",
    "inference/intake.py", "inference/recovery.py", "inference/request.py",
    "inference/streaming.py", "inference/timeout.py",
    "telemetry/environment.py", "telemetry/gpu.py", "telemetry/memory.py",
    "telemetry/metrics.py",
)
ENGINE_SOURCE_FILES = (
    "vllm/engine/arg_utils.py", "vllm/utils/argparse_utils.py",
    "vllm/entrypoints/launchers/cli_args.py",
    "vllm/config/speculative.py", "vllm/config/vllm.py", "vllm/config/cache.py",
    "vllm/v1/spec_decode/ngram_proposer.py", "vllm/v1/spec_decode/metrics.py",
    "vllm/v1/sample/rejection_sampler.py",
    "vllm/v1/worker/gpu_model_runner.py", "vllm/model_executor/models/qwen3_5.py",
    "vllm/model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py",
    "vllm/v1/attention/backends/gdn_attn.py",
    "vllm/v1/worker/gpu/model_states/mamba_hybrid.py",
    "vllm/entrypoints/openai/completion/protocol.py",
)
COPY_PARAGRAPH = (
    "The observatory logs a copper bell, a blue lantern, and a quiet river at noon. "
    "Each entry names its place, weather, keeper, and measured hour."
)
PADDING_PARAGRAPH = "The index records a place, a date, and a keeper. "
COPY_TASK = "Repeat the final paragraph exactly, with no introduction.\n"
EDIT_TASK = "Correct only the marked word, then repeat the paragraph.\n"
ORDINARY_TASKS = (
    "Explain why a river changes speed around a bend in two clear sentences.",
    "Describe how a lighthouse helps a ship during fog in two clear sentences.",
    "Explain why engineers measure a bridge before changing its design.",
    "Describe how a greenhouse controls heat and moisture for plants.",
)
_NSYS_RANGE = "idea12_capture"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _has_symlink_component(path: Path, root: Path) -> bool:
    """Check one repository path without following symbolic links.

    Flow: Declared path and root supplied → Walk each path component → Return whether one is a symlink
    """
    try:
        parts = path.relative_to(root).parts
    except ValueError:
        return True
    current = root
    if current.is_symlink():
        return True
    for part in parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _read_json(path: Path, maximum_bytes: int = MAX_JSON_BYTES) -> dict:
    raw = path.read_bytes()
    if len(raw) > maximum_bytes:
        raise ValueError(f"JSON file exceeds its size limit: {path}")
    value = json.loads(raw)
    if not isinstance(value, dict):
        raise ValueError(f"JSON file must contain a mapping: {path}")
    return value


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                value = json.loads(line)
                if not isinstance(value, dict):
                    raise ValueError(f"JSONL row must contain a mapping: {path}")
                rows.append(value)
    return rows


def load_prompt_lookup_config(path: str | Path = RECIPE_PATH) -> dict:
    """Check the fixed Idea 12 recipe and its source paths.

    Flow: Resolve recipe → Read bounded YAML → Check exact fields and fixed study controls → Return inputs
    If a field or path fails: Raise ValueError
    """
    raw_source = Path(path)
    raw_source = raw_source if raw_source.is_absolute() else ROOT / raw_source
    source = raw_source.resolve()
    if (not _inside(source, ROOT.resolve())
            or _has_symlink_component(Path(os.path.abspath(raw_source)), ROOT.resolve())
            or not source.is_file()):
        raise ValueError("recipe must be an existing repository file")
    raw = source.read_bytes()
    if len(raw) > MAX_RECIPE_BYTES:
        raise ValueError("recipe exceeds one mebibyte")
    config = yaml.safe_load(raw)
    required = {
        "version", "service_source", "model_source", "engine_port", "gateway_port", "seed",
        "prompt_tokens", "output_tokens", "screen_lengths", "screen_cases_per_workload",
        "screen_warmup_per_workload", "pair_order", "warmup_waves", "request_timeout_s",
        "cell_timeout_s", "startup_timeout_s", "max_temperature_c", "max_gpu_memory_fraction",
        "engine_controls", "lookup", "service_controls",
    }
    optional = {"engine_version", "engine_python", "token_parity_policy"}
    if (not isinstance(config, dict) or not required <= set(config)
            or set(config) - required - optional
            or type(config.get("version")) is not int or config["version"] != 1):
        raise ValueError("recipe fields do not match the Idea 12 schema")
    config.setdefault("engine_version", "0.30.0")
    config.setdefault("engine_python", ".venv/bin/python")
    config.setdefault("token_parity_policy", "strict")
    if config["token_parity_policy"] not in ("strict", "exploratory_measure_only"):
        raise ValueError("token_parity_policy must be strict or exploratory_measure_only")
    if (not isinstance(config["engine_version"], str)
            or config["engine_version"] not in ("0.30.0", "0.32.0")):
        raise ValueError("Idea 12 requires a checked vLLM engine version")
    engine_python = config["engine_python"]
    engine_relative = Path(engine_python) if isinstance(engine_python, str) else Path()
    if (not isinstance(engine_python, str) or engine_relative.is_absolute()
            or len(engine_relative.parts) != 3 or not engine_relative.parts[0].startswith(".venv")
            or engine_relative.parts[1] != "bin" or engine_relative.parts[2] != "python"
            or ".." in engine_relative.parts):
        raise ValueError("engine_python must name a repository engine environment")
    selected_engine_python = ROOT / engine_relative
    if not selected_engine_python.is_file() or not os.access(selected_engine_python, os.X_OK):
        raise ValueError("engine_python must name an executable interpreter")
    config["engine_python"] = str(selected_engine_python.absolute())
    fixed = {
        "seed": 42, "prompt_tokens": 1024, "output_tokens": 256,
        "screen_lengths": [1, 2, 4], "screen_cases_per_workload": 8,
        "screen_warmup_per_workload": 2, "pair_order": CONDITION_ORDER,
        "warmup_waves": 2, "request_timeout_s": 60, "cell_timeout_s": 600,
        "startup_timeout_s": 900, "max_temperature_c": 80,
        "max_gpu_memory_fraction": 0.92,
        "engine_controls": {"max_model_len": 4096, "max_num_seqs": 8,
                            "max_num_batched_tokens": 2048, "enable_chunked_prefill": True,
                            "gpu_memory_utilization": 0.85, "enforce_eager": False,
                            "async_scheduling": False, "enable_prefix_caching": False},
        "lookup": {"method": "ngram", "prompt_lookup_min": 2, "prompt_lookup_max": 4},
        "service_controls": {"max_in_flight": 8, "max_queued": 8, "max_intake": 16,
                             "max_tokens_in_flight": 32768, "max_queue_wait_s": 30.0,
                             "total_budget_s": 60.0, "max_total_s": 60.0},
    }
    if any(config.get(name) != value for name, value in fixed.items()):
        raise ValueError("recipe changes a fixed Idea 12 control")
    for name in ("seed", "prompt_tokens", "output_tokens", "screen_cases_per_workload",
                 "screen_warmup_per_workload", "warmup_waves", "request_timeout_s",
                 "cell_timeout_s", "startup_timeout_s"):
        if type(config[name]) is not int:
            raise ValueError(f"{name} must be an integer")
    if (not isinstance(config["screen_lengths"], list)
            or any(type(value) is not int for value in config["screen_lengths"])
            or not isinstance(config["pair_order"], list)
            or any(not isinstance(value, str) for value in config["pair_order"])):
        raise ValueError("screen lengths or pair order have invalid types")
    engine_controls = config["engine_controls"]
    expected_engine = fixed["engine_controls"]
    if not isinstance(engine_controls, dict) or set(engine_controls) != set(expected_engine):
        raise ValueError("engine_controls must contain the fixed engine settings")
    for name in ("enable_chunked_prefill", "enforce_eager", "async_scheduling", "enable_prefix_caching"):
        if type(engine_controls[name]) is not bool:
            raise ValueError(f"engine_controls.{name} must be a boolean")
    for name in ("max_model_len", "max_num_seqs", "max_num_batched_tokens"):
        if type(engine_controls[name]) is not int:
            raise ValueError(f"engine_controls.{name} must be an integer")
    memory_fraction = engine_controls["gpu_memory_utilization"]
    if type(memory_fraction) not in (int, float) or not math.isfinite(memory_fraction):
        raise ValueError("engine_controls.gpu_memory_utilization must be finite and numeric")
    lookup = config["lookup"]
    if (not isinstance(lookup, dict) or set(lookup) != {"method", "prompt_lookup_min", "prompt_lookup_max"}
            or type(lookup.get("prompt_lookup_min")) is not int
            or type(lookup.get("prompt_lookup_max")) is not int):
        raise ValueError("lookup must contain the fixed n-gram settings")
    service_controls = config["service_controls"]
    if not isinstance(service_controls, dict) or set(service_controls) != set(fixed["service_controls"]):
        raise ValueError("service_controls must contain the fixed service settings")
    for name in ("max_in_flight", "max_queued", "max_intake", "max_tokens_in_flight"):
        if type(service_controls[name]) is not int:
            raise ValueError(f"service_controls.{name} must be an integer")
    for name in ("max_queue_wait_s", "total_budget_s", "max_total_s"):
        value = service_controls[name]
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"service_controls.{name} must be finite and numeric")
    for name, expected in (("max_temperature_c", 80.0),
                           ("max_gpu_memory_fraction", 0.92)):
        value = config[name]
        if (type(value) not in (int, float) or not math.isfinite(value)
                or value != expected):
            raise ValueError(f"{name} must equal the fixed finite safety limit")
    for name in ("engine_port", "gateway_port"):
        value = config.get(name)
        if type(value) is not int or not 1024 <= value <= 65535:
            raise ValueError(f"{name} must be a non-privileged port")
    if config["engine_port"] == config["gateway_port"]:
        raise ValueError("engine and gateway ports must differ")
    for name in ("service_source", "model_source"):
        value = config.get(name)
        source_path = (ROOT / value if isinstance(value, str) and not Path(value).is_absolute()
                       else Path(value) if isinstance(value, str) else Path())
        selected = source_path.resolve()
        if (not isinstance(value, str) or not value.strip()
                or _has_symlink_component(Path(os.path.abspath(source_path)), ROOT.resolve())
                or not selected.is_file() or not _inside(selected, ROOT.resolve())):
            raise ValueError(f"{name} must name an existing repository file")
        config[name] = str(selected)
    if Path(config["model_source"]).resolve() != MODEL_CONFIG.resolve():
        raise ValueError("Idea 12 requires the original Qwen3.5 BF16 model configuration")
    if Path(config["service_source"]).resolve() != (ROOT / "configs" / "service.yaml").resolve():
        raise ValueError("Idea 12 requires the current checked vLLM service configuration")
    return {**config, "source": str(source), "source_hash": hashlib.sha256(raw).hexdigest()}


def _study_config(folder: Path) -> dict:
    study_path = folder / "study.json"
    if study_path.is_symlink():
        raise ValueError("study manifest must not be a symlink")
    study = _read_json(study_path)
    return load_prompt_lookup_config(folder / study["recipe"])


def _source_hashes(engine_python: str | Path = ENGINE_PYTHON) -> dict:
    """Hash repository and selected-engine files used by the study.

    Flow: Select fixed implementation files → Hash repository and installed files → Return path digests
    If a source is absent: Raise FileNotFoundError
    """
    package_root = Path(subprocess.run(
        [str(engine_python), "-I", "-c",
         "import importlib.util,pathlib; "
         "print(pathlib.Path(importlib.util.find_spec('vllm').origin).resolve().parent)"],
        cwd=ROOT, capture_output=True, text=True, timeout=15, check=True,
    ).stdout.strip())
    paths = {name: ROOT / name for name in SOURCE_FILES}
    paths.update({f"installed:{name}": package_root / Path(name).relative_to("vllm")
                  for name in ENGINE_SOURCE_FILES})
    missing = [name for name, path in paths.items() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"required study source is unavailable: {missing[0]}")
    return {name: {"path": str(path.resolve()), "sha256": _file_hash(path)}
            for name, path in paths.items()}


def _model_hashes(path: Path = MODEL_PATH) -> dict:
    """Hash each original checkpoint file without following symlinks.

    Flow: Resolve declared checkpoint → Check contained regular files → Hash files → Return digest manifest
    If a symlink or missing file exists: Raise ValueError
    """
    root = path.resolve()
    if root != MODEL_PATH.resolve() or not root.is_dir():
        raise ValueError("model path must select the declared original checkpoint")
    result = {}
    for item in sorted(root.rglob("*")):
        if item.is_symlink():
            raise ValueError("checkpoint files must not use symlinks")
        if item.is_file() and ".cache" not in item.relative_to(root).parts:
            result[item.relative_to(root).as_posix()] = {
                "size_bytes": item.stat().st_size, "sha256": _file_hash(item),
            }
    if not result or "config.json" not in result or "tokenizer.json" not in result:
        raise ValueError("original checkpoint or tokenizer files are missing")
    return result


def _load_tokenizer():
    """Load the frozen local tokenizer without downloading model files.

    Flow: Check local checkpoint → Load its tokenizer from disk → Return tokenizer
    If local tokenizer files are unavailable: Raise RuntimeError
    """
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(str(MODEL_PATH), local_files_only=True,
                                         trust_remote_code=True)


def _tokenize(tokenizer, text: str) -> list[int]:
    values = tokenizer.encode(text, add_special_tokens=True)
    return [int(value) for value in values]


def _fit_prompt(tokenizer, tail: str, target: int) -> tuple[str, list[int]]:
    """Pad one deterministic prompt to an exact local token count.

    Flow: Prompt tail supplied → Measure local count → Add newline tokens → Check exact target → Return text and tokens
    If the tokenizer cannot reach the target: Raise ValueError
    """
    tail_count = len(_tokenize(tokenizer, tail))
    if tail_count >= target:
        raise ValueError("prompt body exceeds the fixed token target")
    paragraph_count = max(1, len(_tokenize(tokenizer, PADDING_PARAGRAPH)))
    paragraphs = max(0, (target - tail_count) // paragraph_count)
    padding = 0
    for _ in range(64):
        prompt = PADDING_PARAGRAPH * paragraphs + " A" * padding + "\n" + tail
        tokens = _tokenize(tokenizer, prompt)
        difference = target - len(tokens)
        if difference == 0:
            return prompt, tokens
        padding += difference
        if padding < 0:
            paragraphs = max(0, paragraphs - 1)
            padding = 0
    raise ValueError("local tokenizer could not fit the fixed prompt-token target")


def _variant_paragraph(index: int) -> str:
    colors = ("copper", "silver", "brass", "amber", "ivory", "jade", "violet", "scarlet")
    objects = ("bell", "lantern", "compass", "drum", "mirror", "ribbon", "kettle", "clock")
    places = ("observatory", "harbor", "station", "museum", "orchard", "library", "workshop", "island")
    return (f"The {places[index % len(places)]} records a {colors[index % len(colors)]} "
            f"{objects[index % len(objects)]}, a blue lantern, and a quiet river at noon. "
            "Each entry names its place, weather, keeper, and measured hour.")


def _make_corpus(tokenizer, target: int) -> dict:
    """Build disjoint copy, near-copy, ordinary, support, and warmup cases.

    Flow: Fixed prompts supplied → Pad each case to the native token target → Return named groups
    """
    groups = {"copy": [], "ordinary": [], "near_copy": [], "support": [], "warmup": []}

    def add(group: str, case_id: str, tail: str) -> None:
        prompt, tokens = _fit_prompt(tokenizer, tail, target)
        groups[group].append({"case_id": case_id, "prompt": prompt, "prompt_token_ids": tokens,
                              "prompt_tokens": len(tokens), "max_tokens": 256, "priority": 1})

    for index in range(40):
        case_id = f"copy-{index:03d}"
        paragraph = _variant_paragraph(index)
        body = "\n".join([paragraph] * 5)
        add("copy", case_id, f"{body}\n{COPY_TASK}{paragraph}\n")
    for index in range(40):
        case_id = f"ordinary-{index:03d}"
        task = ORDINARY_TASKS[index % len(ORDINARY_TASKS)]
        add("ordinary", case_id, f"{task}\nConsider case {index + 1:03d}. Answer in two clear sentences.\n")
    for index in range(4):
        paragraph = _variant_paragraph(index)
        color = ("copper", "silver", "brass", "amber", "ivory", "jade", "violet", "scarlet")[index]
        replacement = ("silver", "brass", "amber", "ivory", "jade", "violet", "scarlet", "copper")[index]
        edited = paragraph.replace(color, replacement)
        body = "\n".join([paragraph] * 5)
        add("near_copy", f"near-copy-{index:03d}",
            f"{body}\n{EDIT_TASK}Change {color} to {replacement}.\n{edited}\n")
    for group, prompt_task in (("support", COPY_TASK), ("support", EDIT_TASK)):
        for index in range(2):
            paragraph = _variant_paragraph(index + (0 if prompt_task == COPY_TASK else 2))
            body = "\n".join([paragraph] * 5)
            if prompt_task == COPY_TASK:
                task = f"{COPY_TASK}{paragraph}\n"
            else:
                color = ("copper", "silver", "brass", "amber", "ivory", "jade", "violet", "scarlet")[index + 2]
                replacement = ("silver", "brass", "amber", "ivory", "jade", "violet", "scarlet", "copper")[index + 2]
                task = f"{EDIT_TASK}Change {color} to {replacement}.\n{paragraph.replace(color, replacement)}\n"
            add(group, f"support-{len(groups['support']):02d}", f"{body}\n{task}")
    for index in range(4):
        task = ORDINARY_TASKS[index]
        add("support", f"support-{len(groups['support']):02d}",
            f"{task}\nConsider case {index + 201:03d}. Answer in two clear sentences.\n")
    for index in range(16):
        paragraph = _variant_paragraph(index + 40)
        body = "\n".join([paragraph] * 5)
        add("warmup", f"warmup-copy-{index:03d}", f"{body}\n{COPY_TASK}{paragraph}\n")
        task = ORDINARY_TASKS[index % len(ORDINARY_TASKS)]
        add("warmup", f"warmup-ordinary-{index:03d}",
            f"{task}\nConsider case {index + 101:03d}. Answer in two clear sentences.\n")
    return groups


def _service_files(folder: Path, config: dict, candidate: int | None) -> tuple[Path, dict]:
    """Write an isolated service and engine mapping for one study condition.

    Flow: Frozen base settings supplied → Apply fixed capacity and condition fields → Write both YAML files → Return launch inputs
    """
    runtime = yaml.safe_load(Path(config["model_source"]).read_text(encoding="utf-8"))
    if runtime.get("runtime") != "vllm" or runtime.get("dtype") != "bfloat16":
        raise ValueError("Idea 12 requires vLLM with the original BF16 checkpoint")
    runtime.update(config["engine_controls"])
    runtime["engine_version"] = config["engine_version"]
    runtime["port"] = config["engine_port"]
    runtime.pop("quantization", None)
    if candidate is not None:
        runtime["speculative_config"] = {**config["lookup"], "num_speculative_tokens": candidate}
    engine_path = folder / "engine.yaml"
    engine_path.write_text(yaml.safe_dump(runtime, sort_keys=False), encoding="utf-8")
    base = yaml.safe_load(Path(config["service_source"]).read_text(encoding="utf-8"))
    base["service"]["port"] = config["gateway_port"]
    base["backend"]["runtime"] = "vllm"
    base["backend"]["config"] = str(engine_path)
    base["backend"]["base_url"] = f"http://127.0.0.1:{config['engine_port']}/v1"
    base["admission"].update({key: value for key, value in config["service_controls"].items()
                              if key in {"max_in_flight", "max_queued", "max_intake",
                                         "max_tokens_in_flight", "max_queue_wait_s"}})
    base["timeouts"].update({key: value for key, value in config["service_controls"].items()
                             if key in {"total_budget_s", "max_total_s"}})
    base["request"]["max_output_tokens"] = config["output_tokens"]
    service_path = folder / "service.yaml"
    base.setdefault("telemetry", {})["path"] = str(folder / "service.jsonl")
    service_path.write_text(yaml.safe_dump(base, sort_keys=False), encoding="utf-8")
    service = load_service_config(service_path)
    launch = build_launch_spec("vllm", dict(service.model), config["engine_python"])
    _atomic_json(folder / "launch.json", launch)
    return service_path, launch


def initialize_study(recipe_path: str | Path = RECIPE_PATH, study_id: str | None = None) -> Path:
    """Freeze one recipe, tokenizer, source identity, cases, and condition settings.

    Flow: Check recipe → Create unique study folder → Freeze cases and hashes → Write manifest → Return study path
    If the destination exists: Raise FileExistsError
    """
    config = load_prompt_lookup_config(recipe_path)
    if not _inside(ARTIFACT_ROOT.resolve(), PHASE2.resolve()):
        raise ValueError("artifact root must remain inside Ideas/phase2")
    identity = study_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    if not isinstance(identity, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", identity):
        raise ValueError("study identity must contain safe path characters")
    folder = ARTIFACT_ROOT / f"idea-12-prompt-lookup-{identity}"
    if folder.exists() or folder.is_symlink():
        raise FileExistsError("study destination already exists")
    folder.mkdir(parents=True)
    for name in ("inputs", "support", "screening", "performance", "diagnostics"):
        (folder / name).mkdir()
    for name in ("baseline", "ngram-k1", "ngram-k2", "ngram-k4"):
        (folder / "cache" / name).mkdir(parents=True)
    input_dir = folder / "inputs"
    recipe_copy = input_dir / "recipe.yaml"
    recipe_copy.write_bytes(Path(config["source"]).read_bytes())
    tokenizer = _load_tokenizer()
    corpus = _make_corpus(tokenizer, config["prompt_tokens"])
    _atomic_json(input_dir / "cases.json", corpus)
    local_token_vectors = {case["case_id"]: case["prompt_token_ids"]
                           for group in corpus.values() for case in group}
    _atomic_json(input_dir / "local-token-vectors.json", local_token_vectors)
    model_hashes = _model_hashes()
    conditions = {}
    for label, candidate in (("baseline", None), ("ngram-k1", 1),
                             ("ngram-k2", 2), ("ngram-k4", 4)):
        condition_dir = input_dir / label
        condition_dir.mkdir()
        service_path, launch = _service_files(condition_dir, config, candidate)
        engine_path = condition_dir / "engine.yaml"
        conditions[label] = {
            "candidate_draft_tokens": candidate,
            "service": str(service_path.relative_to(folder)),
            "engine": str(engine_path.relative_to(folder)),
            "launch": str((condition_dir / "launch.json").relative_to(folder)),
            "hashes": {name: _file_hash(path) for name, path in (
                ("service", service_path), ("engine", engine_path),
                ("launch", condition_dir / "launch.json"))},
        }
    study = {
        "schema_version": 1, "study_id": identity, "status": "initialized",
        "created_utc": _utc_now(), "recipe": str(recipe_copy.relative_to(folder)),
        "recipe_hash": _file_hash(recipe_copy),
        "scope_decision": {
            "token_parity_policy": config["token_parity_policy"],
            "decision_utc": _utc_now(),
            "interpretation": (
                "Exact token agreement is required before measurement."
                if config["token_parity_policy"] == "strict" else
                "Exploratory engine characterization may proceed with token divergence disclosed; "
                "results do not establish equivalent outputs or a speedup for equivalent work."
            ),
        },
        "source_hashes": _source_hashes(config["engine_python"]),
        "model_path": str(MODEL_PATH), "model_hashes": model_hashes,
        "model_revision": capture_model_revision(MODEL_PATH),
        "environment": capture_environment(config["engine_python"]),
        "tokenizer": {"class": type(tokenizer).__name__,
                      "name_or_path": getattr(tokenizer, "name_or_path", None),
                      "sha256": _file_hash(MODEL_PATH / "tokenizer.json")},
        "tokenizer_parity": "pending-native-check",
        "source_config_hashes": {
            "service": _file_hash(Path(config["service_source"])),
            "model": _file_hash(Path(config["model_source"])),
        },
        "conditions": conditions,
        "candidate_support": {"baseline": "pending", "ngram-k1": "pending",
                              "ngram-k2": "pending", "ngram-k4": "pending"},
        "selected_candidate": None, "screening": [],
        "performance_legs": [
            {"leg_id": f"leg-{index:02d}-{condition}", "order": index,
             "pair": (0 if index <= 2 else 1 if index <= 4 else 2 if index <= 6 else 3),
             "pair_kind": "A/A" if index <= 2 else "A/B",
             "condition": condition, "status": "pending", "attempts": []}
            for index, condition in enumerate(CONDITION_ORDER, 1)
        ],
        "artifacts": {"cases": "inputs/cases.json", "cases_hash": _file_hash(input_dir / "cases.json"),
                      "local_token_vectors": "inputs/local-token-vectors.json",
                      "local_token_vectors_hash": _file_hash(input_dir / "local-token-vectors.json")},
    }
    _atomic_json(folder / "study.json", study)
    return folder


def check_study_inputs(study_dir: str | Path) -> dict:
    """Check saved recipe, conditions, source files, and checkpoint hashes.

    Flow: Resolve study root → Check frozen file hashes and containment → Rehash sources and checkpoint → Return manifest
    If evidence changed or escapes its root: Raise ValueError
    """
    raw_folder = Path(study_dir)
    raw_folder = raw_folder if raw_folder.is_absolute() else ROOT / raw_folder
    folder = raw_folder.resolve()
    artifact_root = ARTIFACT_ROOT.resolve()
    if (not _inside(folder, artifact_root) or folder == artifact_root
            or _has_symlink_component(Path(os.path.abspath(raw_folder)), ROOT.resolve())):
        raise ValueError("study directory must remain below Ideas/phase2/artifacts")
    study_path = folder / "study.json"
    if _has_symlink_component(study_path, folder.resolve()) or not study_path.is_file():
        raise ValueError("study manifest is missing or uses a symlink")
    study = _read_json(study_path)
    recipe_raw = folder / study["recipe"]
    recipe = recipe_raw.resolve()
    if (_has_symlink_component(recipe_raw, folder.resolve())
            or not _inside(recipe, folder.resolve()) or not recipe.is_file()
            or _file_hash(recipe) != study.get("recipe_hash")):
        raise ValueError("frozen recipe is missing or changed")
    config = load_prompt_lookup_config(recipe)
    engine_environment = study.get("environment", {}).get("engine_environment", {})
    if (engine_environment.get("python_executable") != config["engine_python"]
            or engine_environment.get("packages", {}).get("vllm") != config["engine_version"]):
        raise ValueError("recorded engine environment does not match the frozen recipe")
    if _source_hashes(config["engine_python"]) != study.get("source_hashes"):
        raise ValueError("repository or installed engine source changed after study setup")
    if study.get("source_config_hashes") != {
            "service": _file_hash(_resolve("configs/service.yaml")),
            "model": _file_hash(MODEL_CONFIG)}:
        raise ValueError("source service or model configuration changed after study setup")
    if _model_hashes() != study.get("model_hashes"):
        raise ValueError("original checkpoint changed after study setup")
    for name, item in study.get("conditions", {}).items():
        for field, digest in item.get("hashes", {}).items():
            path_raw = folder / item[field]
            path = path_raw.resolve()
            if (_has_symlink_component(path_raw, folder.resolve())
                    or not _inside(path, folder.resolve()) or not path.is_file()
                    or _file_hash(path) != digest):
                raise ValueError(f"frozen {name} {field} input is missing or changed")
    cases_path = folder / study["artifacts"]["cases"]
    vectors_path = folder / study["artifacts"]["local_token_vectors"]
    if (_has_symlink_component(cases_path, folder.resolve())
            or _has_symlink_component(vectors_path, folder.resolve())
            or not _inside(cases_path.resolve(), folder.resolve()) or not cases_path.is_file()
            or not _inside(vectors_path.resolve(), folder.resolve()) or not vectors_path.is_file()
            or _file_hash(cases_path) != study["artifacts"].get("cases_hash")
            or _file_hash(vectors_path) != study["artifacts"].get("local_token_vectors_hash")):
        raise ValueError("frozen prompt cases or token vectors are missing")
    native_path = folder / study["artifacts"].get("native_token_vectors", "inputs/native-token-vectors.json")
    if native_path.exists() and (_has_symlink_component(native_path, folder.resolve())
            or not _inside(native_path.resolve(), folder.resolve())
            or _file_hash(native_path) != study["artifacts"].get("native_token_vectors_hash")):
        raise ValueError("native tokenizer vectors are missing or changed")
    return study


def _study_lock(folder: Path):
    return _campaign_lock(folder)


def _condition_paths(folder: Path, study: dict, label: str) -> tuple[Path, Path, dict]:
    item = study["conditions"][label]
    service_raw, engine_raw = folder / item["service"], folder / item["engine"]
    service_path, engine_path = service_raw.resolve(), engine_raw.resolve()
    if (not _inside(service_path, folder.resolve()) or not _inside(engine_path, folder.resolve())
            or _has_symlink_component(service_raw, folder.resolve())
            or _has_symlink_component(engine_raw, folder.resolve())):
        raise ValueError("service snapshot escapes the study directory")
    return service_path, engine_path, item


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()


def _log_attempt(attempt: Path, record: dict) -> None:
    _atomic_json(attempt / "attempt.json", record)


def _new_attempt(parent: Path, prefix: str, condition: str) -> tuple[Path, dict]:
    attempt = parent / f"attempt-{prefix}-{condition}-{uuid.uuid4().hex[:10]}"
    attempt.mkdir(exist_ok=False)
    record = {"schema_version": 1, "status": "running", "condition": condition,
              "created_utc": _utc_now(), "process_groups": [], "cleanup": {"status": "not_started"},
              "failure": None, "safety_samples": 0}
    _log_attempt(attempt, record)
    return attempt, record


def _recover_interrupted(folder: Path, study: dict) -> list[dict]:
    """Stop only process groups saved by unfinished study attempts.

    Flow: Read unfinished support and performance attempts → Validate saved identities → Stop owned groups → Save recovery
    """
    recovered = []
    attempt_roots = [folder / "support", folder / "screening", folder / "performance", folder / "diagnostics"]
    for root in attempt_roots:
        for path in root.glob("attempt-*"):
            saved_path = path / "attempt.json"
            if not saved_path.is_file():
                continue
            record = _read_json(saved_path)
            if (record.get("process_groups") and
                    (record.get("status") == "running"
                     or (record.get("cleanup") or {}).get("status") != "completed")):
                result = asyncio.run(stop_recorded_process_groups(record["process_groups"]))
                record["recovery"] = result
                record["status"] = "interrupted"
                record["finished_utc"] = _utc_now()
                _log_attempt(path, record)
                recovered.append({"attempt": str(path.relative_to(folder)), "groups": result})
    return recovered


def _condition_controls(sample: dict, config: dict) -> None:
    """Enforce Idea 12 power, temperature, memory, and thermal rules.

    Flow: GPU and power sample supplied → Check required measurements and limits → Return or reject
    """
    power = sample.get("power")
    gpu = sample.get("gpu")
    if not isinstance(power, dict) or power.get("line_status") != "online":
        raise RuntimeError("external power is not online")
    if not isinstance(gpu, dict):
        raise RuntimeError("GPU sample is unavailable")
    for name in ("temp_c", "used_mib", "total_mib"):
        if type(gpu.get(name)) not in (int, float) or not math.isfinite(gpu[name]):
            raise RuntimeError(f"GPU {name} is unavailable")
    if gpu["temp_c"] > config["max_temperature_c"]:
        raise RuntimeError("GPU temperature exceeds the 80 degree limit")
    if gpu.get("host_temp_c") is not None and (
            type(gpu["host_temp_c"]) not in (int, float)
            or not math.isfinite(gpu["host_temp_c"])):
        raise RuntimeError("host-reported GPU temperature is invalid")
    if gpu.get("host_temp_c") is not None and gpu["host_temp_c"] > config["max_temperature_c"]:
        raise RuntimeError("host-reported GPU temperature exceeds the 80 degree limit")
    if gpu["total_mib"] <= 0 or gpu["used_mib"] / gpu["total_mib"] >= config["max_gpu_memory_fraction"]:
        raise RuntimeError("GPU memory reaches the 92 percent limit")
    if not thermal_throttle_permitted(gpu, allow_software=True):
        raise RuntimeError("GPU thermal status is unknown or hardware thermal slowdown is active")


async def _run_sample_watch(stop: asyncio.Event, attempt: Path, service, config: dict,
                            *, include_gpu: bool = True,
                            ready_event: asyncio.Event | None = None) -> list[dict]:
    """Record 0.5-second GPU, one-second admission, and ten-second power samples.

    Flow: Sample timers started → Write each available state → Check safety → Return records
    If a required state is unsafe: Raise RuntimeError
    """
    gpu_rows, admission_rows, power_rows = [], [], []
    gpu_path = (attempt / "gpu-samples.jsonl").open("a", encoding="utf-8")
    admission_path = (attempt / "admission-samples.jsonl").open("a", encoding="utf-8")
    power_path = (attempt / "power-samples.jsonl").open("a", encoding="utf-8")
    next_power = 0.0
    try:
        while not stop.is_set():
            if include_gpu:
                gpu = await asyncio.to_thread(sample_gpu)
                row = {"time_utc": _utc_now(), **gpu}
                gpu_rows.append(row)
                gpu_path.write(json.dumps(row, allow_nan=False) + "\n")
                gpu_path.flush()
                _condition_controls({"power": {"line_status": "online"}, "gpu": gpu}, config)
            now = time.monotonic()
            if now >= next_power:
                power = await asyncio.to_thread(capture_power_state)
                row = {"time_utc": _utc_now(), "time_monotonic_s": now, **power}
                power_rows.append(row)
                power_path.write(json.dumps(row, allow_nan=False) + "\n")
                power_path.flush()
                if power.get("line_status") != "online":
                    raise RuntimeError("external power changed during collection")
                next_power = now + 10.0
            ready = ready_event is None or ready_event.is_set()
            if ready and (not admission_rows or now - admission_rows[-1]["time_monotonic_s"] >= 1.0):
                row = await asyncio.to_thread(_admission_state, service)
                row["time_utc"] = _utc_now()
                admission_rows.append(row)
                admission_path.write(json.dumps(row, allow_nan=False) + "\n")
                admission_path.flush()
                if row.get("ready") is not True:
                    raise RuntimeError("gateway readiness failed during collection")
            try:
                await asyncio.wait_for(stop.wait(), timeout=0.5 if include_gpu else 1.0)
            except TimeoutError:
                pass
    finally:
        gpu_path.close()
        admission_path.close()
        power_path.close()
    return [{"gpu": gpu_rows, "admission": admission_rows, "power": power_rows}]


def _admission_state(service) -> dict:
    url = f"http://{service.host}:{service.port}/health"
    response = httpx.get(url, timeout=2.0, trust_env=False)
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise RuntimeError("gateway health response must contain an object")
    return {"time_monotonic_s": time.monotonic(), "ready": data.get("ok") is True,
            "in_flight": data.get("admission", {}).get("in_flight"),
            "queued": data.get("admission", {}).get("queued"),
            "reserved_tokens_in_flight": data.get("admission", {}).get("reserved_tokens_in_flight"),
            "abort_pending": data.get("abort_pending")}


async def _watcher_or_task(task: asyncio.Task, watcher: asyncio.Task):
    done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
    if watcher in done:
        watcher.result()
        raise RuntimeError("safety sampler stopped before the measured task ended")
    return task.result()


async def _native_tokenize(service, prompt: str, client=None) -> dict:
    """Read prompt token identifiers from the live vLLM tokenizer.

    Flow: Prompt supplied → Call the native token endpoint → Check count and identifiers → Return both
    If token evidence is invalid: Raise RuntimeError
    """
    url = f"http://127.0.0.1:{service.model.get('port', 8001)}/tokenize"
    payload = {"model": service.model["served_model_name"], "prompt": prompt,
               "add_special_tokens": True}
    if client is None:
        async with httpx.AsyncClient(timeout=10.0, trust_env=False) as session:
            response = await session.post(url, json=payload)
    else:
        response = await client.post(url, json=payload)
    response.raise_for_status()
    data = response.json()
    if (not isinstance(data, dict) or type(data.get("count")) is not int
            or not isinstance(data.get("tokens"), list)
            or len(data["tokens"]) != data["count"]
            or any(type(token) is not int or token < 0 for token in data["tokens"])):
        raise RuntimeError("native tokenizer returned invalid token evidence")
    return {"count": data["count"], "tokens": data["tokens"]}


async def _native_completion(service, case: dict, timeout_s: float) -> dict:
    """Request one greedy completion and return native prompt and output token IDs.

    Flow: Frozen token vector supplied → Call native completion endpoint → Check response → Return token evidence
    If the completion or token identifiers are missing: Raise RuntimeError
    """
    url = f"http://127.0.0.1:{service.model.get('port', 8001)}/v1/completions"
    payload = {"model": service.model["served_model_name"],
               "prompt": case["prompt_token_ids"], "max_tokens": case["max_tokens"],
               "temperature": 0, "stream": False, "return_token_ids": True}
    async with httpx.AsyncClient(timeout=timeout_s, trust_env=False) as client:
        response = await client.post(url, json=payload)
    response.raise_for_status()
    data = response.json()
    choices = data.get("choices") if isinstance(data, dict) else None
    choice = choices[0] if isinstance(choices, list) and choices else None
    token_ids = choice.get("token_ids") if isinstance(choice, dict) else None
    prompt_ids = choice.get("prompt_token_ids") if isinstance(choice, dict) else None
    usage = data.get("usage", {}) if isinstance(data, dict) else {}
    if (not isinstance(token_ids, list) or any(type(token) is not int for token in token_ids)
            or not isinstance(prompt_ids, list) or any(type(token) is not int for token in prompt_ids)
            or usage.get("prompt_tokens") != len(prompt_ids)
            or usage.get("completion_tokens") != len(token_ids)):
        raise RuntimeError("native completion omitted valid token identifiers or usage")
    return {"case_id": case["case_id"], "prompt_token_ids": prompt_ids,
            "completion_token_ids": token_ids, "text": choice.get("text"),
            "finish_reason": choice.get("finish_reason"), "usage": usage}


async def _metric_snapshot(service) -> list[dict] | None:
    """Read engine metrics through the existing bounded runner parser.

    Flow: Service selected → Open benchmark client → Read native metrics → Close client → Return snapshot
    """
    cfg = load_experiment_config({
        "service_config": str(service), "endpoint": "engine", "mode": "closed_loop",
        "concurrency": 1, "max_outstanding": 1, "duration_s": 1.0, "max_requests": 1,
        "request_timeout_s": 2.0, "warmup_requests": 0,
        "workload": {"name": "simple", "count": 1, "max_tokens": 1},
    })
    client = BenchmarkClient(cfg, "idea12-metrics")
    try:
        await client.open()
        return await engine_metrics(client)
    finally:
        await client.close()


def _series(snapshot: list[dict] | None, name: str) -> dict[str, float] | None:
    if snapshot is None:
        return None
    values = {}
    for item in snapshot:
        if item.get("name") != name:
            continue
        label = item.get("labels") or "{}"
        if label in values or type(item.get("value")) not in (int, float) or not math.isfinite(item["value"]):
            raise ValueError(f"native metric has duplicate or invalid series: {name}")
        values[label] = float(item["value"])
    return values or None


def speculative_deltas(before: list[dict] | None, after: list[dict] | None,
                       identity: str | None = None) -> dict:
    """Compute checked native draft and acceptance deltas by full series labels.

    Flow: Before and after snapshots supplied → Match labels → Check monotonic counters → Return nullable totals
    If a counter resets or changes labels: Raise ValueError
    """
    deltas = {}
    for key, name in METRIC_NAMES.items():
        old, new = _series(before, name), _series(after, name)
        if old is None or new is None:
            deltas[key] = None
            continue
        if set(old) != set(new):
            raise ValueError(f"native counter labels changed for {name}")
        values = {label: new[label] - old[label] for label in old}
        if any(value < 0 for value in values.values()):
            raise ValueError(f"native counter reset for {name}")
        deltas[key] = {"series": values, "total": sum(values.values())}
    drafted = deltas["draft_tokens"]
    accepted = deltas["accepted_tokens"]
    rounds = deltas["draft_rounds"]
    positions = deltas["accepted_positions"]
    result = {"engine_instance_id": identity, **deltas,
              "acceptance_fraction": None, "conditional_mean_acceptance_length": None,
              "rejected_draft_tokens": None}
    if drafted is not None and accepted is not None:
        if accepted["total"] > drafted["total"]:
            raise ValueError("accepted draft tokens exceed offered draft tokens")
        result["acceptance_fraction"] = accepted["total"] / drafted["total"] if drafted["total"] else None
        result["rejected_draft_tokens"] = drafted["total"] - accepted["total"]
    if rounds is not None and accepted is not None:
        result["conditional_mean_acceptance_length"] = (
            1 + accepted["total"] / rounds["total"] if rounds["total"] else None)
    if positions is not None and accepted is not None and positions["total"] != accepted["total"]:
        raise ValueError("accepted-position counters do not match accepted-token total")
    return result


def _rejection_coverage(support: dict, screening: dict) -> dict:
    """Summarize observed rejected proposals without treating missing counters as zero.

    Flow: Candidate support and screening counters supplied → Group known deltas → Return coverage state
    """
    by_condition = {}
    for label in ("ngram-k1", "ngram-k2", "ngram-k4"):
        values = [support.get(label)] + list(screening.get(label, []))
        known = [value for value in values
                 if type(value) in (int, float) and math.isfinite(value) and value >= 0]
        rejected = any(value > 0 for value in known)
        by_condition[label] = {
            "rejected_draft_tokens": sum(known) if known else None,
            "known_observations": len(known),
            "missing_observations": len(values) - len(known),
            "status": "observed" if rejected else "unverified",
        }
    observed = any(item["status"] == "observed" for item in by_condition.values())
    return {"status": "observed" if observed else "unverified",
            "observed": observed, "conditions": by_condition}


def _passed_candidates(study: dict) -> list[str]:
    """Return draft lengths whose support checks passed.

    Flow: Candidate status mapping supplied → Keep passed n-gram conditions → Return fixed order
    """
    statuses = study.get("candidate_support", {})
    return [label for label in ("ngram-k1", "ngram-k2", "ngram-k4")
            if statuses.get(label) == "passed"]


def _eligible_candidates(study: dict) -> list[str]:
    """Return candidates allowed by the frozen parity policy.

    Flow: Candidate support and scope decision supplied → Apply strict or exploratory gate → Return candidates
    If exploratory mode is selected: Include only candidates whose sole support failure is token parity
    """
    eligible = set(_passed_candidates(study))
    scope = study.get("scope_decision", {})
    if scope.get("token_parity_policy") == "exploratory_measure_only":
        statuses = study.get("candidate_support", {})
        eligible.update(label for label in ("ngram-k1", "ngram-k2", "ngram-k4")
                        if statuses.get(label) == "token_parity_unverified")
    return [label for label in ("ngram-k1", "ngram-k2", "ngram-k4") if label in eligible]


def _screening_selection(scores: dict, supported_candidates: list[str],
                         screening_complete: bool, rejection_coverage: dict) -> dict:
    """Select only candidates with passing support and observed rejection.

    Flow: Screen scores and support coverage supplied → Rank matched copy work → Return selection or unverified state
    """
    if not screening_complete:
        return {"condition": None, "ranked": False,
                "reason": "screening stopped before all supported conditions completed",
                "scores": scores}
    eligible = [label for label in supported_candidates
                if rejection_coverage["conditions"][label]["status"] == "observed"]
    if not eligible:
        return {"condition": None, "ranked": False,
                "reason": "no support-passed candidate showed a rejected proposal; rejection coverage is unverified",
                "scores": scores}
    ranking_valid = (len(scores) == len(supported_candidates) and all(
        label in scores and scores[label]["copy-screen"]["matched_cases"] == 8
        and type(scores[label]["copy-screen"].get("matched_total_ms_p50")) in (int, float)
        for label in eligible))
    if ranking_valid:
        ordered = sorted(eligible, key=lambda label: (
            scores[label]["copy-screen"]["matched_total_ms_p50"], int(label[-1])))
        best = scores[ordered[0]]["copy-screen"]["matched_total_ms_p50"]
        within = [label for label in ordered
                  if scores[label]["copy-screen"]["matched_total_ms_p50"] <= best * 1.05]
        selected = min(within, key=lambda label: int(label[-1]))
        return {"condition": selected, "ranked": True,
                "reason": "lowest matched-work copy median; smaller K within five percent",
                "scores": scores}
    selected = min(eligible, key=lambda label: int(label[-1]))
    return {"condition": selected, "ranked": False,
            "reason": "generated work did not provide eight matched copy cases for every eligible length",
            "scores": scores}


def _check_source_vectors(folder: Path) -> dict:
    study = check_study_inputs(folder)
    corpus = _read_json(folder / study["artifacts"]["cases"])
    vectors = _read_json(folder / study["artifacts"]["local_token_vectors"])
    if not isinstance(corpus, dict) or not isinstance(vectors, dict):
        raise ValueError("frozen corpus and vectors must contain mappings")
    cases = [case for group in corpus.values() for case in group]
    ids = [case.get("case_id") for case in cases]
    if len(ids) != len(set(ids)) or set(ids) != set(vectors):
        raise ValueError("frozen case identities and token vectors do not match")
    for case in cases:
        if (case.get("prompt_token_ids") != vectors[case["case_id"]]
                or len(vectors[case["case_id"]]) != case.get("prompt_tokens")
                or case.get("prompt_tokens") != 1024 or case.get("max_tokens") != 256):
            raise ValueError("frozen token vectors or case limits changed")
    return {"study": study, "corpus": corpus, "vectors": vectors}


async def _host_gate(config: dict) -> dict:
    host = await asyncio.to_thread(_host_conditions, max_temperature_c=config["max_temperature_c"],
                                   allow_software_thermal_slowdown=True)
    _condition_controls(host, config)
    return host


async def _wait_for_pair_temperature(attempt: Path, expected: float,
                                     config: dict, record: dict) -> dict:
    """Wait for a stable GPU reading inside the frozen paired-start band."""
    samples_path = attempt / "pair-temperature-samples.jsonl"
    started = time.monotonic()
    deadline = started + config["startup_timeout_s"]
    stable_since = None
    sample_count = 0
    with samples_path.open("a", encoding="utf-8") as stream:
        while True:
            host = await _host_gate(config)
            now = time.monotonic()
            gpu = host["gpu"]
            stream.write(json.dumps({"time_utc": _utc_now(), "time_monotonic_s": now,
                                     "expected_temp_c": expected, "gpu": gpu},
                                    allow_nan=False) + "\n")
            stream.flush()
            sample_count += 1
            if abs(gpu["temp_c"] - expected) <= 3.0:
                stable_since = now if stable_since is None else stable_since
                if now - stable_since >= 5.0:
                    record["pair_temperature_wait"] = {
                        "status": "passed", "expected_temp_c": expected,
                        "actual_temp_c": gpu["temp_c"], "sample_count": sample_count,
                        "stable_s": now - stable_since,
                    }
                    _log_attempt(attempt, record)
                    return host
            else:
                stable_since = None
            if time.monotonic() >= deadline:
                record["pair_temperature_wait"] = {
                    "status": "timed_out", "expected_temp_c": expected,
                    "sample_count": sample_count,
                    "timeout_s": config["startup_timeout_s"],
                }
                _log_attempt(attempt, record)
                raise RuntimeError("GPU did not hold within the three-degree paired-start band")
            await asyncio.sleep(1.0)


async def _start_owned(study_dir: Path, attempt: Path, service_path: Path, config: dict,
                       expected_pair_temperature: float | None = None,
                       *, record: dict | None = None) -> tuple[dict, object]:
    """Preflight and start one engine and gateway with persisted identities.

    Flow: Check host and ports → Freeze cache environment → Start owned services → Save each process identity → Return processes and service
    """
    service = load_service_config(service_path)
    stress = load_stress_config("configs/stress_benchmark.yaml")
    stress.update(service_config=str(service_path), output_dir=str(attempt))
    stress = load_stress_config(stress)
    host = (await _wait_for_pair_temperature(attempt, expected_pair_temperature,
                                             config, record)
            if expected_pair_temperature is not None else await _host_gate(config))
    if (expected_pair_temperature is not None
            and abs(host["gpu"]["temp_c"] - expected_pair_temperature) > 3.0):
        raise RuntimeError("GPU temperature left the three-degree paired-start band before launch")
    gate = await asyncio.to_thread(preflight, stress)
    gate["host_before"] = host
    _atomic_json(attempt / "preflight.json", gate)
    cache_label = "baseline" if "speculative_config" not in service.model else (
        f"ngram-k{service.model['speculative_config']['num_speculative_tokens']}")
    env, cache_paths, cache_before = _cache_environment(study_dir / "cache" / cache_label)
    _atomic_json(attempt / "cache.json", {"paths": cache_paths, "preexisting": cache_before})
    record = record if record is not None else _read_json(attempt / "attempt.json")
    record["launch_monotonic_s"] = time.monotonic()
    record["host_before"] = gate["host_before"]
    _log_attempt(attempt, record)

    def saved(identity: dict) -> None:
        record["process_groups"].append(identity)
        _log_attempt(attempt, record)

    processes = await start_services(stress, attempt / "process-logs", service=service,
                                     env=env, on_started=saved,
                                     engine_python=config["engine_python"])
    record["service_started_utc"] = _utc_now()
    _log_attempt(attempt, record)
    return processes, service


async def _stop_owned(attempt: Path, record: dict, processes: dict) -> dict:
    """Stop current services and preserve cleanup evidence.

    Flow: Owned processes supplied → Stop process groups → Check survivors → Save cleanup → Return result
    """
    cleanup = {"status": "completed", "owned_processes": {}, "recovery": []}
    try:
        if processes:
            await stop_services(processes)
            cleanup["owned_processes"] = {
                name: {"pid": process.pid, "returncode": process.returncode}
                for name, process in processes.items()
            }
        if record.get("process_groups"):
            cleanup["recovery"] = await stop_recorded_process_groups(record["process_groups"])
    except BaseException as error:
        cleanup.update(status="failed", failure=f"{type(error).__name__}: {error}"[:512])
    record["cleanup"] = cleanup
    _log_attempt(attempt, record)
    return cleanup


def _verify_readback(service, engine_pid: int, condition: dict) -> dict:
    observed = read_vllm_speculative_settings(engine_pid)
    expected_spec = condition.get("candidate_draft_tokens")
    expected = {"speculative_config": None if expected_spec is None else {
        "method": "ngram", "num_speculative_tokens": expected_spec,
        "prompt_lookup_min": 2, "prompt_lookup_max": 4,
    }, "async_scheduling": False, "enable_prefix_caching": False}
    if observed != expected:
        raise RuntimeError("owned engine speculative settings differ from the frozen condition")
    return observed


def _bounded_get(url: str) -> dict:
    """Read one local JSON status within a fixed response bound.

    Flow: Local URL supplied → Stream a bounded response → Check JSON mapping → Return status
    """
    body = bytearray()
    with httpx.stream("GET", url, timeout=3.0, trust_env=False) as response:
        response.raise_for_status()
        for chunk in response.iter_bytes(8192):
            body.extend(chunk)
            if len(body) > 65536:
                raise RuntimeError("local engine status exceeds 64 KiB")
    value = json.loads(body)
    if not isinstance(value, dict):
        raise RuntimeError("local engine status must contain an object")
    return value


def _idle_state(service) -> dict:
    """Check gateway and engine identity after all requests drain.

    Flow: Service selected → Read gateway and engine state → Check idle identities → Return evidence
    If work or recovery remains active: Raise RuntimeError
    """
    health = _bounded_get(f"http://{service.host}:{service.port}/health")
    ready = _bounded_get(f"http://{service.host}:{service.port}/ready")
    info = _bounded_get(f"http://127.0.0.1:{service.model.get('port', 8001)}/_control/info")
    admission, active = health.get("admission", {}), info.get("active", {})
    active_idle = (isinstance(active, dict)
                   and all(type(value) in (int, bool) and value == 0
                           for value in active.values()))
    idle = (health.get("ok") is True and ready.get("ready") is True
            and admission.get("in_flight") == 0 and admission.get("queued") == 0
            and admission.get("reserved_tokens_in_flight") == 0
            and health.get("abort_pending") == 0
            and active_idle)
    if not idle or not info.get("instance_id"):
        raise RuntimeError("gateway or engine did not reach the idle state")
    return {"idle": idle, "instance_id": info["instance_id"],
            "engine_pid": info.get("process_id"), "admission": admission,
            "active": active, "abort_pending": health.get("abort_pending")}


async def _record_native_parity(folder: Path, attempt: Path, service, cases: list[dict]) -> dict:
    """Check local token vectors against the live engine tokenizer.

    Flow: Frozen cases supplied → Call native tokenizer → Compare counts and IDs → Save or return parity
    If tokenization differs: Raise ValueError
    """
    vectors_path = folder / "inputs" / "native-token-vectors.json"
    results = {}
    async with httpx.AsyncClient(timeout=10.0, trust_env=False) as client:
        for index, case in enumerate(cases, 1):
            native = await _native_tokenize(service, case["prompt"], client)
            expected = case["prompt_token_ids"]
            results[case["case_id"]] = native["tokens"]
            differs = native["count"] != len(expected) or native["tokens"] != expected
            if index % 16 == 0 or index == len(cases) or differs:
                _atomic_json(attempt / "native-token-vectors.partial.json", results)
            if differs:
                raise ValueError(f"native tokenizer differs for {case['case_id']}")
    if vectors_path.exists():
        if _read_json(vectors_path) != results:
            raise ValueError("native tokenizer vectors changed between conditions")
    else:
        _atomic_json(vectors_path, results)
    study = _read_json(folder / "study.json")
    study["artifacts"]["native_token_vectors"] = "inputs/native-token-vectors.json"
    study["artifacts"]["native_token_vectors_hash"] = _file_hash(vectors_path)
    study["tokenizer_parity"] = "passed"
    _atomic_json(folder / "study.json", study)
    return {"case_count": len(results), "tokens_per_case": 1024,
            "sha256": _file_hash(vectors_path)}


def _first_token_difference(left: list[int], right: list[int]) -> dict | None:
    for index, (old, new) in enumerate(zip(left, right)):
        if old != new:
            return {"position": index, "baseline_token": old, "candidate_token": new}
    if len(left) != len(right):
        index = min(len(left), len(right))
        return {"position": index, "baseline_token": left[index] if len(left) > index else None,
                "candidate_token": right[index] if len(right) > index else None}
    return None


def _classify_failure(error: BaseException) -> str:
    message = str(error).casefold()
    if any(word in message for word in ("power", "temperature", "thermal", "memory limit",
                                         "sensor", "port", "gpu compute process", "disk")):
        return "environment_blocked"
    if isinstance(error, TimeoutError) or "timed out" in message or "timeout" in message:
        return "support_unverified"
    if any(word in message for word in ("ngram", "speculative", "scheduler", "mamba", "state", "graph")):
        return "unsupported"
    return "failed"


def _support_case_results(rows: list[dict]) -> dict[str, dict]:
    return {row["case_id"]: row for row in rows}


async def _support_trial(folder: Path, label: str, attempt: Path, record: dict,
                         config: dict, baseline: dict | None) -> dict:
    """Start one condition and exercise native token and speculative behavior.

    Flow: Persist attempt → Check support gates → Start one service → Probe decoding → Clean up → Return evidence
    """
    study = _read_json(folder / "study.json")
    service_path, _, condition = _condition_paths(folder, study, label)
    corpus = _read_json(folder / study["artifacts"]["cases"])
    unique_cases = list({case["case_id"]: case for group in corpus.values() for case in group}.values())
    stop, ready_event = asyncio.Event(), asyncio.Event()
    service = load_service_config(service_path)
    watcher = asyncio.create_task(_run_sample_watch(stop, attempt, service, config,
                                                     ready_event=ready_event))
    processes = {}
    evidence = {"condition": label, "status": "running", "started_utc": _utc_now(),
                "process_groups": record["process_groups"], "tokenizer_parity": None,
                "readback": None, "probe_results": {}, "counters": None, "idle": None,
                "failure": None}
    try:
        processes, service = await _start_owned(folder, attempt, service_path, config,
                                                record=record)
        launch_at = time.monotonic()
        readiness = asyncio.create_task(_wait_ready(service, processes, config["startup_timeout_s"]))
        instance_id = await _watcher_or_task(readiness, watcher)
        ready_event.set()
        evidence["startup_to_ready_s"] = time.monotonic() - launch_at
        control = _bounded_get(f"http://127.0.0.1:{service.model['port']}/_control/info")
        engine_pid = control.get("process_id")
        if (type(engine_pid) is not int or engine_pid <= 0
                or control.get("instance_id") != instance_id
                or control.get("engine_version") != config["engine_version"]):
            raise RuntimeError("ready engine identity or process identifier is invalid")
        evidence["engine_instance_id"] = instance_id
        evidence["readback"] = _verify_readback(service, engine_pid, condition)
        evidence["mamba_cache_mode"] = "none (pinned CacheConfig default; prefix caching disabled)"
        evidence["tokenizer_parity"] = await _record_native_parity(folder, attempt, service, unique_cases)
        warm = await _native_completion(service, corpus["warmup"][0], config["request_timeout_s"])
        if not warm["completion_token_ids"]:
            raise RuntimeError("support warmup returned no output tokens")
        before = await _metric_snapshot(service_path)

        async def complete(case):
            try:
                return await asyncio.wait_for(
                    _native_completion(service, case, config["request_timeout_s"]),
                    timeout=config["request_timeout_s"] + 5)
            except Exception as error:
                return {"case_id": case["case_id"], "error": f"{type(error).__name__}: {error}"[:512]}

        probes = corpus["support"]
        sequential = []
        for case in probes:
            sequential.append(await complete(case))
            evidence["probe_results"]["sequential"] = list(sequential)
        concurrent = await asyncio.gather(*(complete(case) for case in probes))
        evidence["probe_results"]["concurrency_8"] = concurrent
        evidence["probe_results"]["parity_repeats"] = {}
        if baseline is None:
            for case in probes:
                repeats = []
                for _ in range(2):
                    repeats.append(await complete(case))
                    evidence["probe_results"]["parity_repeats"][case["case_id"]] = list(repeats)
                evidence["probe_results"]["sequential_repeats"] = evidence["probe_results"].get(
                    "sequential_repeats", []) + repeats
        after = await _metric_snapshot(service_path)
        counters = speculative_deltas(before, after, instance_id)
        evidence.update(counters=counters, native_metrics_before=before,
                        native_metrics_after=after)
        differences = []
        baseline_self_differences = []
        if baseline is None:
            sequential_rows = _support_case_results(evidence["probe_results"]["sequential"])
            repeats_by_case = evidence["probe_results"]["parity_repeats"]
            for case_id, original in sequential_rows.items():
                for repeat_index, repeated in enumerate(repeats_by_case.get(case_id, []), 1):
                    mismatch = _first_token_difference(
                        original.get("completion_token_ids", []),
                        repeated.get("completion_token_ids", []))
                    if mismatch:
                        baseline_self_differences.append({"case_id": case_id,
                                                          "repeat": repeat_index, **mismatch})
        if baseline is not None:
            for mode in ("sequential", "concurrency_8"):
                base_rows = _support_case_results(baseline["probe_results"][mode])
                for candidate_row in evidence["probe_results"][mode]:
                    base_row = base_rows.get(candidate_row["case_id"])
                    if base_row is None or base_row.get("error") or candidate_row.get("error"):
                        differences.append({"case_id": candidate_row["case_id"], "mode": mode,
                                            "reason": "baseline or candidate probe failed"})
                        continue
                    difference = _first_token_difference(
                        base_row["completion_token_ids"], candidate_row["completion_token_ids"])
                    if difference:
                        differences.append({"case_id": candidate_row["case_id"], "mode": mode,
                                            **difference, "baseline_text": base_row.get("text"),
                                            "candidate_text": candidate_row.get("text")})
            if differences and not baseline.get("baseline_self_differences"):
                case_ids = sorted({row["case_id"] for row in differences})
                support_by_id = {case["case_id"]: case for case in probes}
                repeated_rows = {}
                for case_id in case_ids:
                    repeated_rows[case_id] = []
                    for repeat_index in range(1, 3):
                        repeated = await complete(support_by_id[case_id])
                        repeated["repeat"] = repeat_index
                        repeated_rows[case_id].append(repeated)
                        evidence["probe_results"]["parity_repeats"][case_id] = list(repeated_rows[case_id])
                evidence["probe_results"]["candidate_repeats"] = repeated_rows
        evidence["token_differences"] = differences
        evidence["baseline_self_differences"] = baseline_self_differences
        probe_rows = [row for mode in ("sequential", "concurrency_8")
                      for row in evidence["probe_results"].get(mode, [])]
        for repeated in evidence["probe_results"].get("parity_repeats", {}).values():
            probe_rows.extend(repeated)
        for repeated in evidence["probe_results"].get("candidate_repeats", {}).values():
            probe_rows.extend(repeated)
        failed = any(row.get("error") or not row.get("completion_token_ids")
                     for row in probe_rows)
        candidate = condition.get("candidate_draft_tokens")
        evidence["status"] = "passed" if not failed else "support_unverified"
        if baseline is None and baseline_self_differences:
            evidence["status"], evidence["failure"] = (
                "support_unverified", "baseline greedy probes did not repeat their token sequences")
        if candidate is not None and evidence["status"] == "passed":
            if counters.get("draft_tokens") is None or counters["draft_tokens"]["total"] <= 0:
                evidence["status"], evidence["failure"] = "support_unverified", "native draft-token counter did not increase"
            elif differences:
                evidence["status"], evidence["failure"] = "token_parity_unverified", "candidate token sequence differs from baseline"
        evidence["rejection_observed_in_support"] = bool(
            candidate is not None
            and type(counters.get("rejected_draft_tokens")) in (int, float)
            and math.isfinite(counters["rejected_draft_tokens"])
            and counters["rejected_draft_tokens"] > 0)
        evidence["idle"] = _idle_state(service)
        if evidence["idle"].get("instance_id") != instance_id:
            raise RuntimeError("engine identity changed before support cleanup")
    except BaseException as error:
        evidence["status"] = _classify_failure(error)
        evidence["failure"] = f"{type(error).__name__}: {error}"[:512]
        if isinstance(error, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise
    finally:
        stop.set()
        if not watcher.done():
            try:
                await watcher
            except BaseException as error:
                evidence["status"] = "environment_blocked"
                evidence["failure"] = evidence["failure"] or f"safety sample failed: {type(error).__name__}: {error}"[:512]
        elif watcher.exception() is not None:
            evidence["status"] = "environment_blocked"
            evidence["failure"] = evidence["failure"] or f"safety sample failed: {watcher.exception()}"[:512]
        evidence["cleanup"] = await _stop_owned(attempt, record, processes)
        if evidence["cleanup"].get("status") != "completed":
            evidence["status"] = "failed"
            evidence["failure"] = evidence["failure"] or "support service cleanup failed"
        record.update(status=evidence["status"], finished_utc=_utc_now(),
                      failure=evidence["failure"], engine_instance_id=evidence.get("engine_instance_id"),
                      cleanup=evidence.get("cleanup", record.get("cleanup")))
        _atomic_json(attempt / "support.json", evidence)
        _log_attempt(attempt, record)
    return evidence


def collect_support(study_dir: str | Path) -> dict:
    """Check baseline and the three draft lengths on the pinned setup.

    Flow: Lock study → Recover interrupted attempts → Run conditions sequentially → Save support states → Return summary
    If baseline support fails: Stop candidate checks
    """
    folder = _resolve(study_dir)
    _check_source_vectors(folder)
    config = _study_config(folder)
    with _study_lock(folder):
        study = _read_json(folder / "study.json")
        study["recovery"] = _recover_interrupted(folder, study)
        results = {}
        for label in ("baseline", "ngram-k1", "ngram-k2", "ngram-k4"):
            _check_source_vectors(folder)
            if label != "baseline" and results.get("baseline", {}).get("status") != "passed":
                break
            attempt, record = _new_attempt(folder / "support", "support", label)
            record["condition"] = label
            _log_attempt(attempt, record)
            study.setdefault("support_attempts", []).append(str(attempt.relative_to(folder)))
            study["candidate_support"][label] = "running"
            _atomic_json(folder / "study.json", study)
            evidence = asyncio.run(_support_trial(folder, label, attempt, record, config,
                                                  results.get("baseline")))
            results[label] = evidence
            study = _read_json(folder / "study.json")
            study["candidate_support"][label] = evidence["status"]
            if label != "baseline":
                study.setdefault("support_rejected_draft_tokens", {})[label] = (
                    (evidence.get("counters") or {}).get("rejected_draft_tokens"))
            if evidence["status"] != "passed":
                study["status"] = "support-incomplete"
            _atomic_json(folder / "study.json", study)
        study = _read_json(folder / "study.json")
        candidate_statuses = [study["candidate_support"].get(name)
                              for name in ("ngram-k1", "ngram-k2", "ngram-k4")]
        if study["candidate_support"].get("baseline") != "passed":
            study["status"] = "support-incomplete"
        elif all(status == "passed" for status in candidate_statuses):
            study["status"] = "support-passed"
        elif all(status not in ("pending", "running") for status in candidate_statuses):
            study["status"] = "support-partial" if _passed_candidates(study) else "support-incomplete"
        _atomic_json(folder / "study.json", study)
        return {"study": str(folder), "candidate_support": study["candidate_support"],
                "attempts": {name: item["status"] for name, item in results.items()}}


def _runner_case(case: dict) -> dict:
    """Keep frozen tokenizer evidence out of the benchmark's explicit-case schema."""
    return {name: case[name] for name in ("case_id", "prompt", "max_tokens", "priority")}


async def _warm_cell(service_path: Path, cases: list[dict], concurrency: int,
                     attempt: Path, cell: str, timeout_s: float) -> list[dict]:
    """Warm one workload through two disjoint concurrency waves.

    Flow: Warm cases and concurrency supplied → Run two complete waves → Save request records → Return rows
    If any warmup request fails: Raise RuntimeError
    """
    service = load_service_config(service_path)
    selected = cases[:2 * concurrency]
    if len(selected) != 2 * concurrency:
        raise ValueError("warmup corpus does not contain two full waves")
    cfg = load_experiment_config({
        "service_config": str(service_path), "endpoint": "gateway", "mode": "closed_loop",
        "concurrency": concurrency, "max_outstanding": concurrency,
        "duration_s": 60.0, "max_requests": len(selected), "request_timeout_s": timeout_s,
        "warmup_requests": 0, "sample_interval_s": 0.5, "seed": 42,
        "output_dir": str(attempt / "warmup-runs" / cell),
        "workload": {"cases": [_runner_case(case) for case in selected]},
    })
    client = BenchmarkClient(cfg, f"idea12-warm-{cell}-{uuid.uuid4().hex[:8]}")
    rows = []
    try:
        await client.open()
        for start in (0, concurrency):
            wave = selected[start:start + concurrency]
            result = await asyncio.gather(*(client.send(case, time.monotonic(), warmup=True)
                                             for case in wave))
            rows.extend(result)
            if any(row.outcome != "completed" for row in result):
                raise RuntimeError("warmup wave contains an incomplete request")
    finally:
        await client.close()
    warmup_dir = attempt / "warmup-runs" / cell
    warmup_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(warmup_dir / "requests.jsonl", [vars(row) for row in rows])
    return [vars(row) for row in rows]


def _run_config(service_path: Path, output: Path, cases: list[dict], concurrency: int,
                count: int, timeout_s: float, config: dict) -> dict:
    return load_experiment_config({
        "service_config": str(service_path), "endpoint": "gateway", "mode": "closed_loop",
        "concurrency": concurrency, "max_outstanding": concurrency,
        "duration_s": float(config["cell_timeout_s"]), "max_requests": count,
        "request_timeout_s": timeout_s,
        "warmup_requests": 0, "sample_interval_s": 0.5, "seed": 42,
        "output_dir": str(output), "allow_software_thermal_slowdown": True,
        "thresholds": {"max_error_fraction": 1.0, "min_error_samples": 1,
                       "max_gpu_memory_fraction": config["max_gpu_memory_fraction"],
                       "max_gpu_temperature_c": config["max_temperature_c"]},
        "workload": {"cases": [_runner_case(case) for case in cases]},
    })


async def _run_cell(folder: Path, service_path: Path, attempt: Path, name: str,
                    workload: list[dict], warmup_cases: list[dict],
                    concurrency: int, count: int, timeout_s: float,
                    engine_instance_id: str, config: dict) -> dict:
    """Warm and measure one fixed workload cell through the gateway runner.

    Flow: Warm disjoint cases → Run checked closed-loop workload → Check raw records and usage → Return cell evidence
    """
    cell_dir = attempt / "cells" / name
    cell_dir.mkdir(parents=True, exist_ok=False)
    warm = await _warm_cell(service_path, warmup_cases, concurrency, attempt, name, timeout_s)
    run_dir = await asyncio.wait_for(
        run_experiment(_run_config(service_path, cell_dir, workload, concurrency,
                                   count, timeout_s, config)),
        timeout=config["cell_timeout_s"],
    )
    run_dir = Path(run_dir).resolve()
    if not _inside(run_dir, folder.resolve()):
        raise ValueError("benchmark run escaped the study artifact directory")
    manifest = _read_json(run_dir / "manifest.json")
    rows = _read_jsonl(run_dir / "requests.jsonl")
    samples = _read_jsonl(run_dir / "samples.jsonl")
    expected = {case["case_id"] for case in workload}
    observed = {row.get("case_id") for row in rows if not row.get("warmup")}
    valid = (manifest.get("run_status") == "completed" and manifest.get("stop_reason") is None
             and len(rows) == count and observed == expected
             and all(row.get("outcome") == "completed" and row.get("prompt_tokens") == 1024
                     and type(row.get("completion_tokens")) is int for row in rows))
    if not valid:
        raise RuntimeError(f"cell {name} did not complete every planned request with native usage")
    if not samples:
        raise RuntimeError(f"cell {name} has no GPU safety samples")
    for sample in samples:
        _condition_controls({"power": {"line_status": "online"}, "gpu": sample}, config)
    sample_times = [row.get("time_monotonic_s") for row in samples]
    if (any(type(value) not in (int, float) or not math.isfinite(value)
            for value in sample_times)
            or any(right <= left for left, right in zip(sample_times, sample_times[1:]))):
        raise RuntimeError(f"cell {name} has invalid GPU sample timestamps")
    sample_gaps = [right - left for left, right in zip(sample_times, sample_times[1:])]
    if any(gap > 2.0 for gap in sample_gaps):
        raise RuntimeError(f"cell {name} has a GPU safety sample gap over two seconds")
    measurement = manifest.get("measurement", {})
    before, after = measurement.get("engine_metrics_before"), measurement.get("engine_metrics_after")
    counters = speculative_deltas(before, after, engine_instance_id)
    return {"name": name, "run_dir": str(run_dir.relative_to(folder)),
            "request_count": len(rows), "warmup_count": len(warm),
            "case_ids": sorted(expected), "created_utc": _utc_now(),
            "engine_instance_id": engine_instance_id,
            "native_metrics_before": before, "native_metrics_after": after,
            "speculative_counters": counters,
            "gpu_samples": {"count": len(samples), "first_monotonic_s": min(sample_times),
                            "last_monotonic_s": max(sample_times),
                            "max_temperature_c": max(row["temp_c"] for row in samples),
                            "peak_memory_mib": max(row["used_mib"] for row in samples),
                            "software_thermal_slowdown_count": sum(
                                row.get("software_thermal_slowdown") is True for row in samples),
                            "software_power_cap_count": sum(
                                row.get("software_power_cap") is True for row in samples),
                            "hardware_thermal_slowdown_count": sum(
                                row.get("hardware_thermal_slowdown") is True for row in samples),
                            "sample_gaps_s": [round(gap, 3) for gap in sample_gaps]}}


def _percentile(values: list[float | None], quantile: int) -> float | None:
    known = sorted(float(value) for value in values if value is not None)
    if not known:
        return None
    return known[max(0, math.ceil(quantile / 100 * len(known)) - 1)]


async def _guarded_cell(coro, watcher: asyncio.Task):
    task = asyncio.create_task(coro)
    done, _ = await asyncio.wait((task, watcher), return_when=asyncio.FIRST_COMPLETED)
    if watcher in done:
        try:
            watcher.result()
        except BaseException:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            raise
        if not task.done():
            raise RuntimeError("power or readiness sampler stopped before the cell ended")
    return task.result()


async def _power_admission_watch(stop: asyncio.Event, attempt: Path, service, config: dict) -> list[dict]:
    """Sample power and gateway readiness during runner-owned GPU sampling.

    Flow: Start watch → Record ten-second power and one-second health → Stop on failure → Return sample counts
    If power or readiness fails: Raise RuntimeError
    """
    return await _run_sample_watch(stop, attempt, service, config, include_gpu=False)


async def _run_cells(folder: Path, label: str, attempt: Path, record: dict,
                     config: dict, cells: list[tuple[str, str, int, int]],
                     expected_pair_temperature: float | None = None) -> dict:
    """Run fixed cells under one owned engine and persist partial results.

    Flow: Start owned service → Check settings → Warm and measure cells → Check idle state → Stop service → Return evidence
    """
    study = _read_json(folder / "study.json")
    service_path, _, condition = _condition_paths(folder, study, label)
    corpus = _read_json(folder / study["artifacts"]["cases"])
    processes, service = {}, load_service_config(service_path)
    evidence = {"condition": label, "status": "running", "cells": [], "failure": None,
                "started_utc": _utc_now(), "process_groups": record["process_groups"]}
    startup_stop, ready_event = asyncio.Event(), asyncio.Event()
    startup_watch = asyncio.create_task(_run_sample_watch(
        startup_stop, attempt, service, config, ready_event=ready_event))
    try:
        processes, service = await _start_owned(folder, attempt, service_path, config,
                                                expected_pair_temperature, record=record)
        ready_task = asyncio.create_task(_wait_ready(service, processes, config["startup_timeout_s"]))
        launch_monotonic = _read_json(attempt / "attempt.json").get("launch_monotonic_s")
        instance_id = await _watcher_or_task(ready_task, startup_watch)
        ready_event.set()
        startup_stop.set()
        await startup_watch
        evidence["startup_to_ready_s"] = time.monotonic() - launch_monotonic if launch_monotonic else None
        preflight_evidence = _read_json(attempt / "preflight.json")
        evidence["pair_start_temp_c"] = preflight_evidence["host_before"]["gpu"]["temp_c"]
        control = _bounded_get(f"http://127.0.0.1:{service.model['port']}/_control/info")
        engine_pid = control.get("process_id")
        if (type(engine_pid) is not int or control.get("instance_id") != instance_id
                or control.get("engine_version") != config["engine_version"]):
            raise RuntimeError("ready engine identity is invalid")
        evidence["engine_instance_id"] = instance_id
        evidence["readback"] = _verify_readback(service, engine_pid, condition)
        evidence["startup_metrics"] = await _metric_snapshot(service_path)
        if "mamba_cache_mode" in service.model:
            raise RuntimeError("Idea 12 service must use the pinned Mamba cache mode default")
        evidence["mamba_cache_mode"] = "none (pinned CacheConfig default)"
        initial = await _host_gate(config)
        evidence["host_before"] = initial
        power_stop = asyncio.Event()
        watcher = asyncio.create_task(_power_admission_watch(power_stop, attempt, service, config))
        for name, group, concurrency, count in cells:
            workload = corpus[group][:count]
            warm_group = "warmup"
            warm_cases = [case for case in corpus[warm_group]
                          if case["case_id"].startswith(f"warmup-{group}-")]
            result = await _guarded_cell(
                _run_cell(folder, service_path, attempt, name, workload, warm_cases,
                          concurrency, count, config["request_timeout_s"], instance_id,
                          config), watcher)
            result["idle_after_cell"] = _idle_state(service)
            if result["idle_after_cell"].get("instance_id") != instance_id:
                raise RuntimeError("engine identity changed after a measured cell")
            evidence["cells"].append(result)
            _log_attempt(attempt, {**record, "progress": evidence})
            if watcher.done():
                watcher.result()
        power_stop.set()
        try:
            evidence["safety_watch"] = await watcher
        except BaseException as error:
            evidence["status"] = "environment_blocked"
            evidence["failure"] = f"power or readiness sample failed: {type(error).__name__}: {error}"[:512]
            raise
        watch_groups = evidence["safety_watch"]
        if (not isinstance(watch_groups, list) or len(watch_groups) != 1
                or not watch_groups[0].get("power") or not watch_groups[0].get("admission")):
            raise RuntimeError("power and readiness watchers did not save required samples")
        if any(row.get("line_status") != "online" for row in watch_groups[0]["power"]):
            raise RuntimeError("power watcher recorded an offline or unknown state")
        if any(row.get("ready") is not True for row in watch_groups[0]["admission"]):
            raise RuntimeError("readiness watcher recorded an unhealthy gateway")
        evidence["idle"] = _idle_state(service)
        if evidence["idle"].get("instance_id") != instance_id:
            raise RuntimeError("engine identity changed before service shutdown")
        evidence["status"] = "completed"
    except BaseException as error:
        if evidence["status"] == "running":
            evidence["status"] = _classify_failure(error)
        evidence["failure"] = evidence["failure"] or f"{type(error).__name__}: {error}"[:512]
        if isinstance(error, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise
    finally:
        startup_stop.set()
        if not startup_watch.done():
            try:
                await startup_watch
            except BaseException as error:
                evidence["status"] = "environment_blocked"
                evidence["failure"] = evidence["failure"] or f"startup sampler failed: {type(error).__name__}: {error}"[:512]
        if "power_stop" in locals():
            power_stop.set()
        if "watcher" in locals() and not watcher.done():
            try:
                await watcher
            except BaseException as error:
                evidence["status"] = "environment_blocked"
                evidence["failure"] = evidence["failure"] or f"watcher failed: {type(error).__name__}: {error}"[:512]
        evidence["cleanup"] = await _stop_owned(attempt, record, processes)
        if evidence["cleanup"].get("status") != "completed":
            evidence["status"] = "failed"
            evidence["failure"] = evidence["failure"] or "service cleanup failed"
        evidence["finished_utc"] = _utc_now()
        _atomic_json(attempt / "study-attempt.json", evidence)
        record.update(status=evidence["status"], finished_utc=evidence["finished_utc"],
                      failure=evidence["failure"], engine_instance_id=evidence.get("engine_instance_id"),
                      cleanup=evidence.get("cleanup", record.get("cleanup")))
        _log_attempt(attempt, record)
    return evidence


def screen_lengths(study_dir: str | Path) -> dict:
    """Screen baseline and draft lengths one request at a time.

    Flow: Check passing support → Lock study → Run fixed copy and ordinary screens → Save ranked choice → Return evidence
    If matched generated work cannot rank candidates: Select length two as unranked
    """
    folder = _resolve(study_dir)
    _check_source_vectors(folder)
    config = _study_config(folder)
    with _study_lock(folder):
        study = _read_json(folder / "study.json")
        supported_candidates = _eligible_candidates(study)
        if study["candidate_support"].get("baseline") != "passed" or not supported_candidates:
            raise RuntimeError("baseline and at least one policy-eligible candidate must pass support before screening")
        study["recovery"] = _recover_interrupted(folder, study)
        screening = []
        screened_conditions = ["baseline", *supported_candidates]
        for label in screened_conditions:
            _check_source_vectors(folder)
            attempt, record = _new_attempt(folder / "screening", "screen", label)
            study.setdefault("screening_attempts", []).append(str(attempt.relative_to(folder)))
            _atomic_json(folder / "study.json", study)
            cells = [(f"{group}-screen", group, 1, 8) for group in ("copy", "ordinary")]
            evidence = asyncio.run(_run_cells(folder, label, attempt, record, config, cells))
            screening.append({"condition": label, "attempt": str(attempt.relative_to(folder)),
                              "status": evidence["status"], "cells": evidence["cells"],
                              "failure": evidence["failure"]})
            if evidence["status"] != "completed":
                break
        baseline_rows = {}
        for item in screening:
            if item["condition"] == "baseline" and item["status"] == "completed":
                for cell in item["cells"]:
                    baseline_rows[cell["name"]] = _read_jsonl(folder / cell["run_dir"] / "requests.jsonl")
        scores = {}
        for item in screening:
            if not item["condition"].startswith("ngram-") or item["status"] != "completed":
                continue
            candidate = {}
            for cell in item["cells"]:
                rows = _read_jsonl(folder / cell["run_dir"] / "requests.jsonl")
                base = {row["case_id"]: row for row in baseline_rows.get(cell["name"], [])}
                matched = [row for row in rows if row.get("case_id") in base
                           and row.get("completion_tokens") == base[row["case_id"]].get("completion_tokens")
                           and row.get("prompt_tokens") == base[row["case_id"]].get("prompt_tokens")]
                candidate[cell["name"]] = {
                    "matched_cases": len(matched),
                    "matched_total_ms_p50": _percentile([row["total_ms"] for row in matched], 50),
                    "ordinary_all_work_p50": _percentile([row["total_ms"] for row in rows], 50),
                }
            scores[item["condition"]] = candidate
        screen_rejections = {
            item["condition"]: [
                (cell.get("speculative_counters") or {}).get("rejected_draft_tokens")
                for cell in item.get("cells", [])
            ]
            for item in screening if item["condition"].startswith("ngram-")
        }
        study = _read_json(folder / "study.json")
        rejection_coverage = _rejection_coverage(
            study.get("support_rejected_draft_tokens", {}), screen_rejections)
        screening_complete = len(screening) == len(screened_conditions) and all(
            item["status"] == "completed" for item in screening)
        selection = _screening_selection(scores, supported_candidates,
                                         screening_complete, rejection_coverage)
        exploratory = study.get("scope_decision", {}).get("token_parity_policy") == "exploratory_measure_only"
        selection["token_equivalence"] = (
            "unverified; screening is exploratory only" if exploratory else "support-gated"
        )
        if exploratory:
            selection["reason"] = (
                "exploratory ranking by matched-work copy latency; output token equivalence is unverified"
                if selection.get("condition") else selection.get("reason")
            )
        selected = selection["condition"]
        study = _read_json(folder / "study.json")
        study["screening"] = screening
        study["screening_scores"] = scores
        study["screening_rejected_draft_tokens"] = screen_rejections
        study["rejection_coverage"] = rejection_coverage
        study["selected_candidate"] = selected
        study["screening_selection"] = selection
        study["status"] = (("exploratory-screened" if exploratory else "screened")
                            if screening_complete and selected is not None
                            else "screening-unverified" if screening_complete
                            else "screening-incomplete")
        _atomic_json(folder / "study.json", study)
        _atomic_json(folder / "screening" / "selection.json", selection)
        return selection


def _pair_temperature(folder: Path, study: dict, leg: dict) -> float | None:
    for other in study.get("performance_legs", []):
        if other.get("pair") != leg.get("pair") or other.get("leg_id") == leg.get("leg_id"):
            continue
        if other.get("status") != "completed" or not other.get("attempt"):
            continue
        raw_dir = folder / other["attempt"]
        path = raw_dir.resolve() / "study-attempt.json"
        if (_has_symlink_component(raw_dir, folder.resolve())
                or not _inside(path, folder.resolve()) or not path.is_file()):
            raise ValueError("paired attempt evidence is missing or escaped the study")
        temperature = _read_json(path).get("pair_start_temp_c")
        if type(temperature) not in (int, float) or not math.isfinite(temperature):
            raise ValueError("paired attempt has no valid starting temperature")
        return temperature
    return None


def collect_performance(study_dir: str | Path) -> dict:
    """Collect the saved A/A control and three varied-order A/B pairs.

    Flow: Check support and screening → Lock study → Recover owned groups → Collect pending legs in order → Return status
    If a leg fails: Preserve it and stop before the next leg
    """
    folder = _resolve(study_dir)
    _check_source_vectors(folder)
    config = _study_config(folder)
    with _study_lock(folder):
        study = _read_json(folder / "study.json")
        exploratory = study.get("scope_decision", {}).get("token_parity_policy") == "exploratory_measure_only"
        allowed_statuses = {"screened", "performance-incomplete"}
        if exploratory:
            allowed_statuses.update({"exploratory-screened", "exploratory-performance-incomplete"})
        if not study.get("selected_candidate") or study.get("status") not in allowed_statuses:
            raise RuntimeError("support and screening must finish before performance collection")
        selected_support = study["candidate_support"].get(study["selected_candidate"])
        allowed_selected_support = {"passed"}
        if exploratory:
            allowed_selected_support.add("token_parity_unverified")
        if (study["candidate_support"].get("baseline") != "passed"
                or selected_support not in allowed_selected_support):
            raise RuntimeError("baseline and selected candidate must pass the frozen support policy")
        study["recovery"] = _recover_interrupted(folder, study)
        _atomic_json(folder / "study.json", study)
        cells = [("copy-sequential", "copy", 1, 16),
                 ("ordinary-sequential", "ordinary", 1, 16),
                 ("copy-concurrent", "copy", 8, 32),
                 ("ordinary-concurrent", "ordinary", 8, 32)]
        result = []
        for leg in study["performance_legs"]:
            if leg["status"] == "completed":
                continue
            _check_source_vectors(folder)
            study = _read_json(folder / "study.json")
            leg = next(item for item in study["performance_legs"] if item["leg_id"] == leg["leg_id"])
            label = "baseline" if leg["condition"] == "A" else study["selected_candidate"]
            expected_temp = _pair_temperature(folder, study, leg)
            attempt, record = _new_attempt(folder / "performance", leg["leg_id"], label)
            record.update(leg_id=leg["leg_id"], pair=leg["pair"], order=leg["order"])
            _log_attempt(attempt, record)
            leg["attempts"].append(str(attempt.relative_to(folder)))
            leg["status"] = "running"
            study["status"] = ("exploratory-performance-incomplete" if exploratory
                                else "performance-incomplete")
            _atomic_json(folder / "study.json", study)
            evidence = asyncio.run(_run_cells(folder, label, attempt, record, config,
                                              cells, expected_temp))
            result.append({"leg_id": leg["leg_id"], "condition": leg["condition"],
                           "attempt": str(attempt.relative_to(folder)),
                           "status": evidence["status"], "failure": evidence["failure"]})
            study = _read_json(folder / "study.json")
            saved_leg = next(item for item in study["performance_legs"]
                             if item["leg_id"] == leg["leg_id"])
            saved_leg["status"] = evidence["status"]
            saved_leg["attempt"] = str(attempt.relative_to(folder)) if evidence["status"] == "completed" else None
            if evidence["status"] == "completed":
                saved_leg["engine_instance_id"] = evidence.get("engine_instance_id")
                saved_leg["pair_start_temp_c"] = evidence.get("pair_start_temp_c")
            _atomic_json(folder / "study.json", study)
            if evidence["status"] != "completed":
                break
        study = _read_json(folder / "study.json")
        study["status"] = (("exploratory-performance-complete" if exploratory else "performance-complete") if all(
            leg["status"] == "completed" for leg in study["performance_legs"])
            else ("exploratory-performance-incomplete" if exploratory else "performance-incomplete"))
        _atomic_json(folder / "study.json", study)
        return {"study": str(folder), "status": study["status"], "legs": result,
                "token_equivalence": "unverified; exploratory measurements only" if exploratory
                else "support-gated"}


def _cell_data(folder: Path, attempt: dict, name: str) -> tuple[dict, list[dict], list[dict]]:
    matches = [item for item in attempt.get("cells", []) if item.get("name") == name]
    if len(matches) != 1:
        raise ValueError(f"attempt is missing cell {name}")
    cell = matches[0]
    raw_dir = folder / cell.get("run_dir", "")
    run_dir = raw_dir.resolve()
    if (_has_symlink_component(raw_dir, folder.resolve())
            or not _inside(run_dir, folder.resolve()) or not run_dir.is_dir()):
        raise ValueError("benchmark run path is missing or outside the study")
    manifest = _read_json(run_dir / "manifest.json")
    rows = _read_jsonl(run_dir / "requests.jsonl")
    samples = _read_jsonl(run_dir / "samples.jsonl")
    expected = set(cell.get("case_ids", []))
    observed = [row.get("case_id") for row in rows if not row.get("warmup")]
    if (manifest.get("run_status") != "completed" or len(rows) != cell.get("request_count")
            or len(observed) != len(expected) or set(observed) != expected
            or any(row.get("outcome") != "completed" or row.get("prompt_tokens") != 1024
                   or type(row.get("completion_tokens")) is not int for row in rows)):
        raise ValueError(f"raw run for {name} is incomplete")
    if not samples or len(samples) != cell.get("gpu_samples", {}).get("count"):
        raise ValueError(f"raw GPU samples for {name} are incomplete")
    config = _study_config(folder)
    for sample in samples:
        _condition_controls({"power": {"line_status": "online"}, "gpu": sample}, config)
    return manifest, rows, samples


def _run_summary(manifest: dict, rows: list[dict]) -> dict:
    measured = [row for row in rows if not row.get("warmup")]
    completed = [row for row in measured if row.get("outcome") == "completed"]
    duration = manifest.get("finished_monotonic_s", 0) - manifest.get("started_monotonic_s", 0)
    if type(duration) not in (int, float) or duration <= 0:
        duration = None
    outputs = [row.get("completion_tokens") for row in completed]
    known_outputs = [value for value in outputs if type(value) is int]
    return {
        "requests": len(measured), "completed": len(completed),
        "prompt_tokens": sum(row["prompt_tokens"] for row in completed
                              if type(row.get("prompt_tokens")) is int),
        "completion_tokens": sum(known_outputs) if len(known_outputs) == len(completed) else None,
        "completion_token_coverage": {"known": len(known_outputs), "completed": len(completed)},
        "window_s": duration,
        "requests_per_s": len(completed) / duration if duration else None,
        "output_tokens_per_s": (sum(known_outputs) / duration
                                if duration and len(known_outputs) == len(completed) else None),
        "total_ms_p50": _percentile([row.get("total_ms") for row in completed], 50),
        "total_ms_p90": _percentile([row.get("total_ms") for row in completed], 90),
        "first_output_ms_p50": _percentile([row.get("first_output_ms") for row in completed], 50),
        "first_output_ms_p90": _percentile([row.get("first_output_ms") for row in completed], 90),
        "max_chunk_gap_ms_p90": _percentile([
            max(row.get("chunk_gaps_ms") or [0]) for row in completed], 90),
    }


def _metric_delta(old: float | None, new: float | None) -> float | None:
    return new - old if old is not None and new is not None else None


def _paired_cell(folder: Path, a_attempt: dict, b_attempt: dict, name: str) -> dict:
    a_manifest, a_rows, a_samples = _cell_data(folder, a_attempt, name)
    b_manifest, b_rows, b_samples = _cell_data(folder, b_attempt, name)
    a_values, b_values = _run_summary(a_manifest, a_rows), _run_summary(b_manifest, b_rows)
    a_by_id = {row["case_id"]: row for row in a_rows if not row.get("warmup")}
    b_by_id = {row["case_id"]: row for row in b_rows if not row.get("warmup")}
    token_pairs = [
        (a_by_id[case_id], b_by_id[case_id])
        for case_id in sorted(a_by_id.keys() & b_by_id.keys())
        if type(a_by_id[case_id].get("prompt_tokens")) is int
        and a_by_id[case_id].get("prompt_tokens") == b_by_id[case_id].get("prompt_tokens")
        and type(a_by_id[case_id].get("completion_tokens")) is int
        and a_by_id[case_id].get("completion_tokens") == b_by_id[case_id].get("completion_tokens")
    ]
    a_cell = next(item for item in a_attempt["cells"] if item["name"] == name)
    b_cell = next(item for item in b_attempt["cells"] if item["name"] == name)
    a_counter = speculative_deltas(a_cell.get("native_metrics_before"),
                                   a_cell.get("native_metrics_after"),
                                   a_attempt.get("engine_instance_id"))
    b_counter = speculative_deltas(b_cell.get("native_metrics_before"),
                                   b_cell.get("native_metrics_after"),
                                   b_attempt.get("engine_instance_id"))
    changes = {key: _metric_delta(a_values.get(key), b_values.get(key))
               for key in ("total_ms_p50", "total_ms_p90", "first_output_ms_p50",
                           "first_output_ms_p90", "requests_per_s", "output_tokens_per_s")}
    matched = {
        "case_count": len(token_pairs),
        "total_ms_a_p50": _percentile([old.get("total_ms") for old, _ in token_pairs], 50),
        "total_ms_b_p50": _percentile([new.get("total_ms") for _, new in token_pairs], 50),
        "total_ms_b_minus_a_p50": _metric_delta(
            _percentile([old.get("total_ms") for old, _ in token_pairs], 50),
            _percentile([new.get("total_ms") for _, new in token_pairs], 50)),
        "first_output_ms_a_p50": _percentile([old.get("first_output_ms") for old, _ in token_pairs], 50),
        "first_output_ms_b_p50": _percentile([new.get("first_output_ms") for _, new in token_pairs], 50),
        "completion_tokens_equal": len(token_pairs),
    }
    return {
        "cell": name, "a": a_values, "b": b_values, "candidate_minus_baseline": changes,
        "matched_work": matched,
        "generated_work_difference": {
            "prompt_tokens_b_minus_a": _metric_delta(a_values["prompt_tokens"], b_values["prompt_tokens"]),
            "completion_tokens_b_minus_a": _metric_delta(a_values["completion_tokens"],
                                                          b_values["completion_tokens"]),
        },
        "acceptance": {"baseline": a_counter, "candidate": b_counter},
        "hardware": {
            "baseline": a_cell["gpu_samples"],
            "candidate": b_cell["gpu_samples"],
            "baseline_safety_sample_count": len(a_samples),
            "candidate_safety_sample_count": len(b_samples),
        },
    }


def _load_completed_attempt(folder: Path, leg: dict) -> dict:
    raw_path = folder / leg.get("attempt", "")
    attempt_path = raw_path.resolve()
    if (_has_symlink_component(raw_path, folder.resolve())
            or not _inside(attempt_path, folder.resolve()) or not attempt_path.is_dir()):
        raise ValueError(f"completed leg {leg.get('leg_id')} has no contained attempt")
    evidence = _read_json(attempt_path / "study-attempt.json")
    if (evidence.get("status") != "completed"
            or evidence.get("engine_instance_id") != leg.get("engine_instance_id")
            or evidence.get("pair_start_temp_c") != leg.get("pair_start_temp_c")
            or (evidence.get("cleanup") or {}).get("status") != "completed"
            or evidence.get("idle", {}).get("idle") is not True):
        raise ValueError(f"completed leg {leg.get('leg_id')} has inconsistent attempt identity")
    expected_label = "baseline" if leg.get("condition") == "A" else _read_json(folder / "study.json").get("selected_candidate")
    expected_tokens = None if expected_label == "baseline" else int(expected_label.rsplit("k", 1)[1])
    expected_readback = {
        "speculative_config": None if expected_tokens is None else {
            "method": "ngram", "num_speculative_tokens": expected_tokens,
            "prompt_lookup_min": 2, "prompt_lookup_max": 4},
        "async_scheduling": False, "enable_prefix_caching": False,
    }
    if evidence.get("condition") != expected_label or evidence.get("readback") != expected_readback:
        raise ValueError(f"completed leg {leg.get('leg_id')} has changed engine settings")
    expected_cells = {"copy-sequential", "ordinary-sequential",
                      "copy-concurrent", "ordinary-concurrent"}
    cells = evidence.get("cells", [])
    if (len(cells) != 4 or {cell.get("name") for cell in cells} != expected_cells
            or any(cell.get("engine_instance_id") != evidence.get("engine_instance_id")
                   or cell.get("idle_after_cell", {}).get("idle") is not True
                   or cell.get("idle_after_cell", {}).get("instance_id") != evidence.get("engine_instance_id")
                   for cell in cells)):
        raise ValueError(f"completed leg {leg.get('leg_id')} lacks complete same-engine idle cells")
    return evidence


def compare_study(study_dir: str | Path) -> dict:
    """Rebuild paired comparisons from frozen inputs and raw request records.

    Flow: Check frozen inputs → Load completed legs → Rebuild A/A and A/B evidence → Save comparison → Return result
    If required legs or evidence are missing: Mark the study incomplete
    """
    folder = _resolve(study_dir)
    frozen = _check_source_vectors(folder)
    study = frozen["study"]
    exploratory = study.get("scope_decision", {}).get("token_parity_policy") == "exploratory_measure_only"
    legs = study.get("performance_legs", [])
    expected_ids = [f"leg-{index:02d}-{condition}"
                    for index, condition in enumerate(CONDITION_ORDER, 1)]
    complete = {leg.get("leg_id"): leg for leg in legs if leg.get("status") == "completed"}
    result = {"schema_version": 1, "study_id": study["study_id"],
              "status": "incomplete", "valid": False, "pair_order": CONDITION_ORDER,
              "candidate": study.get("selected_candidate"), "scope": {
                  "scheduler": "synchronous in both conditions",
                  "prefix_caching": "disabled in both conditions",
                  "checkpoint": "original BF16 Qwen3.5-0.8B",
                  "quality_scores": "not measured; generated token work is checked",
              "token_equivalence": ("unverified; exploratory systems characterization only"
                                    if exploratory else "support-gated"),
              "speedup_claim": ("not valid for equivalent-output work"
                                if exploratory else "only interpret with matched generated work"),
              }, "missing_legs": [identity for identity in expected_ids if identity not in complete],
              "pairs": [], "errors": []}
    if not result["missing_legs"]:
        try:
            attempts = {identity: _load_completed_attempt(folder, leg)
                        for identity, leg in complete.items()}
            aa = (attempts["leg-01-A"], attempts["leg-02-A"])
            pair_specs = [
                (1, attempts["leg-03-A"], attempts["leg-04-B"], ["A", "B"]),
                (2, attempts["leg-06-A"], attempts["leg-05-B"], ["B", "A"]),
                (3, attempts["leg-07-A"], attempts["leg-08-B"], ["A", "B"]),
            ]
            cells = ("copy-sequential", "ordinary-sequential", "copy-concurrent", "ordinary-concurrent")
            for cell in cells:
                a_manifest, a_rows, _ = _cell_data(folder, aa[0], cell)
                b_manifest, b_rows, _ = _cell_data(folder, aa[1], cell)
                left, right = _run_summary(a_manifest, a_rows), _run_summary(b_manifest, b_rows)
                left_rows = {row["case_id"]: row for row in a_rows if not row.get("warmup")}
                right_rows = {row["case_id"]: row for row in b_rows if not row.get("warmup")}
                same_work = [case_id for case_id in left_rows.keys() & right_rows.keys()
                             if left_rows[case_id].get("prompt_tokens") == right_rows[case_id].get("prompt_tokens")
                             and left_rows[case_id].get("completion_tokens") == right_rows[case_id].get("completion_tokens")]
                aa_valid = (left_rows.keys() == right_rows.keys()
                            and len(same_work) == len(left_rows))
                result["pairs"].append({
                    "pair": "A/A", "cell": cell, "valid": aa_valid,
                    "baseline_first": left, "baseline_second": right,
                    "matched_case_count": len(same_work),
                    "generated_work_equal": aa_valid,
                    "second_minus_first_p50_ms": _metric_delta(
                        left["total_ms_p50"], right["total_ms_p50"]),
                })
            treatment = []
            for pair_number, old, new, execution_order in pair_specs:
                for cell in cells:
                    row = _paired_cell(folder, old, new, cell)
                    row.update(pair=pair_number, pair_order=execution_order,
                               valid=True)
                    treatment.append(row)
            result["pairs"].extend(treatment)
            for name in cells:
                rows = [item for item in treatment if item["cell"] == name]
                delta_values = {
                    key: [item["candidate_minus_baseline"].get(key) for item in rows]
                    for key in ("total_ms_p50", "requests_per_s", "output_tokens_per_s")
                }
                known_latency = [value for value in delta_values["total_ms_p50"]
                                 if value is not None]
                acceptance = [item["acceptance"]["candidate"].get("acceptance_fraction")
                              for item in rows]
                result.setdefault("summary", {})[name] = {
                    "a_b_total_ms_p50_changes": delta_values["total_ms_p50"],
                    "a_b_total_ms_p50_median": statistics.median(known_latency) if known_latency else None,
                    "a_b_total_ms_p50_range": [min(known_latency), max(known_latency)] if known_latency else None,
                    "throughput_changes": {
                        key: {"changes": values,
                              "median": statistics.median([value for value in values if value is not None])
                              if any(value is not None for value in values) else None,
                              "range": [min(value for value in values if value is not None),
                                        max(value for value in values if value is not None)]
                              if any(value is not None for value in values) else None}
                        for key, values in delta_values.items()
                        if key in ("requests_per_s", "output_tokens_per_s")
                    },
                    "candidate_acceptance_fractions": acceptance,
                    "matched_case_counts": [item["matched_work"]["case_count"] for item in rows],
                }
            control_values = [item["second_minus_first_p50_ms"] for item in result["pairs"]
                              if item["pair"] == "A/A"]
            result["a_a_control"] = {"total_ms_p50_changes": control_values,
                                      "absolute_variation_ms": [abs(value) if value is not None else None
                                                                 for value in control_values]}
            result["valid"] = (len(complete) == len(expected_ids)
                                and all(item.get("valid") is True for item in result["pairs"]))
            result["status"] = "completed" if result["valid"] else "invalid-evidence"
        except (OSError, KeyError, TypeError, ValueError) as error:
            result["errors"].append(f"{type(error).__name__}: {error}"[:512])
            result["status"] = "invalid-evidence"
    study["comparison"] = "comparison.json"
    if result["status"] == "completed":
        study["status"] = ("exploratory-performance-complete" if exploratory
                            else "performance-complete")
    elif result["status"] == "invalid-evidence":
        study["status"] = "invalid-evidence"
    _atomic_json(folder / "study.json", study)
    _atomic_json(folder / "comparison.json", result)
    return result


def _nsys_command(nsys: str, output_base: Path, worker: list[str]) -> list[str]:
    from experiments.profile_request import build_nsys_command

    return build_nsys_command(nsys, output_base, worker, 1)


def _run_nsys(command: list[str], attempt: Path, timeout_s: float = 1200.0) -> int:
    from experiments.profile_request import _run_nsys as run_profile_nsys

    return run_profile_nsys(command, attempt, timeout_s)


def capture_diagnostic(study_dir: str | Path, nsys: str | None = None) -> dict:
    """Capture one warmed sequential request per condition and workload.

    Flow: Check support → Find Nsight Systems → Run four owned captures → Save traces and attribution → Return status
    If profiling tools are unavailable: Save the reason and mark component timing unavailable
    """
    folder = _resolve(study_dir)
    _check_source_vectors(folder)
    study = _read_json(folder / "study.json")
    config = _study_config(folder)
    attempts = []
    try:
        from experiments.profile_request import _export_stats, _nsys_path, _ordered_traces

        nsys_path = _nsys_path(nsys)
        version = subprocess.run([nsys_path, "--version"], cwd=ROOT, capture_output=True,
                                 text=True, timeout=15, check=True)
        nsys_version = (version.stdout or version.stderr).strip()[:512]
    except (OSError, subprocess.SubprocessError, FileNotFoundError) as error:
        record = {"status": "unavailable", "reason": f"{type(error).__name__}: {error}"[:512],
                  "component_timing": None, "created_utc": _utc_now(),
                  "token_equivalence": ("unverified; exploratory systems characterization only"
                                        if study.get("scope_decision", {}).get("token_parity_policy")
                                        == "exploratory_measure_only" else "support-gated")}
        _atomic_json(folder / "diagnostics" / "summary.json", record)
        study["diagnostics"] = "diagnostics/summary.json"
        _atomic_json(folder / "study.json", study)
        return record
    exploratory = study.get("scope_decision", {}).get("token_parity_policy") == "exploratory_measure_only"
    selected_support = study["candidate_support"].get(study.get("selected_candidate"))
    allowed_support = {"passed", "token_parity_unverified"} if exploratory else {"passed"}
    if (study["candidate_support"].get("baseline") != "passed"
            or selected_support not in allowed_support):
        raise RuntimeError("baseline and selected candidate must pass the frozen support policy before profiling")
    with _study_lock(folder):
        study = _read_json(folder / "study.json")
        study["recovery"] = _recover_interrupted(folder, study)
        for label in ("baseline", study["selected_candidate"]):
            for workload in ("copy", "ordinary"):
                attempt, record = _new_attempt(folder / "diagnostics", "profile", f"{label}-{workload}")
                record.update(workload=workload, nsys=nsys_path, nsys_version=nsys_version)
                _log_attempt(attempt, record)
                worker = [config["engine_python"], "-m", "experiments.prompt_lookup", "_profile_worker",
                          "--study-dir", str(folder), "--attempt", str(attempt),
                          "--condition", label, "--workload", workload]
                trace_base = attempt / "idea12-request"
                command = _nsys_command(nsys_path, trace_base, worker)
                record["command"] = command
                record["trace_base"] = str(trace_base.relative_to(folder))
                _log_attempt(attempt, record)
                try:
                    return_code = _run_nsys(command, attempt, 1200.0)
                    traces = _ordered_traces(trace_base)
                    stats = [{"trace": str(trace.relative_to(folder)), "reports": _export_stats(nsys_path, trace)}
                             for trace in traces]
                    worker_path = attempt / "diagnostic.json"
                    worker_result = _read_json(worker_path) if worker_path.is_file() else {}
                    status = "completed" if return_code == 0 and worker_result.get("status") == "completed" and traces else "unavailable"
                    evidence = {"condition": label, "workload": workload, "status": status,
                                "return_code": return_code, "nsys_version": nsys_version,
                                "traces": [str(trace.relative_to(folder)) for trace in traces],
                                "stats": stats, "worker": worker_result,
                                "component_timing": "available only when trace rows identify disjoint host or GPU intervals",
                                "failure": worker_result.get("failure")}
                except (OSError, subprocess.SubprocessError, TimeoutError, RuntimeError) as error:
                    evidence = {"condition": label, "workload": workload, "status": "unavailable",
                                "nsys_version": nsys_version, "component_timing": None,
                                "failure": f"{type(error).__name__}: {error}"[:512]}
                saved_record = _read_json(attempt / "attempt.json")
                if (saved_record.get("process_groups")
                        and ((saved_record.get("cleanup") or {}).get("status") != "completed")):
                    try:
                        saved_record["recovery"] = asyncio.run(
                            stop_recorded_process_groups(saved_record["process_groups"]))
                        saved_record["cleanup"] = {"status": "completed", "recovered": True}
                    except Exception as cleanup_error:
                        saved_record["cleanup"] = {"status": "failed",
                                                   "failure": f"{type(cleanup_error).__name__}: {cleanup_error}"[:512]}
                        evidence["status"] = "unavailable"
                        evidence["failure"] = evidence.get("failure") or "owned profile cleanup failed"
                saved_record.update(status=evidence["status"], finished_utc=_utc_now(),
                                    failure=evidence.get("failure"),
                                    cleanup=saved_record.get("cleanup", {"status": "completed"}))
                _log_attempt(attempt, saved_record)
                _atomic_json(attempt / "diagnostic.json", evidence)
                record.update(status=evidence["status"], finished_utc=_utc_now(),
                              failure=evidence.get("failure"))
                _log_attempt(attempt, record)
                attempts.append({"attempt": str(attempt.relative_to(folder)), **evidence})
        result = {"status": "completed" if all(item["status"] == "completed" for item in attempts)
                  else "partial-or-unavailable", "nsys_version": nsys_version,
                  "captures": attempts, "created_utc": _utc_now(),
                  "token_equivalence": ("unverified; exploratory systems characterization only"
                                        if exploratory else "support-gated")}
        _atomic_json(folder / "diagnostics" / "summary.json", result)
        study = _read_json(folder / "study.json")
        study["diagnostics"] = "diagnostics/summary.json"
        _atomic_json(folder / "study.json", study)
        return result


async def _profile_worker(study_dir: Path, attempt: Path, label: str, workload: str,
                          config: dict) -> dict:
    """Start one condition and capture a single named request range.

    Flow: Start owned services → Warm twice → Mark one request with NVTX → Save request → Clean up → Return status
    If the request or safety gate fails: Save an incomplete diagnostic
    """
    from experiments.profile_request import _nvtx_range

    study = _read_json(study_dir / "study.json")
    service_path, _, condition = _condition_paths(study_dir, study, label)
    corpus = _read_json(study_dir / study["artifacts"]["cases"])
    case = corpus[workload][0]
    warm_cases = [item for item in corpus["warmup"]
                  if item["case_id"].startswith(f"warmup-{workload}-")]
    service = load_service_config(service_path)
    processes = {}
    stop, ready_event = asyncio.Event(), asyncio.Event()
    watcher = asyncio.create_task(_run_sample_watch(stop, attempt, service, config,
                                                     ready_event=ready_event))
    result = {"condition": label, "workload": workload, "status": "failed",
              "request": None, "failure": None}
    try:
        processes, service = await _start_owned(study_dir, attempt, service_path, config)
        instance_id = await _watcher_or_task(
            asyncio.create_task(_wait_ready(service, processes, config["startup_timeout_s"])), watcher)
        ready_event.set()
        control = _bounded_get(f"http://127.0.0.1:{service.model['port']}/_control/info")
        engine_pid = control.get("process_id")
        result["engine_instance_id"] = instance_id
        result["readback"] = _verify_readback(service, engine_pid, condition)
        await _warm_cell(service_path, warm_cases, 1, attempt, workload, config["request_timeout_s"])
        cfg = load_experiment_config({
            "service_config": str(service_path), "endpoint": "gateway", "mode": "closed_loop",
            "concurrency": 1, "max_outstanding": 1, "duration_s": 60.0,
            "max_requests": 1, "request_timeout_s": config["request_timeout_s"],
            "warmup_requests": 0, "sample_interval_s": 0.5, "seed": 42,
            "output_dir": str(attempt / "profile-request"),
            "workload": {"cases": [_runner_case(case)]},
        })
        client = BenchmarkClient(cfg, f"idea12-profile-{uuid.uuid4().hex[:8]}")
        try:
            await client.open()
            with _nvtx_range():
                request = await client.send(case, time.monotonic())
            result["request"] = vars(request)
            if request.outcome != "completed" or request.prompt_tokens != 1024:
                raise RuntimeError("profile request did not complete with native token usage")
        finally:
            await client.close()
        result["idle"] = _idle_state(service)
        if result["idle"].get("instance_id") != instance_id:
            raise RuntimeError("engine identity changed before diagnostic shutdown")
        result["status"] = "completed"
    except BaseException as error:
        result["failure"] = f"{type(error).__name__}: {error}"[:512]
        if isinstance(error, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise
    finally:
        stop.set()
        if not watcher.done():
            try:
                sample_groups = await watcher
            except BaseException as error:
                result["status"] = "failed"
                result["failure"] = result["failure"] or f"safety sample failed: {error}"[:512]
                sample_groups = []
        else:
            try:
                sample_groups = watcher.result()
            except BaseException as error:
                result["status"] = "failed"
                result["failure"] = result["failure"] or f"safety sample failed: {error}"[:512]
                sample_groups = []
        result["safety_samples"] = sample_groups
        if not sample_groups or not sample_groups[0].get("gpu") or not sample_groups[0].get("power"):
            result["status"] = "failed"
            result["failure"] = result["failure"] or "profile safety samples are incomplete"
        attempt_record = _read_json(attempt / "attempt.json")
        result["cleanup"] = await _stop_owned(attempt, attempt_record, processes)
        if result["cleanup"].get("status") != "completed":
            result["status"] = "failed"
            result["failure"] = result["failure"] or "profile service cleanup failed"
        attempt_record.update(status=result["status"], finished_utc=_utc_now(),
                              failure=result["failure"], engine_instance_id=instance_id
                              if "instance_id" in locals() else None,
                              cleanup=result["cleanup"])
        _log_attempt(attempt, attempt_record)
        result["finished_utc"] = _utc_now()
        _atomic_json(attempt / "diagnostic.json", result)
    return result


def _format_number(value, digits: int = 2) -> str:
    """Format one finite number or an unavailable marker.

    Flow: Value received → Check numeric value → Return formatted text or n/a
    """
    if type(value) not in (int, float) or not math.isfinite(value):
        return "n/a"
    return f"{value:.{digits}f}"


def _safe_attempt_path(folder: Path, relative: str) -> Path | None:
    """Resolve one study artifact without following symbolic links.

    Flow: Study root and relative path supplied → Check containment and links → Return path or null
    """
    raw = folder / relative
    path = raw.resolve()
    if _has_symlink_component(raw, folder.resolve()) or not _inside(path, folder.resolve()):
        return None
    return path


def _support_report_rows(folder: Path, study: dict) -> list[dict]:
    """Load saved support evidence from contained attempt directories.

    Flow: Study support paths supplied → Check each path → Read existing support evidence → Return rows
    """
    rows = []
    for relative in study.get("support_attempts", []):
        attempt = _safe_attempt_path(folder, relative)
        if attempt is None or not attempt.is_dir():
            continue
        path = attempt / "support.json"
        if path.is_file() and not path.is_symlink():
            rows.append(_read_json(path))
    return rows


def _markdown_report(folder: Path, study: dict, validation: dict,
                     comparison: dict | None, report_error: str | None) -> str:
    """Build the Idea 12 report from frozen inputs and saved raw evidence.

    Flow: Study and validation supplied → Summarize support, screening, paired runs, and diagnostics → Return Markdown
    """
    support_rows = _support_report_rows(folder, study)
    statuses = study.get("candidate_support", {})
    screening = study.get("screening_selection", {})
    selected = study.get("selected_candidate")
    exploratory = study.get("scope_decision", {}).get("token_parity_policy") == "exploratory_measure_only"
    selected_status = statuses.get(selected) if selected is not None else None
    selected_supported = (statuses.get("baseline") == "passed" and selected is not None
                          and (selected_status == "passed" or
                               (exploratory and selected_status == "token_parity_unverified")))
    if comparison and comparison.get("status") == "completed":
        live_status = ("exploratory performance comparison complete; output equivalence unverified"
                       if exploratory else "performance comparison complete")
    elif selected_supported and study.get("status") in (
            "performance-incomplete", "exploratory-performance-incomplete"):
        live_status = "exploratory performance incomplete" if exploratory else "performance incomplete"
    elif selected_supported and study.get("status") in ("screened", "exploratory-screened"):
        live_status = "exploratory performance pending" if exploratory else "performance pending"
    elif study.get("status") in ("screening-incomplete", "screening-unverified"):
        live_status = "screening incomplete or unverified"
    elif any(value not in ("passed", "pending") for value in statuses.values()):
        live_status = "support partial; failed candidates excluded"
    elif not all(value == "passed" for value in statuses.values()):
        live_status = "support pending"
    elif study.get("status") in ("screened", "performance-incomplete",
                                   "exploratory-screened", "exploratory-performance-incomplete"):
        live_status = "performance incomplete"
    elif study.get("status") in ("performance-complete", "exploratory-performance-complete"):
        live_status = "comparison unavailable"
    else:
        live_status = "screening pending"
    lines = [
        "# Idea 12: Prompt-lookup speculative decoding report", "",
        f"Report date: {datetime.now(timezone.utc).date().isoformat()}.", "",
        f"Study: `{study.get('study_id', 'unknown')}`.",
        f"Implementation status: `{live_status}`.",
        f"Input validation: `{validation.get('status', 'not checked')}`.",
        f"Selected candidate: `{selected or 'not selected'}`.",
        f"Screening rank: `{screening.get('ranked', 'n/a')}`.",
        "",
        "This is a learning experiment. It does not promote a service default.",
        "Quality scores were not measured. Generated token counts show work differences only.",
        "",
        "## Fixed comparison scope", "",
        f"The study uses the original BF16 Qwen3.5-0.8B checkpoint and vLLM "
        f"{study.get('environment', {}).get('engine_environment', {}).get('packages', {}).get('vllm', 'unknown')}.",
        "Both conditions use synchronous scheduling and disabled prefix caching.",
        "The candidate uses CPU n-gram prompt lookup with a screened draft length.",
        "Software thermal slowdown and a software power cap are allowed with disclosure.",
        "Hardware thermal slowdown, GPU temperature above 80°C, memory at or above 92%,",
        "offline power, unknown thermal status, and incomplete cleanup block a leg.",
        ("\n\n**Exploratory scope:** exact token agreement was unverified. Screening, latency, throughput, "
         "and profiling results characterize engine behavior only; they do not establish equivalent "
         "outputs or a speedup for equivalent work."
         if exploratory else ""),
        "",
        "## Support and token agreement", "",
        "| Condition | Status | Draft tokens | Accepted tokens | Rejected draft tokens | Token differences | Idle | Cleanup |",
        "|---|---|---:|---:|---:|---:|---|---|",
    ]
    for label in ("baseline", "ngram-k1", "ngram-k2", "ngram-k4"):
        evidence = next((row for row in support_rows if row.get("condition") == label), {})
        counters = evidence.get("counters") or {}
        drafted = counters.get("draft_tokens") or {}
        accepted = counters.get("accepted_tokens") or {}
        differences = evidence.get("token_differences")
        token_difference_count = len(differences) if isinstance(differences, list) else "n/a"
        idle = evidence.get("idle", {}).get("idle", "n/a")
        cleanup = evidence.get("cleanup", {}).get("status", "n/a")
        candidate = label != "baseline"
        lines.append(
            f"| {label} | {statuses.get(label, 'pending')} | "
            f"{drafted.get('total', 'n/a') if candidate else 'n/a'} | "
            f"{accepted.get('total', 'n/a') if candidate else 'n/a'} | "
            f"{counters.get('rejected_draft_tokens', 'n/a') if candidate else 'n/a'} | "
            f"{token_difference_count} | {idle} | {cleanup} |"
        )
    if not support_rows:
        lines.append("| No support attempt has saved evidence yet. | | | | | | | |")
    lines.extend(["", "Support checks use eight fixed probes sequentially and at concurrency eight.",
                  "Native counters describe the engine interval. They do not identify individual requests.",
                  "Missing counters remain unavailable. They are not reported as zero.", "",
                  "## Draft-length screening", ""])
    rejection_coverage = study.get("rejection_coverage", {})
    lines.append(f"Rejected-proposal coverage: `{rejection_coverage.get('status', 'pending')}`.")
    if rejection_coverage.get("conditions"):
        lines.append("Rejected draft-token totals combine support and screening observations by candidate.")
        lines.extend(["", "| Candidate | Rejected draft tokens | Known observations | Missing observations | Status |",
                      "|---|---:|---:|---:|---|"])
        for label in ("ngram-k1", "ngram-k2", "ngram-k4"):
            item = rejection_coverage["conditions"].get(label, {})
            lines.append(f"| {label} | {_format_number(item.get('rejected_draft_tokens'), 0)} | "
                         f"{item.get('known_observations', 0)} | "
                         f"{item.get('missing_observations', 0)} | {item.get('status', 'unverified')} |")
        lines.append("")
    if rejection_coverage.get("status") == "unverified":
        lines.append("Performance collection stays gated until a rejected proposal is observed.")
        lines.append("")
    scores = study.get("screening_scores", {})
    if scores:
        lines.extend(["| Candidate | Copy matched cases | Copy p50 latency (ms) | Ordinary p50 latency (ms) |",
                      "|---|---:|---:|---:|"])
        for label in ("ngram-k1", "ngram-k2", "ngram-k4"):
            item = scores.get(label, {})
            copy = item.get("copy-screen", {})
            ordinary = item.get("ordinary-screen", {})
            lines.append(f"| {label} | {copy.get('matched_cases', 'n/a')} | "
                         f"{_format_number(copy.get('matched_total_ms_p50'))} | "
                         f"{_format_number(ordinary.get('ordinary_all_work_p50'))} |")
        lines.append("")
    else:
        lines.append("Screening has not produced saved scores.\n")
    lines.append(f"Selection reason: {screening.get('reason', 'not selected')}.")
    lines.append("Only candidates allowed by the frozen parity policy and with observed rejection enter selection.")
    lines.extend(["", "## Paired performance", ""])
    if comparison and comparison.get("pairs"):
        lines.extend(["Candidate-minus-baseline changes use the same direction when B ran first.",
                      "The reversed second pair ran B before A.", "",
                      "| Pair | Cell | Run order | A p50 (ms) | B p50 (ms) | B−A p50 (ms) | Matched cases | Δ generated tokens | Δ requests/s | Δ output tokens/s | Candidate acceptance |",
                      "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for item in comparison["pairs"]:
            if item.get("pair") == "A/A":
                first = item.get("baseline_first", {})
                second = item.get("baseline_second", {})
                lines.append(
                    f"| A/A | {item.get('cell')} | A → A | "
                    f"{_format_number(first.get('total_ms_p50'))} | "
                    f"{_format_number(second.get('total_ms_p50'))} | "
                    f"{_format_number(item.get('second_minus_first_p50_ms'))} | "
                    f"{item.get('matched_case_count', 'n/a')} | n/a | n/a | n/a | n/a |"
                )
                continue
            change = item.get("candidate_minus_baseline", {})
            accepted = item.get("acceptance", {}).get("candidate", {})
            generated = item.get("generated_work_difference", {}).get("completion_tokens_b_minus_a")
            matched = item.get("matched_work", {})
            lines.append(
                f"| {item.get('pair')} | {item.get('cell')} | "
                f"{' → '.join(item.get('pair_order', []))} | "
                f"{_format_number(item.get('a', {}).get('total_ms_p50'))} | "
                f"{_format_number(item.get('b', {}).get('total_ms_p50'))} | "
                f"{_format_number(change.get('total_ms_p50'))} | "
                f"{item.get('matched_work', {}).get('case_count', 'n/a')} "
                f"(Δ {_format_number(matched.get('total_ms_b_minus_a_p50'))} ms) | "
                f"{generated if generated is not None else 'n/a'} | "
                f"{_format_number(change.get('requests_per_s'))} | "
                f"{_format_number(change.get('output_tokens_per_s'))} | "
                f"{_format_number(accepted.get('acceptance_fraction'))} |"
            )
        lines.extend(["", f"Comparison status: `{comparison.get('status')}`.",
                      f"Missing legs: `{', '.join(comparison.get('missing_legs', [])) or 'none'}`.",
                      "Generated-work differences and equal-work subsets are recorded in `comparison.json`.",
                      "Each pair, the A/A control, and all-work values remain visible in raw artifacts.", ""])
        summary = comparison.get("summary", {})
        if summary:
            lines.extend(["| Cell | A/B latency p50 changes (ms) | Median (ms) | Range (ms) | Δ requests/s median | Δ output tokens/s median |",
                          "|---|---|---:|---:|---:|---:|"])
            for cell, values in summary.items():
                rates = values.get("throughput_changes", {})
                request_rate = rates.get("requests_per_s", {})
                output_rate = rates.get("output_tokens_per_s", {})
                lines.append(
                    f"| {cell} | {values.get('a_b_total_ms_p50_changes')} | "
                    f"{_format_number(values.get('a_b_total_ms_p50_median'))} | "
                    f"{values.get('a_b_total_ms_p50_range') or 'n/a'} | "
                    f"{_format_number(request_rate.get('median'))} | "
                    f"{_format_number(output_rate.get('median'))} |"
                )
            lines.append("")
    else:
        lines.append("Performance legs have not produced a comparison. No latency or throughput result is available.\n")
    lines.extend(["## Hardware, power, and cache observations", ""])
    if comparison and comparison.get("pairs"):
        lines.extend(["| Cell | Baseline max °C | Candidate max °C | Baseline peak MiB | Candidate peak MiB | Software thermal samples | Software power-cap samples |",
                      "|---|---:|---:|---:|---:|---:|---:|"])
        for item in comparison["pairs"]:
            if item.get("pair") == "A/A":
                continue
            hardware = item.get("hardware", {})
            base = hardware.get("baseline", {})
            candidate = hardware.get("candidate", {})
            lines.append(
                f"| {item.get('pair')} {item.get('cell')} | "
                f"{_format_number(base.get('max_temperature_c'))} | "
                f"{_format_number(candidate.get('max_temperature_c'))} | "
                f"{_format_number(base.get('peak_memory_mib'), 0)} | "
                f"{_format_number(candidate.get('peak_memory_mib'), 0)} | "
                f"{base.get('software_thermal_slowdown_count', 'n/a')} / "
                f"{candidate.get('software_thermal_slowdown_count', 'n/a')} | "
                f"{base.get('software_power_cap_count', 'n/a')} / "
                f"{candidate.get('software_power_cap_count', 'n/a')} |"
            )
        lines.append("")
    lines.extend(["Startup metrics, service logs, power samples, cache paths, and process cleanup records remain in the study artifacts.",
                  "Cache capacity or recurrent-state size is reported only when the pinned engine exposes a native value.", "",
                  "## Profiling diagnostics", ""])
    diagnostic = None
    if study.get("diagnostics"):
        path = _safe_attempt_path(folder, study["diagnostics"])
        if path and path.is_file():
            diagnostic = _read_json(path)
    lines.append(f"Nsight Systems status: `{(diagnostic or {}).get('status', 'not run')}`.")
    if diagnostic and diagnostic.get("captures"):
        for capture in diagnostic["captures"]:
            lines.append(f"- {capture.get('condition')} / {capture.get('workload')}: "
                         f"`{capture.get('status')}`. {capture.get('failure') or 'Trace saved.'}")
    elif diagnostic and diagnostic.get("reason"):
        lines.append(f"Reason: {diagnostic['reason']}")
    lines.extend(["", "Profiler timings are separate diagnostics. They do not enter paired performance results.", "",
                  "## Validation and limitations", "",
                  f"Frozen input check: `{validation.get('status')}`."])
    if validation.get("failure"):
        lines.append(f"Input validation detail: `{validation['failure']}`.")
    if report_error:
        lines.append(f"Report rebuild detail: `{report_error}`.")
    lines.extend(["The study checks throughput, request latency, native token agreement, and draft acceptance.",
                  "It does not score semantic answer quality or claim a production speedup.",
                  "A single local GPU and one model limit generalization.", "",
                  f"Study manifest: [`study.json`](../phase2/artifacts/{folder.name}/study.json).",
                  f"Raw artifacts: [`{folder.name}`](../phase2/artifacts/{folder.name}/).", ""])
    return "\n".join(lines)


def write_report(study_dir: str | Path) -> Path:
    """Rebuild the Idea 12 report at the declared metric path.

    Flow: Read the study → Check frozen inputs → Rebuild comparison → Write the metric report
    """
    folder = _resolve(study_dir)
    study_path = folder / "study.json"
    study = _read_json(study_path)
    validation = {"status": "passed", "failure": None}
    comparison = None
    report_error = None
    try:
        _check_source_vectors(folder)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        validation = {"status": "failed", "failure": f"{type(error).__name__}: {error}"[:512]}
        report_error = validation["failure"]
    try:
        comparison_path = folder / "comparison.json"
        if validation["status"] == "passed":
            comparison = compare_study(folder)
        elif comparison_path.is_file() and not comparison_path.is_symlink():
            comparison = _read_json(comparison_path)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        report_error = f"{type(error).__name__}: {error}"[:512]
    study = _read_json(study_path)
    text = _markdown_report(folder, study, validation, comparison, report_error)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    temporary = REPORT_PATH.with_name(f".{REPORT_PATH.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(REPORT_PATH)
    return REPORT_PATH


def _parser() -> argparse.ArgumentParser:
    """Build the bounded Idea 12 stage command parser.

    Flow: Create stage parser → Add shared study inputs → Return command parser
    """
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="stage", required=True)
    initialize = commands.add_parser("init", help="freeze a new study")
    initialize.add_argument("--recipe", default=str(RECIPE_PATH))
    initialize.add_argument("--study-id")
    for stage, help_text in (("support", "check pinned runtime support"),
                             ("screen", "screen draft lengths"),
                             ("collect", "collect paired performance legs"),
                             ("profile", "capture separate profiling diagnostics"),
                             ("report", "rebuild the metric report")):
        command = commands.add_parser(stage, help=help_text)
        command.add_argument("--study-dir", required=True)
        if stage == "profile":
            command.add_argument("--nsys")
    worker = commands.add_parser("_profile_worker", help=argparse.SUPPRESS)
    worker.add_argument("--study-dir", type=Path, required=True)
    worker.add_argument("--attempt", type=Path, required=True)
    worker.add_argument("--condition", choices=("baseline", "ngram-k1", "ngram-k2", "ngram-k4"),
                        required=True)
    worker.add_argument("--workload", choices=("copy", "ordinary"), required=True)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run one explicit Idea 12 stage and print its saved result.

    Flow: Parse one stage → Run the matching collector → Print JSON → Return a status code
    """
    args = _parser().parse_args(argv)
    try:
        if args.stage == "init":
            result = {"study": str(initialize_study(args.recipe, args.study_id))}
        elif args.stage == "support":
            result = collect_support(args.study_dir)
        elif args.stage == "screen":
            result = screen_lengths(args.study_dir)
        elif args.stage == "collect":
            result = collect_performance(args.study_dir)
            if result.get("status") in ("performance-complete", "exploratory-performance-complete"):
                result["comparison"] = compare_study(args.study_dir)
        elif args.stage == "profile":
            result = capture_diagnostic(args.study_dir, args.nsys)
        elif args.stage == "report":
            result = {"report": str(write_report(args.study_dir))}
        else:
            folder = _resolve(args.study_dir)
            _check_source_vectors(folder)
            attempt = _resolve(args.attempt)
            if not _inside(attempt, folder.resolve()) or not attempt.is_dir():
                raise ValueError("profile worker attempt must remain inside the study")
            result = asyncio.run(_profile_worker(folder, attempt, args.condition,
                                                 args.workload, _study_config(folder)))
        print(json.dumps(result, indent=2, allow_nan=False))
        if args.stage == "support":
            support_study = _read_json(_resolve(args.study_dir) / "study.json")
            exploratory = support_study.get("scope_decision", {}).get(
                "token_parity_policy") == "exploratory_measure_only"
            acceptable = {"passed", "token_parity_unverified"} if exploratory else {"passed"}
            if any(status not in acceptable for status in result.get("attempts", {}).values()):
                return 2
        if args.stage == "screen" and _read_json(_resolve(args.study_dir) / "study.json").get(
                "status") not in ("screened", "exploratory-screened"):
            return 2
        if args.stage == "collect" and result.get("status") not in (
                "performance-complete", "exploratory-performance-complete"):
            return 2
        return 0 if result.get("status") not in ("failed", "environment_blocked",
                                                  "support_unverified", "unsupported",
                                                  "token_parity_unverified", "invalid-evidence") else 2
    except Exception as error:
        print(json.dumps({"status": "failed", "error": f"{type(error).__name__}: {error}"[:1024]},
                         indent=2, allow_nan=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
