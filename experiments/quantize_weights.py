"""Prepare and verify Idea 11's fixed CPU RTN checkpoint.

CPU means central processing unit. INT4 means four-bit integer weights.
RTN means round-to-nearest. SHA256 means Secure Hash Algorithm with a 256-bit result.
Flow: Check source and limits → Record attempt → Quantize exact targets → Verify and publish
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import uuid

from safetensors import safe_open

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "Ideas" / "phase2" / "artifacts"
SOURCE = ROOT / "models" / "qwen" / "qwen3.5-0.8b"
TARGET = __import__("re").compile(
    r"model\.language_model\.layers\.(\d+)\.(?:mlp|self_attn)\."
    r"(?:gate|up|down|q|k|v|o)_proj\.weight\Z"
)
MTP_PREFIX = "mtp."
MAX_DURATION_S = 1800
GIB = 1024 ** 3
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
               "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4,
               "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8}
TOKENIZER_FILES = (
    "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
    "vocab.json", "merges.txt", "chat_template.jinja", "processor_config.json",
    "preprocessor_config.json", "added_tokens.json",
)


def _json(path: Path, value: dict) -> None:
    """Write one finite JSON mapping with an atomic replacement."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                         encoding="utf-8")
    temporary.replace(path)


def sha256_file(path: Path) -> str:
    """Hash a full file using bounded reads."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_tree(directory: Path) -> dict[str, dict]:
    """Return full size and content hashes for every regular file."""
    result = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError("checkpoint trees must not contain symbolic links")
        if path.is_file():
            relative = path.relative_to(directory).as_posix()
            result[relative] = {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
    if not result:
        raise ValueError("checkpoint contains no files")
    return result


def tensor_inventory(directory: Path) -> dict[str, dict]:
    """Read tensor names, shapes, dtypes, and source shards without loading weights."""
    inventory = {}
    shards = sorted(directory.glob("*.safetensors"))
    if not shards:
        raise ValueError("checkpoint contains no safetensors shards")
    for shard in shards:
        with safe_open(shard, framework="pt", device="cpu") as checkpoint:
            for name in checkpoint.keys():
                if name in inventory:
                    raise ValueError(f"duplicate tensor name: {name}")
                tensor = checkpoint.get_slice(name)
                shape = list(tensor.get_shape())
                dtype = tensor.get_dtype()
                inventory[name] = {"shape": shape, "dtype": dtype,
                                   "shard": shard.name,
                                   "bytes": math.prod(shape) * DTYPE_BYTES.get(dtype, 0)}
    return inventory


def update_safetensors_index_total_size(directory: Path, *, update: bool) -> dict | None:
    """Check or correct the sharded checkpoint index byte total."""
    index_path = directory / "model.safetensors.index.json"
    if not index_path.is_file():
        return None
    index = json.loads(index_path.read_text(encoding="utf-8"))
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("safetensors index has no weight map")
    inventory = tensor_inventory(directory)
    if set(weight_map) != set(inventory):
        raise ValueError("safetensors index tensor names differ from checkpoint")
    for name, shard in weight_map.items():
        if inventory[name]["shard"] != shard:
            raise ValueError(f"safetensors index shard differs for tensor: {name}")
    total_size = sum(item["bytes"] for item in inventory.values())
    metadata = index.setdefault("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("safetensors index metadata is invalid")
    previous_size = metadata.get("total_size")
    if previous_size != total_size and not update:
        raise ValueError("index total_size differs from checked tensor bytes")
    if previous_size != total_size:
        metadata["total_size"] = total_size
        temporary = index_path.with_name(index_path.name + ".tmp")
        temporary.write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")
        temporary.replace(index_path)
    return {"previous_total_size": previous_size, "total_size": total_size,
            "tensor_count": len(inventory), "updated": previous_size != total_size}


def target_inventory(inventory: dict[str, dict]) -> dict[str, dict]:
    """Require the frozen 96 projection matrices and group-compatible dimensions."""
    selected = {name: item for name, item in inventory.items() if TARGET.fullmatch(name)}
    if len(selected) != 96:
        raise ValueError(f"expected 96 target matrices; found {len(selected)}")
    layer_ids = {int(TARGET.fullmatch(name).group(1)) for name in selected}
    if layer_ids != set(range(24)):
        raise ValueError("target matrices do not cover the expected 24 decoder layers")
    for name, item in selected.items():
        if item["dtype"] != "BF16" or len(item["shape"]) != 2 or item["shape"][1] % 128:
            raise ValueError(f"target matrix is not a group-128 BF16 matrix: {name}")
    return selected


def _artifact_path(path: Path) -> Path:
    """Resolve a study path and require it below the ignored artifact root."""
    resolved = path.resolve()
    root = ARTIFACTS.resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError("study path must be inside Ideas/phase2/artifacts")
    return resolved


def _copy_metadata(source: Path, destination: Path) -> dict[str, str]:
    """Copy tokenizer and processor files byte-for-byte when present."""
    copied = {}
    for name in TOKENIZER_FILES:
        original = source / name
        if original.is_file():
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(original, target)
            if sha256_file(original) != sha256_file(target):
                raise ValueError(f"metadata copy changed bytes: {name}")
            copied[name] = sha256_file(target)
    return copied


def restore_unchanged_tensors(source: Path, candidate: Path,
                             targets: set[str]) -> dict:
    """Restore every unselected source tensor after the library writes packed weights."""
    from safetensors.torch import save_file

    source_files = sorted(source.glob("*.safetensors"))
    candidate_files = sorted(candidate.glob("*.safetensors"))
    if len(source_files) != 1:
        raise ValueError("the source checkpoint must remain a single safetensors shard")
    restored, original_handles = 0, None
    with safe_open(source_files[0], framework="pt", device="cpu") as original:
        original_names = set(original.keys())
        for path in candidate_files:
            with safe_open(path, framework="pt", device="cpu") as packed:
                tensors = {name: packed.get_tensor(name) for name in packed.keys()}
                metadata = packed.metadata()
            for name in tuple(tensors):
                if name in original_names and name not in targets:
                    tensors[name] = original.get_tensor(name)
                    restored += 1
            temporary = path.with_name(path.name + ".restoring")
            save_file(tensors, str(temporary), metadata=metadata)
            temporary.replace(path)
    return {"restored_source_tensor_count": restored,
            "restored_excluding_targets": True}


def verify_unchanged_tensors(source: Path, candidate: Path,
                             targets: set[str]) -> dict:
    """Require identical values for every executed, unquantized source tensor."""
    original = tensor_inventory(source)
    saved = tensor_inventory(candidate)
    update_safetensors_index_total_size(candidate, update=False)
    missing = set(original) - set(saved)
    absent_targets = set(targets) - set(saved)
    for name in absent_targets:
        packed_name = name.removesuffix(".weight") + ".weight_packed"
        scale_name = name.removesuffix(".weight") + ".weight_scale"
        if name not in targets or packed_name not in saved or scale_name not in saved:
            raise ValueError(f"candidate target lacks packed values or scales: {name}")
    allowed_missing = {name for name in missing
                       if name.startswith(MTP_PREFIX) or name in targets}
    config = json.loads((candidate / "config.json").read_text(encoding="utf-8"))
    if config.get("tie_word_embeddings") is True:
        for name in tuple(missing):
            if name.endswith("lm_head.weight"):
                alias = name.removesuffix("lm_head.weight") + "embed_tokens.weight"
                if alias in saved and original[name]["shape"] == saved[alias]["shape"]:
                    allowed_missing.add(name)
    unexpected_missing = missing - allowed_missing
    if unexpected_missing:
        raise ValueError(f"candidate omitted unexplained tensor: {sorted(unexpected_missing)[0]}")
    unexpected_extra = set(saved) - set(original)
    allowed_extra = {name for name in unexpected_extra
                     if name.endswith((".weight_packed", ".weight_scale", ".weight_shape"))}
    if unexpected_extra - allowed_extra:
        raise ValueError(f"candidate added unexplained tensor: {sorted(unexpected_extra - allowed_extra)[0]}")
    compared = 0
    source_handles = {}
    candidate_handles = {}
    try:
        def tensor(handle_map: dict, root: Path, item: dict, name: str):
            shard = root / item["shard"]
            if shard not in handle_map:
                handle_map[shard] = safe_open(shard, framework="pt", device="cpu")
                handle_map[shard].__enter__()
            return handle_map[shard].get_tensor(name)

        for name, info in original.items():
            if name in targets or name in allowed_missing:
                continue
            if name not in saved:
                continue
            if info["shape"] != saved[name]["shape"] or info["dtype"] != saved[name]["dtype"]:
                raise ValueError(f"candidate changed an unquantized tensor header: {name}")
            import torch
            if not torch.equal(tensor(source_handles, source, info, name),
                               tensor(candidate_handles, candidate, saved[name], name)):
                raise ValueError(f"candidate changed an unquantized tensor: {name}")
            compared += 1
    finally:
        for handle in (*source_handles.values(), *candidate_handles.values()):
            handle.__exit__(None, None, None)
    import torch
    packed_handles = {}
    try:
        for name in targets:
            source_shape = original[name]["shape"]
            base_name = name.removesuffix(".weight")
            packed_name, scale_name, shape_name = (base_name + ".weight_packed",
                                                   base_name + ".weight_scale",
                                                   base_name + ".weight_shape")
            for packed_tensor in (packed_name, scale_name, shape_name):
                if packed_tensor not in saved:
                    raise ValueError(f"candidate lacks INT4 packed metadata: {name}")
            packed_path = candidate / saved[scale_name]["shard"]
            if packed_path not in packed_handles:
                packed_handles[packed_path] = safe_open(packed_path, framework="pt", device="cpu")
                packed_handles[packed_path].__enter__()
            handle = packed_handles[packed_path]
            if (saved[packed_name]["dtype"] != "I32"
                    or saved[scale_name]["shape"] != [source_shape[0], source_shape[1] // 128]
                    or not torch.equal(handle.get_tensor(shape_name), torch.tensor(source_shape))):
                raise ValueError(f"candidate packed shape or group metadata differs: {name}")
            scales = handle.get_tensor(scale_name)
            if not torch.isfinite(scales).all() or (scales <= 0).any():
                raise ValueError(f"candidate contains invalid quantization scales: {name}")
    finally:
        for handle in packed_handles.values():
            handle.__exit__(None, None, None)
    return {"unchanged_tensor_count": compared,
            "mtp_omissions": sorted(name for name in allowed_missing
                                     if name.startswith(MTP_PREFIX)),
            "tied_alias_omissions": sorted(name for name in allowed_missing
                                             if name.endswith("lm_head.weight"))}


def prepare(study_dir: str | Path, *, source: str | Path = SOURCE,
            duration_limit_s: int = MAX_DURATION_S) -> Path:
    """Prepare one CPU RTN checkpoint and publish it after strict validation."""
    study = _artifact_path(Path(study_dir))
    source = Path(source).resolve()
    if source == study or source in study.parents or study in source.parents:
        raise ValueError("source and study checkpoint paths must not overlap")
    if type(duration_limit_s) is not int or duration_limit_s != MAX_DURATION_S:
        raise ValueError("preparation time limit is fixed at 1800 seconds")
    if not source.is_dir():
        raise FileNotFoundError("source checkpoint directory does not exist")
    study.mkdir(parents=True, exist_ok=True)
    prep = study / "preparation"
    prep.mkdir(parents=True, exist_ok=True)
    attempt = prep / f"attempt-{uuid.uuid4().hex}"
    attempt.mkdir(exist_ok=False)
    stage = attempt / "staging"
    state_path = attempt / "attempt.json"
    state = {"status": "running", "created_utc": datetime.now(timezone.utc).isoformat(),
             "source": str(source), "python": sys.executable,
             "started_monotonic_s": time.monotonic(), "duration_limit_s": duration_limit_s}
    _json(state_path, state)
    started = time.monotonic()
    try:
        source_files = hash_tree(source)
        source_tensors = tensor_inventory(source)
        targets = target_inventory(source_tensors)
        source_bytes = sum(item["bytes"] for item in source_tensors.values())
        disk_required = 3 * sum(item["bytes"] for item in source_files.values()) + GIB
        if shutil.disk_usage(study).free < disk_required:
            raise ValueError("available disk space is below the fixed preparation gate")
        try:
            import psutil
            available_memory = psutil.virtual_memory().available
        except ImportError as error:
            raise RuntimeError("psutil is required for the host-memory gate") from error
        if available_memory < 2 * source_bytes + GIB:
            raise ValueError("available host memory is below the fixed preparation gate")
        if not sys.prefix.endswith(".venv-quantization") and Path(sys.prefix).name != ".venv-quantization":
            raise RuntimeError("run preparation from the separate .venv-quantization environment")
        state.update(source_files=source_files, source_tensor_count=len(source_tensors),
                     target_tensors=targets, target_bytes=sum(item["bytes"] for item in targets.values()),
                     source_tensor_bytes=source_bytes, free_disk_bytes=shutil.disk_usage(study).free,
                     host_available_bytes=available_memory)
        _json(state_path, state)
        stage.mkdir(exist_ok=False)
        import torch
        from transformers import Qwen3_5ForConditionalGeneration
        from llmcompressor import oneshot
        from llmcompressor.modifiers.quantization import QuantizationModifier

        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            str(source), torch_dtype=torch.bfloat16, low_cpu_mem_usage=True,
            local_files_only=True, trust_remote_code=False, device_map="cpu")
        model_targets = [name for name, module in model.named_modules()
                         if isinstance(module, torch.nn.Linear) and f"{name}.weight" in targets]
        if len(model_targets) != 96 or {f"{name}.weight" for name in model_targets} != set(targets):
            raise ValueError("loaded model linear modules do not match the frozen 96 targets")
        recipe = QuantizationModifier(config_groups={"w4a16_group128": {
            "targets": model_targets,
            "weights": {"num_bits": 4, "type": "int", "symmetric": True,
                        "strategy": "group", "group_size": 128},
            "input_activations": None,
        }})
        oneshot(model=model, recipe=recipe, output_dir=str(stage), save_compressed=True)
        metadata = _copy_metadata(source, stage)
        restoration = restore_unchanged_tensors(source, stage, set(targets))
        index_check = update_safetensors_index_total_size(stage, update=True)
        candidate_config = json.loads((stage / "config.json").read_text(encoding="utf-8"))
        source_config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        for key in ("architectures", "model_type", "tie_word_embeddings"):
            if candidate_config.get(key) != source_config.get(key):
                raise ValueError(f"candidate changed architecture setting: {key}")
        provenance = verify_unchanged_tensors(source, stage, set(targets))
        packed = tensor_inventory(stage)
        for name in targets:
            packed_name = name.removesuffix(".weight") + ".weight_packed"
            scale_name = name.removesuffix(".weight") + ".weight_scale"
            if packed_name not in packed or scale_name not in packed:
                raise ValueError(f"target was not saved as packed INT4 with a scale: {name}")
        quant_config = candidate_config.get("quantization_config", {})
        if quant_config.get("quant_method") != "compressed-tensors":
            raise ValueError("candidate config does not declare compressed-tensors")
        config_groups = quant_config.get("config_groups", {})
        configured_targets = set()
        for group in config_groups.values():
            if not isinstance(group, dict) or group.get("input_activations") is not None:
                raise ValueError("candidate must keep activations unquantized")
            weights = group.get("weights", {})
            if (weights.get("num_bits") != 4 or weights.get("type") != "int"
                    or weights.get("symmetric") is not True or weights.get("group_size") != 128
                    or weights.get("strategy") != "group"):
                raise ValueError("candidate scheme differs from symmetric W4A16 group-128")
            configured_targets.update(group.get("targets", []))
        expected_module_targets = {name.removesuffix(".weight") for name in targets}
        if configured_targets != expected_module_targets:
            raise ValueError("candidate quantization configuration changed the exact target set")
        if time.monotonic() - started > duration_limit_s:
            raise TimeoutError("preparation exceeded 1800 seconds")
        candidate_files = hash_tree(stage)
        state.update(status="verified", finished_utc=datetime.now(timezone.utc).isoformat(),
                     duration_s=time.monotonic() - started, candidate_files=candidate_files,
                     candidate_bytes=sum(item["bytes"] for item in candidate_files.values()),
                     candidate_tensor_count=len(packed), metadata_sha256=metadata,
                     provenance=provenance, restoration=restoration,
                     safetensors_index=index_check,
                     quantization_config=quant_config)
        _json(state_path, state)
        final = study / "checkpoint"
        if final.exists():
            raise FileExistsError("verified candidate checkpoint destination already exists")
        stage.replace(final)
        state["status"] = "complete"
        state["checkpoint"] = str(final)
        _json(state_path, state)
        return final
    except BaseException as error:
        state.update(status="failed", failure=f"{type(error).__name__}: {error}"[:1000],
                     finished_utc=datetime.now(timezone.utc).isoformat(),
                     duration_s=time.monotonic() - started)
        _json(state_path, state)
        raise


def main(argv: list[str] | None = None) -> int:
    """Run one checked preparation attempt and print its output directory."""
    parser = argparse.ArgumentParser(description="Prepare Idea 11's fixed CPU W4A16 checkpoint.")
    parser.add_argument("--study", required=True)
    parser.add_argument("--source", default=str(SOURCE))
    args = parser.parse_args(argv)
    try:
        print(prepare(args.study, source=args.source))
        return 0
    except Exception as error:
        print(json.dumps({"status": "failed", "error": f"{type(error).__name__}: {error}"}))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
