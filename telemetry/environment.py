"""Capture checked run inputs without importing an inference engine.

JSON means JavaScript Object Notation. SHA256 means Secure Hash Algorithm with a 256-bit result.
Read package metadata and model headers. Do not read environment variable values.
Flow: Capture versions and device → Hash checked inputs → Read model headers → Save manifest
"""
from __future__ import annotations

from collections import Counter
import hashlib
from importlib import metadata
import json
import math
from pathlib import Path
import platform
import re
import shutil
import struct
import subprocess
import sys

from .gpu import sample_gpu

PACKAGES = ("vllm", "sglang", "torch", "transformers", "safetensors", "fastapi",
            "httpx", "pydantic", "uvicorn", "PyYAML")
DTYPE_BYTES = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
               "I16": 2, "U16": 2, "F16": 2, "BF16": 2, "I32": 4, "U32": 4,
               "F32": 4, "I64": 8, "U64": 8, "F64": 8}
MANIFEST_KEYS = frozenset(("schema_version", "run_id", "created_utc", "environment", "model",
                          "config", "config_hash", "workload", "workload_hash", "seed", "command",
                          "settings", "measurement", "warmup", "duration_s", "endpoint", "mode",
                          "notes", "artifacts", "run_status", "stop_reason", "started_monotonic_s",
                          "finished_monotonic_s"))


def capture_power_state() -> dict:
    """Read Windows power-line state from the WSL host.

    Flow: Find PowerShell → Query the Windows power API → Map the result → Return status or unknown
    """
    result = {"line_status": "unknown", "method": "unavailable"}
    executable = shutil.which("powershell.exe")
    if executable is None:
        return result
    command = ("Add-Type -AssemblyName System.Windows.Forms; "
               "[System.Windows.Forms.SystemInformation]::PowerStatus.PowerLineStatus.ToString()")
    try:
        completed = subprocess.run([executable, "-NoProfile", "-NonInteractive", "-Command", command],
                                   capture_output=True, text=True, timeout=5, check=True)
        value = completed.stdout.strip().lower()
        if value in ("online", "offline", "unknown"):
            result.update(line_status=value, method="windows_system_information")
    except (OSError, subprocess.SubprocessError):
        pass
    return result


def capture_source_snapshot(root: str | Path | None = None) -> dict:
    """Hash checked source files and record the current revision.

    Flow: Resolve project root → Hash source files in fixed folders → Read Git revision and dirty state → Return identity
    """
    selected = Path(root).resolve() if root is not None else Path(__file__).resolve().parents[1]
    extensions = {".py", ".yaml", ".yml", ".toml", ".sh", ".txt"}
    digest = hashlib.sha256()
    names = []
    for folder in ("benchmark", "inference", "telemetry", "configs", "runtimes", "scripts", "tests"):
        directory = selected / folder
        if not directory.is_dir():
            continue
        for path in sorted(directory.rglob("*")):
            if not path.is_file() or path.suffix not in extensions:
                continue
            if any(part in {".venv", ".venv-sglang", "__pycache__", ".pytest_cache"} for part in path.parts):
                continue
            relative = path.relative_to(selected).as_posix()
            digest.update(relative.encode())
            digest.update(b"\0")
            digest.update(path.read_bytes())
            names.append(relative)
    revision = dirty = None
    try:
        revision = subprocess.run(["git", "-C", str(selected), "rev-parse", "HEAD"],
                                  capture_output=True, text=True, timeout=5, check=True).stdout.strip()
        status = subprocess.run(["git", "-C", str(selected), "status", "--porcelain"],
                                capture_output=True, text=True, timeout=5, check=True).stdout
        dirty = bool(status.strip())
    except (OSError, subprocess.SubprocessError):
        pass
    return {"revision": revision or None, "dirty": dirty, "source_hash": digest.hexdigest(),
            "file_count": len(names), "hash_method": "sha256_checked_source_files"}


def hash_config(config: dict) -> str:
    """Hash a mapping with stable key order and finite JSON values.

    Flow: Mapping received → Check root type → Encode stable JSON → Return SHA256 hash
    """
    if not isinstance(config, dict):
        raise ValueError("config must be a mapping")
    encoded = json.dumps(config, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _package_versions() -> dict:
    """Read selected installed package versions without importing their code.

    Flow: Known package names → Read distribution metadata → Return versions or None
    """
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def capture_environment(engine_python: str | None = None) -> dict:
    """Record host, Python, package, and device identity. Optionally inspect the selected engine interpreter.

    Flow: Read host metadata → Query device → Run bounded metadata subprocess when supplied → Return identity
    """
    result = {"platform": platform.platform(), "python": platform.python_version(),
              "python_executable": sys.executable, "packages": _package_versions(),
              "gpu": sample_gpu(), "engine_environment": None}
    if engine_python is not None:
        script = ("import sys,json,platform;from importlib import metadata;"
                  f"names={PACKAGES!r};versions={{}}\n"
                  "for name in names:\n"
                  " try: versions[name]=metadata.version(name)\n"
                  " except metadata.PackageNotFoundError: versions[name]=None\n"
                  "print(json.dumps({'python':platform.python_version(),"
                  "'python_executable':sys.executable,'packages':versions}))")
        try:
            completed = subprocess.run([engine_python, "-I", "-c", script], capture_output=True,
                                       text=True, timeout=10, check=True)
            if len(completed.stdout) > 65536:
                raise ValueError("engine metadata exceeds size limit")
            result["engine_environment"] = json.loads(completed.stdout)
        except (OSError, subprocess.SubprocessError, ValueError):
            result["engine_environment"] = {"available": False, "python_executable": engine_python}
    return result


def read_safetensors_headers(model_path: str | Path) -> dict:
    """Read checked tensor headers without loading tensor data.

    Flow: Resolve model directory → Check shard paths → Read bounded headers → Check tensor ranges → Sum bytes
    If tensor shape, dtype, or range fails: Raise ValueError
    """
    root = Path(model_path).resolve()
    index_path = root / "model.safetensors.index.json"
    index = json.loads(index_path.read_text()) if index_path.is_file() else None
    if index is not None:
        if not isinstance(index, dict):
            raise ValueError("safetensors index must be a mapping")
        weight_map = index.get("weight_map")
        if not isinstance(weight_map, dict) or not weight_map:
            raise ValueError("safetensors index must contain a nonempty weight_map")
        if any(not isinstance(key, str) or not isinstance(value, str) for key, value in weight_map.items()):
            raise ValueError("safetensors index must map tensor names to shard paths")
        names = sorted(set(weight_map.values()))
    else:
        names = sorted(path.name for path in root.glob("*.safetensors"))
    tensors = {}
    dtype_counts = Counter()
    total = 0
    for name in names:
        if not isinstance(name, str):
            raise ValueError("invalid shard path")
        shard = (root / name).resolve()
        if not shard.is_relative_to(root):
            raise ValueError("shard must stay inside model directory")
        with shard.open("rb") as stream:
            size_prefix = stream.read(8)
            if len(size_prefix) != 8:
                raise ValueError("truncated safetensors size prefix")
            size = struct.unpack("<Q", size_prefix)[0]
            if size <= 0 or size > 16 * 1024 * 1024:
                raise ValueError("unsupported safetensors header size")
            raw = stream.read(size)
            if len(raw) != size:
                raise ValueError("truncated safetensors header")
            header = json.loads(raw)
            if not isinstance(header, dict):
                raise ValueError("safetensors header must be a mapping")
        payload_size = shard.stat().st_size - 8 - size
        ranges = []
        for tensor_name, entry in header.items():
            if tensor_name == "__metadata__":
                continue
            if not isinstance(entry, dict):
                raise ValueError("safetensors tensor entry must be a mapping")
            if tensor_name in tensors:
                raise ValueError("duplicate tensor across shards")
            dtype = entry.get("dtype")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if dtype not in DTYPE_BYTES or not isinstance(shape, list):
                raise ValueError("unsupported tensor dtype or shape")
            if any(type(value) is not int or value < 0 for value in shape):
                raise ValueError("invalid tensor dimension")
            count = math.prod(shape)
            tensor_bytes = count * DTYPE_BYTES[dtype]
            if (not isinstance(offsets, list) or len(offsets) != 2
                    or any(type(value) is not int for value in offsets)
                    or not 0 <= offsets[0] <= offsets[1] <= payload_size
                    or offsets[1] - offsets[0] != tensor_bytes):
                raise ValueError("invalid tensor data range")
            ranges.append(tuple(offsets))
            tensors[tensor_name] = {"dtype": dtype, "shape": shape, "bytes": tensor_bytes,
                                    "shard": name}
            dtype_counts[dtype] += count
            total += tensor_bytes
        occupied = 0
        for start, end in sorted(ranges):
            if start != occupied:
                raise ValueError("tensor ranges overlap or contain gaps")
            occupied = end
        if occupied != payload_size:
            raise ValueError("unreferenced safetensors payload bytes")
    if index is not None:
        if set(weight_map) != set(tensors) or any(tensors[key]["shard"] != value
                                                for key, value in weight_map.items()):
            raise ValueError("index and shard tensor names differ")
        index_metadata = index.get("metadata", {})
        if not isinstance(index_metadata, dict):
            raise ValueError("safetensors index metadata must be a mapping")
        claimed = index_metadata.get("total_size")
        if claimed is not None and claimed != total:
            raise ValueError("index total_size differs from checked tensor bytes")
    return {"total_bytes": total if names else None, "tensors": tensors,
            "dtype_elements": dict(dtype_counts), "shards": names,
            "index_hash": hash_config(index) if index is not None else None}


def capture_model_revision(model_path: str | Path) -> dict:
    """Record local configuration, tensor identity, and available download revisions.

    Download records identify source artifacts. They do not prove unchanged tensor contents.
    Flow: Resolve model path → Hash configuration and headers → Read bounded download records → Return local identity
    """
    root = Path(model_path).resolve()
    config = json.loads((root / "config.json").read_text())
    headers = read_safetensors_headers(root)
    names = ["config.json", "model.safetensors.index.json", *headers["shards"],
             "tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.jinja"]
    downloads = {}
    for name in names:
        record = root / ".cache" / "huggingface" / "download" / f"{name}.metadata"
        try:
            with record.open() as stream:
                revision = stream.readline(256).strip()
                etag = stream.readline(256).strip()
            if re.fullmatch(r"[a-f0-9]{40}", revision) and re.fullmatch(r"[a-f0-9]{40,64}", etag):
                downloads[name] = {"revision": revision, "etag": etag}
        except OSError:
            continue
    revisions = {value["revision"] for value in downloads.values()}
    return {"resolved_path": str(root), "config_hash": hash_config(config),
            "index_hash": headers["index_hash"], "tensor_metadata_hash": hash_config(headers["tensors"]),
            "tensor_bytes": headers["total_bytes"], "shards": headers["shards"],
            "upstream_revision": next(iter(revisions)) if len(revisions) == 1 else None,
            "download_metadata": downloads, "revision_source": "local_download_records" if downloads else None,
            "identity_method": "config_index_and_tensor_headers",
            "weight_content_verified": False}


def _check_manifest_value(value: object) -> None:
    """Reject credential fields and credential-bearing addresses before saving a manifest.

    Flow: Inspect nested values → Check field names and address syntax → Reject credentials or accept
    """
    if isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise ValueError("manifest keys must be strings")
            normalized = key.lower().replace("-", "_")
            if (normalized in ("token", "key", "authorization", "cookie", "password", "credentials", "env", "environ")
                    or any(term in normalized for term in ("api_key", "access_token", "secret", "password"))):
                raise ValueError("credential field is not permitted in a manifest")
            _check_manifest_value(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_manifest_value(child)
    elif isinstance(value, str):
        if re.search(r"://[^/\s]*@|--(?:api[-_]key|access[-_]token|password|secret)(?:[=\s]|$)"
                     r"|[?&](?:api_key|access_token|token|password|secret)=", value, flags=re.IGNORECASE):
            raise ValueError("credential-bearing address or argument is not permitted")


def write_manifest(path: str | Path, data: dict) -> None:
    """Save checked manifest data. Reject unknown root fields and credential fields.

    Flow: Check root fields → Check nested credentials → Encode finite JSON → Create parent → Write file
    """
    if not isinstance(data, dict) or set(data) - MANIFEST_KEYS:
        raise ValueError("unsupported manifest root fields")
    _check_manifest_value(data)
    encoded = json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n"
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(encoded, encoding="utf-8")
