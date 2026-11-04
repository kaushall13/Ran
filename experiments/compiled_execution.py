"""Measure one bounded vLLM startup with experiment-owned compiler caches.

GPU means graphics processing unit.
CUDA means the NVIDIA GPU programming platform.
JSON means JavaScript Object Notation.
JSONL means one JSON record on each line.
Flow: Check paths and host → Start services → Measure readiness and GPU use → Smoke request → Stop owned processes → Save evidence
"""
from __future__ import annotations

import argparse
import asyncio
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import time
import uuid

import httpx
import yaml

from benchmark.stress_suite import _wait_ready, load_stress_config, start_services, stop_services
from inference.config import ROOT, load_service_config
from runtimes.settings import build_launch_spec
from runtimes.vllm.readback import read_vllm_scheduler_settings
from telemetry.environment import capture_power_state, hash_config
from telemetry.gpu import sample_during_run, sample_gpu, thermal_throttle_permitted

PHASE2 = ROOT / "Ideas" / "phase2"
ARTIFACT_ROOT = PHASE2 / "artifacts"
POLL_INTERVAL_S = 1.0
SAMPLE_INTERVAL_S = 0.5
MAX_STARTUP_S = 900.0
MAX_TEMPERATURE_C = 80.0
MAX_SCOPED_TEMPERATURE_C = 85.0
MAX_GPU_MEMORY_FRACTION = 0.92
CACHE_NAMES = {
    "VLLM_CACHE_ROOT": "vllm",
    "TORCHINDUCTOR_CACHE_DIR": "torchinductor",
    "TRITON_CACHE_DIR": "triton",
}
COMPILE_DISABLE_CONTROLS = ("TORCH_COMPILE_DISABLE", "TORCHDYNAMO_DISABLE")


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _write_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _host_conditions(*, max_temperature_c: float = MAX_TEMPERATURE_C,
                     allow_software_thermal_slowdown: bool = False) -> dict:
    power, gpu = capture_power_state(), sample_gpu()
    if power.get("line_status") != "online":
        raise RuntimeError("external power must be online before the startup probe")
    if (gpu.get("temp_c") is None or gpu.get("used_mib") is None
            or gpu.get("total_mib") is None or gpu.get("total_mib") <= 0):
        raise RuntimeError("GPU temperature and memory observations are required")
    if gpu["temp_c"] >= max_temperature_c:
        raise RuntimeError("GPU temperature exceeds the startup limit")
    if gpu["used_mib"] / gpu["total_mib"] >= MAX_GPU_MEMORY_FRACTION:
        raise RuntimeError("GPU memory use exceeds the startup limit")
    if not thermal_throttle_permitted(
            gpu, allow_software=allow_software_thermal_slowdown):
        raise RuntimeError("GPU thermal-throttle status is unknown or active")
    return {"power": power, "gpu": gpu}


def _cache_environment(cache_root: Path) -> tuple[dict[str, str], dict[str, str], dict[str, bool]]:
    controls = {name: str((cache_root / folder).resolve())
                for name, folder in CACHE_NAMES.items()}
    present = {name: Path(value).exists() for name, value in controls.items()}
    for value in controls.values():
        Path(value).mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(controls)
    return env, controls, present


async def _smoke_request(service) -> dict:
    url = f"http://{service.host}:{service.port}/generate"
    async with httpx.AsyncClient(timeout=60.0, trust_env=False) as client:
        response = await client.post(url, json={
            "prompt": "Reply with one short greeting.", "max_tokens": 8,
        })
    response.raise_for_status()
    data = response.json()
    text = data.get("text")
    if not isinstance(text, str) or not text.strip():
        raise RuntimeError("startup smoke request returned no text")
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {"status_code": response.status_code, "text": text,
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "request_id": data.get("request_id")}


async def _result_or_sample_failure(task: asyncio.Task, sampler: asyncio.Task):
    done, _ = await asyncio.wait((task, sampler), return_when=asyncio.FIRST_COMPLETED)
    if sampler in done:
        sampler.result()
        raise RuntimeError("GPU sampler stopped before the startup probe ended")
    return task.result()


async def measure_startup(
    service_config: str | Path, output_dir: str | Path, cache_root: str | Path,
    timeout_s: float = MAX_STARTUP_S, *,
    max_temperature_c: float = MAX_TEMPERATURE_C,
    allow_software_thermal_slowdown: bool = False,
) -> dict:
    """Measure readiness, sample startup, and check one generation request.

    Flow: Check artifact paths → Snapshot settings → Check host → Start services → Record readiness and smoke → Clean up → Return evidence
    """
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or not 0 < timeout_s <= MAX_STARTUP_S:
        raise ValueError("timeout must be finite and no greater than 900 seconds")
    if (type(max_temperature_c) not in (int, float) or not math.isfinite(max_temperature_c)
            or not 0 < max_temperature_c <= MAX_SCOPED_TEMPERATURE_C
            or type(allow_software_thermal_slowdown) is not bool):
        raise ValueError("startup thermal controls are invalid")
    selected_service = _resolve(service_config)
    output = _resolve(output_dir)
    caches = _resolve(cache_root)
    if not selected_service.is_file() or not _inside(selected_service, ROOT.resolve()):
        raise ValueError("service configuration must be an existing project file")
    if not _inside(output, ARTIFACT_ROOT.resolve()) or output == ARTIFACT_ROOT.resolve():
        raise ValueError("startup output must remain below Ideas/phase2/artifacts")
    if not _inside(caches, ARTIFACT_ROOT.resolve()) or caches == ARTIFACT_ROOT.resolve():
        raise ValueError("cache root must remain below Ideas/phase2/artifacts")
    if _inside(output, caches) or _inside(caches, output):
        raise ValueError("startup output and compiler cache paths must be separate")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.mkdir(exist_ok=False)
    evidence = {
        "schema_version": 1, "status": "running",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "service_config_input": str(selected_service),
        "output_dir": str(output), "cache_root": str(caches),
        "readiness_poll_interval_s": POLL_INTERVAL_S,
        "readiness_timing_uncertainty_s": POLL_INTERVAL_S,
        "gpu_sample_interval_s": SAMPLE_INTERVAL_S,
        "timeout_s": timeout_s, "max_temperature_c": max_temperature_c,
        "allow_software_thermal_slowdown": allow_software_thermal_slowdown,
        "logs_dir": str(output / "process-logs"),
        "launch_monotonic_s": None, "ready_monotonic_s": None,
        "launch_to_gateway_ready_s": None, "ready_identity": None,
        "gpu_sample_count": 0, "smoke": None, "failure": None,
        "cleanup": {"status": "not_started", "owned_processes": {}},
    }
    processes = {}
    sampler = None
    readiness = None
    smoke_task = None
    stop_samples = asyncio.Event()
    sample_file = (output / "gpu-samples.jsonl").open("x", encoding="utf-8")
    samples = []

    def save_sample(sample: dict) -> None:
        sample_file.write(json.dumps(sample, allow_nan=False) + "\n")
        sample_file.flush()
        samples.append(sample)
        if (sample.get("temp_c") is None or sample.get("used_mib") is None
                or sample.get("total_mib") is None or sample.get("total_mib") <= 0):
            raise RuntimeError("GPU temperature or memory observation became unavailable")
        if sample["temp_c"] >= max_temperature_c:
            raise RuntimeError("GPU temperature exceeded the startup limit")
        if sample["used_mib"] / sample["total_mib"] >= MAX_GPU_MEMORY_FRACTION:
            raise RuntimeError("GPU memory use exceeded the startup limit")
        if not thermal_throttle_permitted(
                sample, allow_software=allow_software_thermal_slowdown):
            raise RuntimeError("GPU thermal-throttle status became unknown or active")

    try:
        config_text = selected_service.read_text(encoding="utf-8")
        service_data = yaml.safe_load(config_text)
        if not isinstance(service_data, dict):
            raise ValueError("service configuration must contain a mapping")
        service_data["telemetry"] = {**service_data.get("telemetry", {}),
                                     "path": str(output / "service.jsonl")}
        snapshot = output / "service.yaml"
        snapshot.write_text(yaml.safe_dump(service_data, sort_keys=False), encoding="utf-8")
        service = load_service_config(snapshot)
        engine_path = _resolve(service_data["backend"]["config"])
        engine_config = yaml.safe_load(engine_path.read_text(encoding="utf-8"))
        launch = build_launch_spec(service.runtime, dict(service.model), ROOT / ".venv" / "bin" / "python")
        env, cache_paths, cache_preexisting = _cache_environment(caches)
        disabled = {name: os.environ.get(name, "0") for name in COMPILE_DISABLE_CONTROLS}
        evidence.update({"service_config_snapshot": str(snapshot),
                         "service_config_hash": hash_config(service_data),
                         "engine_config": str(engine_path),
                         "engine_config_hash": hash_config(engine_config),
                         "launch": launch, "cache_controls": cache_paths,
                         "cache_directories_preexisting": cache_preexisting,
                         "compiler_disable_controls": disabled})
        enabled = [name for name, value in disabled.items()
                   if value.strip().casefold() in {"1", "true", "yes"}]
        if enabled:
            raise RuntimeError("compiler is disabled by environment control: " + ", ".join(enabled))
        evidence["host_before"] = _host_conditions(
            max_temperature_c=max_temperature_c,
            allow_software_thermal_slowdown=allow_software_thermal_slowdown)
        stress = load_stress_config("configs/stress_benchmark.yaml")
        stress.update(service_config=str(snapshot), output_dir=str(output))
        stress = load_stress_config(stress)
        evidence["launch_monotonic_s"] = time.monotonic()
        processes = await start_services(stress, output / "process-logs", service=service, env=env)
        evidence["cleanup"] = {"status": "pending", "owned_processes": {
            name: {"pid": process.pid} for name, process in processes.items()}}
        sampler = asyncio.create_task(sample_during_run(
            stop_samples, SAMPLE_INTERVAL_S, on_sample=save_sample))
        readiness = asyncio.create_task(_wait_ready(service, processes, timeout_s))
        identity = await _result_or_sample_failure(readiness, sampler)
        evidence["ready_monotonic_s"] = time.monotonic()
        evidence["launch_to_gateway_ready_s"] = max(
            0.0, evidence["ready_monotonic_s"] - evidence["launch_monotonic_s"])
        evidence["ready_identity"] = identity
        if {"max_num_batched_tokens", "enable_chunked_prefill"} <= set(service.model):
            running = read_vllm_scheduler_settings(processes["engine"].pid)
            expected = {name: service.model[name] for name in (
                "max_num_seqs", "max_num_batched_tokens", "enable_chunked_prefill")}
            if running != expected:
                raise RuntimeError("running engine scheduler settings differ from the service configuration")
            evidence["running_scheduler_settings"] = running
        smoke_task = asyncio.create_task(_smoke_request(service))
        evidence["smoke"] = await _result_or_sample_failure(smoke_task, sampler)
        evidence["host_after"] = _host_conditions(
            max_temperature_c=max_temperature_c,
            allow_software_thermal_slowdown=allow_software_thermal_slowdown)
        if evidence["host_after"]["power"].get("line_status") != "online":
            raise RuntimeError("external power changed during the startup probe")
        evidence["status"] = "completed"
    except BaseException as error:
        evidence["status"] = "failed"
        evidence["failure"] = f"{type(error).__name__}: {error}"[:512]
        if isinstance(error, (KeyboardInterrupt, SystemExit, asyncio.CancelledError)):
            raise
    finally:
        stop_samples.set()
        for task in (readiness, smoke_task):
            if task is not None and not task.done():
                task.cancel()
        pending_tasks = [task for task in (readiness, smoke_task)
                         if task is not None and not task.done()]
        if pending_tasks:
            await asyncio.gather(*pending_tasks, return_exceptions=True)
        if sampler is not None:
            try:
                await sampler
            except BaseException as error:
                if evidence["failure"] is None:
                    evidence["status"] = "failed"
                    evidence["failure"] = f"{type(error).__name__}: {error}"[:512]
        try:
            await stop_services(processes)
            evidence["cleanup"] = {
                "status": "completed",
                "owned_processes": {name: {"pid": process.pid, "returncode": process.returncode}
                                    for name, process in processes.items()},
            }
        except BaseException as error:
            evidence["status"] = "failed"
            evidence["cleanup"] = {"status": "failed", "failure": f"{type(error).__name__}: {error}"[:512],
                                    "owned_processes": {name: {"pid": process.pid,
                                    "returncode": process.returncode} for name, process in processes.items()}}
            if evidence["failure"] is None:
                evidence["failure"] = "service cleanup failed"
        evidence["gpu_sample_count"] = len(samples)
        evidence["gpu_max_temperature_c"] = max(
            (item["temp_c"] for item in samples if item.get("temp_c") is not None), default=None)
        evidence["gpu_max_used_mib"] = max(
            (item["used_mib"] for item in samples if item.get("used_mib") is not None), default=None)
        evidence["finished_utc"] = datetime.now(timezone.utc).isoformat()
        sample_file.close()
        _write_json(output / "startup.json", evidence)
    return {"output_dir": str(output), "status": evidence["status"],
            "startup_json": str(output / "startup.json"), "failure": evidence["failure"]}


def main(argv: list[str] | None = None) -> int:
    """Run one startup probe and report its evidence path.

    Flow: Read checked paths → Measure one launch → Print evidence location → Return status
    """
    parser = argparse.ArgumentParser(description="Measure one bounded vLLM startup.")
    subcommands = parser.add_subparsers(dest="command", required=True)
    startup = subcommands.add_parser("startup")
    startup.add_argument("--service-config", required=True)
    startup.add_argument("--output-dir", required=True)
    startup.add_argument("--cache-root", required=True)
    startup.add_argument("--timeout-s", type=float, default=MAX_STARTUP_S)
    startup.add_argument("--max-temperature-c", type=float, default=MAX_TEMPERATURE_C)
    startup.add_argument("--allow-software-thermal-slowdown", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = asyncio.run(measure_startup(args.service_config, args.output_dir,
                                             args.cache_root, args.timeout_s,
                                             max_temperature_c=args.max_temperature_c,
                                             allow_software_thermal_slowdown=(
                                                 args.allow_software_thermal_slowdown)))
        print(json.dumps(result, indent=2, allow_nan=False))
        return 0 if result["status"] == "completed" else 1
    except (OSError, ValueError, RuntimeError, httpx.HTTPError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
