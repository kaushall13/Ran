"""Prepare and compare small paired inference experiments.

JSON means JavaScript Object Notation. YAML means YAML Ain't Markup Language.
GPU means graphics processing unit.
Flow: Check recipe → Snapshot campaign → Collect ordered legs → Compare saved evidence
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from copy import deepcopy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import uuid
from datetime import datetime, timezone
from typing import Any

import httpx
import yaml

from benchmark.idea_suite import compare_suites, load_suite, read_json, run_suite
from inference.config import ROOT, load_service_config
from runtimes.settings import build_launch_spec
from telemetry.environment import capture_power_state, hash_config
from telemetry.gpu import sample_gpu

PHASE2 = ROOT / "Ideas" / "phase2"
ARTIFACT_ROOT = PHASE2 / "artifacts"
MAX_RECIPE_BYTES = 1024 * 1024
SUPPORTED_TREATMENTS = {"engine.enforce_eager"}


def _resolve(path: str | Path) -> Path:
    value = Path(path)
    return (ROOT / value).resolve() if not value.is_absolute() else value.resolve()


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    with temporary.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _read_yaml(path: Path) -> dict:
    raw = path.read_bytes()
    if len(raw) > MAX_RECIPE_BYTES:
        raise ValueError(f"configuration exceeds one mebibyte: {path}")
    value = yaml.safe_load(raw)
    if not isinstance(value, dict):
        raise ValueError(f"configuration must contain a mapping: {path}")
    return value


def _normal_service(path: Path) -> tuple[dict, dict, Path]:
    service = _read_yaml(path)
    if set(service) - {"service", "backend", "admission", "timeouts", "request", "recovery", "telemetry"}:
        raise ValueError(f"unknown service settings in {path}")
    backend = service.get("backend")
    if not isinstance(backend, dict) or set(backend) - {"runtime", "config", "base_url"}:
        raise ValueError("unsupported backend settings")
    if not isinstance(backend.get("config"), str) or not backend["config"].strip():
        raise ValueError("backend config must contain a path")
    engine_path = _resolve(backend["config"])
    if not engine_path.is_file() or not _inside(engine_path, ROOT.resolve()):
        raise ValueError("engine configuration must be an existing repository file")
    engine = _read_yaml(engine_path)
    if engine.get("runtime") != "vllm":
        raise ValueError("the initial controlled comparison supports vLLM")
    runtime_cfg = load_service_config(path)
    if runtime_cfg.runtime != "vllm":
        raise ValueError("the initial controlled comparison supports vLLM")
    normalized = deepcopy(service)
    normalized["backend"]["config"] = "<engine-config>"
    normalized.setdefault("telemetry", {})["path"] = "<leg-telemetry>"
    engine["model_path"] = str(_resolve(engine["model_path"]))
    for key, default in (("dtype", "bfloat16"), ("port", 8001), ("max_model_len", 4096),
                         ("max_num_seqs", 2), ("tensor_parallel_size", 1),
                         ("gpu_memory_utilization", 0.85), ("enforce_eager", True)):
        engine.setdefault(key, default)
    return normalized, engine, engine_path


def _differences(old: Any, new: Any, prefix: str = "") -> dict[str, tuple[Any, Any]]:
    if isinstance(old, dict) and isinstance(new, dict):
        result = {}
        for key in old.keys() | new.keys():
            name = f"{prefix}.{key}" if prefix else key
            result.update(_differences(old.get(key), new.get(key), name))
        return result
    return {} if old == new else {prefix: (old, new)}


def load_recipe(path: str | Path) -> dict:
    """Load one recipe and check its paths, treatment, and pair count.

    Flow: Bounded YAML read → Check fields → Resolve services → Check declared change → Return recipe
    """
    source = _resolve(path)
    recipe = _read_yaml(source)
    required = {"version", "mode", "baseline_service", "candidate_service", "suite", "pairs"}
    if set(recipe) != required or recipe.get("version") != 1 or type(recipe.get("version")) is not int:
        raise ValueError("recipe must contain version 1 and the required fields")
    mode, pairs = recipe["mode"], recipe["pairs"]
    if mode not in ("control", "treatment"):
        raise ValueError("mode must be control or treatment")
    expected_pairs = 1 if mode == "control" else 3
    if type(pairs) is not int or pairs != expected_pairs:
        raise ValueError(f"{mode} mode requires {expected_pairs} pair(s)")
    names = ("baseline_service", "candidate_service", "suite")
    if any(not isinstance(recipe[key], str) or not recipe[key].strip() for key in names):
        raise ValueError("service and suite paths must contain text")
    paths = {key: _resolve(recipe[key]) for key in names}
    for key, selected in paths.items():
        if not selected.is_file() or not _inside(selected, ROOT):
            raise ValueError(f"{key} must name an existing repository file")
    old_service, old_engine, old_engine_path = _normal_service(paths["baseline_service"])
    new_service, new_engine, new_engine_path = _normal_service(paths["candidate_service"])
    diffs = _differences(old_service, new_service)
    diffs.update(_differences(old_engine, new_engine, "engine"))
    if mode == "control" and diffs:
        raise ValueError("control configurations must be identical")
    if mode == "treatment" and (len(diffs) != 1 or next(iter(diffs)) not in SUPPORTED_TREATMENTS):
        raise ValueError("treatment mode permits one engine.enforce_eager change")
    load_suite(paths["suite"])
    return {**recipe, "source": str(source), "paths": {key: str(value) for key, value in paths.items()},
            "old_engine_path": str(old_engine_path), "new_engine_path": str(new_engine_path),
            "differences": {key: list(value) for key, value in diffs.items()},
            "suite_hash": hashlib.sha256(paths["suite"].read_bytes()).hexdigest()}


def _condition_order(recipe: dict) -> list[tuple[int, str]]:
    if recipe["mode"] == "control":
        return [(1, "A"), (1, "B")]
    return [(1, "A"), (1, "B"), (2, "B"), (2, "A"), (3, "A"), (3, "B")]


def prepare_comparison(config_path: str | Path) -> Path:
    """Snapshot a checked recipe and build ordered, leg-owned service files.

    Flow: Check recipe → Create campaign → Copy suite and settings → Save leg plan → Return path
    """
    recipe = load_recipe(config_path)
    if not _inside(ARTIFACT_ROOT.resolve(), PHASE2.resolve()):
        raise ValueError("artifact root must remain inside Ideas/phase2")
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    folder = ARTIFACT_ROOT / f"controlled-comparison-{uuid.uuid4().hex}"
    folder.mkdir(exist_ok=False)
    (folder / "inputs").mkdir()
    suite_snapshot = folder / "inputs" / "suite.yaml"
    suite_snapshot.write_bytes(Path(recipe["paths"]["suite"]).read_bytes())
    legs = []
    for number, condition in _condition_order(recipe):
        source_service = Path(recipe["paths"]["baseline_service" if condition == "A" else "candidate_service"])
        service_data = _read_yaml(source_service)
        engine_source = Path(recipe["old_engine_path"] if condition == "A" else recipe["new_engine_path"])
        leg_id = f"pair-{number:02d}-{condition}"
        leg_dir = folder / leg_id
        leg_dir.mkdir()
        engine_target, service_target = leg_dir / "engine.yaml", leg_dir / "service.yaml"
        engine_data = _read_yaml(engine_source)
        engine_target.write_text(yaml.safe_dump(engine_data, sort_keys=False), encoding="utf-8")
        service_data["backend"]["config"] = str(engine_target)
        service_data.setdefault("telemetry", {})["path"] = str(leg_dir / "service.jsonl")
        service_target.write_text(yaml.safe_dump(service_data, sort_keys=False), encoding="utf-8")
        cfg = load_service_config(service_target)
        interpreter = ROOT / ".venv" / "bin" / "python"
        spec = build_launch_spec(cfg.runtime, dict(cfg.model), interpreter)
        (leg_dir / "launch.json").write_text(json.dumps(spec, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        legs.append({"id": leg_id, "pair": number, "condition": condition, "status": "prepared",
                     "directory": str(leg_dir), "service_config": str(service_target),
                     "suite_snapshot": str(suite_snapshot), "launch": spec,
                     "run_directory": None, "instance_id": None})
    recipe_copy = folder / "recipe.yaml"
    recipe_copy.write_bytes(Path(recipe["source"]).read_bytes())
    campaign = {"schema_version": 1, "campaign_id": folder.name,
                "created_utc": datetime.now(timezone.utc).isoformat(), "status": "prepared",
                "mode": recipe["mode"], "recipe": str(recipe_copy), "recipe_hash": hash_config(recipe),
                "suite_hash": recipe["suite_hash"], "differences": recipe["differences"],
                "legs": legs, "comparisons": None}
    _atomic_json(folder / "manifest.json", campaign)
    return folder


@contextmanager
def _campaign_lock(folder: Path):
    stream = (folder / ".collector.lock").open("a+")
    try:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another collector owns this campaign") from error
        yield
    finally:
        fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
        stream.close()


def _service_observations(cfg, expected_version: str) -> dict:
    """Check the running gateway and engine identity before and after a leg.

    Flow: Service config supplied → Read health, readiness, and engine info → Check idle state → Return observations
    """
    engine_root = f"http://127.0.0.1:{cfg.model.get('port', 8001)}"
    with httpx.Client(timeout=2.0) as client:
        health = client.get(f"http://{cfg.host}:{cfg.port}/health")
        ready = client.get(f"http://{cfg.host}:{cfg.port}/ready")
        info = client.get(engine_root + "/_control/info")
    for response in (health, ready, info):
        response.raise_for_status()
    h, r, e = health.json(), ready.json(), info.json()
    admission = h.get("admission", {})
    idle = (r.get("ready") is True and h.get("ok") is True
            and admission.get("in_flight") == 0 and admission.get("queued") == 0
            and admission.get("reserved_tokens_in_flight") == 0
            and h.get("abort_pending") == 0 and not any(e.get("active", {}).values()))
    if (not idle or e.get("runtime") != cfg.runtime or not e.get("instance_id")
            or e.get("engine_version") != expected_version
            or h.get("model") != cfg.model.get("logical_name")):
        raise RuntimeError("gateway or engine is not ready, idle, or identity-matched")
    return {"gateway_pid": h.get("process_id"), "engine_pid": e.get("process_id"),
            "runtime": e.get("runtime"), "engine_version": e.get("engine_version"),
            "instance_id": e.get("instance_id"), "idle": idle}


def _conditions() -> dict:
    power, gpu = capture_power_state(), sample_gpu()
    if power.get("line_status") != "online":
        raise RuntimeError("external power must be online before collection")
    if gpu.get("temp_c") is None or gpu.get("used_mib") is None:
        raise RuntimeError("GPU temperature and memory observations are required")
    if gpu["temp_c"] > 85:
        raise RuntimeError("GPU temperature exceeds the collection limit")
    if gpu.get("thermal_throttle") is True:
        raise RuntimeError("GPU reports an active thermal throttle")
    return {"power": power, "gpu": gpu}


def collect_leg(campaign_dir: str | Path, leg_id: str) -> Path:
    """Collect the next prepared leg from an operator-started idle service.

    Flow: Lock campaign → Check next leg and conditions → Mark active → Run suite → Check final identity → Save status
    On error: Preserve completed subruns and mark the leg failed
    """
    folder = _resolve(campaign_dir)
    if not _inside(folder, PHASE2.resolve()) or not folder.is_dir():
        raise ValueError("campaign must be inside Ideas/phase2")
    with _campaign_lock(folder):
        manifest_path = folder / "manifest.json"
        campaign = read_json(manifest_path)
        pending = next((leg for leg in campaign["legs"] if leg["status"] != "completed"), None)
        if pending is None or pending["id"] != leg_id or pending["status"] != "prepared":
            raise ValueError("collect legs in the saved order, once each")
        leg = pending
        cfg = load_service_config(leg["service_config"])
        conditions, before = _conditions(), _service_observations(cfg, leg["launch"]["engine_version"])
        if any(old["instance_id"] == before["instance_id"]
               for old in campaign["legs"] if old["status"] == "completed"):
            raise ValueError("restart the engine and gateway before collecting another leg")
        previous = next((old for old in reversed(campaign["legs"])
                         if old["status"] == "completed"), None)
        if previous:
            previous_temp = previous["conditions_after"]["gpu"].get("temp_c")
            current_temp = conditions["gpu"].get("temp_c")
            if previous_temp is not None and current_temp is not None and abs(previous_temp - current_temp) > 3:
                raise ValueError("wait for comparable GPU temperature before the next leg")
        leg.update(status="running", conditions_before=conditions, service_before=before)
        campaign["status"] = "running"
        _atomic_json(manifest_path, campaign)
        try:
            run_dir = asyncio.run(run_suite(
                leg["suite_snapshot"], label=leg_id, service_config=leg["service_config"],
                output_dir=str(Path(leg["directory"]) / "benchmark"), repeats=1))
            suite = read_json(run_dir / "suite.json")
            after = _service_observations(cfg, leg["launch"]["engine_version"])
            conditions_after = _conditions()
            if before["instance_id"] != after["instance_id"]:
                raise RuntimeError("engine instance changed during collection")
            leg.update(status="completed", run_directory=str(run_dir), suite_status=suite["status"],
                       service_after=after, conditions_after=conditions_after)
        except BaseException as error:
            leg.update(status="failed", failure=f"{type(error).__name__}: {error}"[:512])
            campaign["status"] = "incomplete"
            _atomic_json(manifest_path, campaign)
            raise
        campaign["status"] = "completed" if all(item["status"] == "completed" for item in campaign["legs"]) else "running"
        _atomic_json(manifest_path, campaign)
        return Path(leg["run_directory"])


def compare_campaign(campaign_dir: str | Path) -> dict:
    """Compare complete saved legs with the existing suite compatibility rules.

    Flow: Read campaign → Require complete legs → Compare each pair → Save paired result → Return evidence
    """
    folder = _resolve(campaign_dir)
    if not _inside(folder, PHASE2.resolve()):
        raise ValueError("campaign must be inside Ideas/phase2")
    path = folder / "manifest.json"
    campaign = read_json(path)
    if campaign.get("mode") not in ("control", "treatment") or not isinstance(campaign.get("legs"), list):
        raise ValueError("campaign manifest has an invalid mode or leg list")
    expected = _condition_order({"mode": campaign.get("mode")})
    actual = [(leg.get("pair"), leg.get("condition")) for leg in campaign.get("legs", [])]
    if actual != expected or any(leg.get("status") != "completed" for leg in campaign["legs"]):
        raise ValueError("campaign has incomplete legs")
    pairs = []
    for number in sorted({leg["pair"] for leg in campaign["legs"]}):
        legs = {leg["condition"]: leg for leg in campaign["legs"] if leg["pair"] == number}
        run_a = Path(legs["A"]["run_directory"]).resolve()
        run_b = Path(legs["B"]["run_directory"]).resolve()
        if not _inside(run_a, folder) or not _inside(run_b, folder):
            raise ValueError("suite artifacts must remain inside the campaign directory")
        a = read_json(run_a / "suite.json")
        b = read_json(run_b / "suite.json")
        result = compare_suites(a, b)
        pairs.append({"pair": number, "compatible": result["compatible"],
                      "reasons": result["reasons"], "setting_changes": result["setting_changes"],
                      "metrics": result["metrics"]})
    output = {"campaign_id": campaign["campaign_id"], "mode": campaign["mode"],
              "valid": all(pair["compatible"] for pair in pairs), "pairs": pairs,
              "interpretation": "Exploratory observations. A valid comparison does not require a speedup."}
    campaign["comparisons"] = output
    _atomic_json(path, campaign)
    _atomic_json(folder / "comparison.json", output)
    return output


def main(argv: list[str] | None = None) -> int:
    """Prepare, collect, or compare one campaign from the command line.

    Flow: Parse command → Run bounded operation → Print result → Return status
    """
    parser = argparse.ArgumentParser(description="Collect and compare controlled inference runs.")
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--config", default="Ideas/phase2/controlled-comparison.yaml")
    collect = commands.add_parser("collect")
    collect.add_argument("--campaign", required=True)
    collect.add_argument("--leg", required=True)
    compare = commands.add_parser("compare")
    compare.add_argument("--campaign", required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "prepare":
            print(prepare_comparison(args.config))
            return 0
        if args.command == "collect":
            print(collect_leg(args.campaign, args.leg))
            return 0
        print(json.dumps(compare_campaign(args.campaign), indent=2, allow_nan=False))
        return 0
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, httpx.HTTPError) as error:
        parser.error(str(error))
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
