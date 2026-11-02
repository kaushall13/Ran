"""Profile complete gateway requests with Nsight Systems.

GPU means graphics processing unit.
CUDA means the NVIDIA GPU programming platform.
NVTX means NVIDIA Tools Extension.
GIL means global interpreter lock.
API means application programming interface.
ID means identifier.
JSON means JavaScript Object Notation.
JSONL means JSON Lines, with one JSON record on each line.
WSL means Windows Subsystem for Linux.
Nsight Systems records host and GPU events inside one client request range.
Service records retain stage timings.

Flow: Lock → Preflight → Start services → Warm up → Capture → Join rows → Stop services → Save evidence
"""
from __future__ import annotations

import argparse
import asyncio
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
import uuid

import httpx
import yaml

from inference.config import ROOT, load_service_config
from telemetry.environment import capture_environment, capture_model_revision, hash_config, write_manifest
from telemetry.metrics import RequestRecord, record

PROFILE_CASES = {
    "short": "fact-extraction",
    "long-prefill": "long-prefill-short-answer",
    "long-decode": "short-prefill-long-decode",
    "admission-wait": "fact-extraction",
}
CAPTURE_RANGE = "idea6_capture"
STRESS_CONFIG = "configs/stress_benchmark_rerun2.yaml"
SUITE_CONFIG = "configs/idea_benchmark.yaml"
OUTPUT_DIR = "results/idea6"
STATS_REPORTS = ("cuda_gpu_kern_sum", "cuda_gpu_mem_time_sum", "cuda_api_sum",
                 "nvtx_sum", "osrt_sum")
SERVICE_FIELDS = (
    "upload_ms", "tokenization_ms", "queue_wait_ms", "upstream_ms", "max_send_ms",
    "response_started", "response_completed", "abort_confirmed", "timeout_stage",
    "requested_outcome", "admission_prompt_tokens", "admission_count_method",
    "token_cost", "reserved_tokens",
)


def _resolve(path: str | Path) -> Path:
    """Resolve a path from the project root.

    Flow: Path supplied → Anchor relative path at the project root → Return an absolute path
    """
    value = Path(path)
    return (value if value.is_absolute() else ROOT / value).resolve()


def _project_path(path: Path) -> str:
    """Return a project-relative path for a child process.

    Flow: Absolute path supplied → Check the project boundary → Return relative text or raise
    """
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError as error:
        raise ValueError("profile artifacts must stay inside the project") from error


def load_profile_plan(name: str, suite_source: str | Path = SUITE_CONFIG) -> dict:
    """Select one fixed request and any required admission blockers.

    Flow: Profile name and suite supplied → Load the fixed cases → Select target and blockers → Return the plan
    """
    if name not in PROFILE_CASES:
        raise ValueError(f"unsupported profile case: {name}")
    from benchmark.idea_suite import load_suite

    cases = {case["case_id"]: case for case in load_suite(suite_source)["expanded_cases"]}
    target = cases[PROFILE_CASES[name]]
    if name != "admission-wait":
        return {"name": name, "target": dict(target), "blockers": []}
    blocker = dict(cases["short-prefill-long-decode"])
    return {"name": name, "target": dict(target),
            "blockers": [{**blocker, "case_id": f"admission-blocker-{index}"} for index in (1, 2)]}


def _benchmark_targets(plans: list[dict]) -> list[dict]:
    """Give each profile a unique client record label.

    Flow: Profile plans supplied → Copy each target → Apply unique profile names → Return cases
    """
    return [{**plan["target"], "case_id": plan["name"]} for plan in plans]


def build_nsys_command(nsys: str, output_base: Path, worker: list[str], count: int) -> list[str]:
    """Build a bounded Nsight Systems capture command.

    Flow: Tool, output, worker, and range count supplied → Check the count → Return the command
    """
    if type(count) is not int or not 1 <= count <= len(PROFILE_CASES):
        raise ValueError("capture count must be from one to four")
    return [
        nsys, "profile", "--output", str(output_base),
        "--trace=cuda,nvtx,osrt,python-gil", "--cuda-trace-scope=process-tree",
        "--sample=none", "--cpuctxsw=process-tree",
        "--capture-range=nvtx", f"--nvtx-capture={CAPTURE_RANGE}",
        f"--capture-range-end=repeat:{count}:defer", "--wait=all", *worker,
    ]


def correlate_service_records(records: list[RequestRecord], service_rows: list[dict]) -> None:
    """Join service stages by shared request identity.

    Flow: Client and service records supplied → Index service identities → Copy known stage fields
    """
    joined = {(item.get("run_id"), item.get("client_request_id")): item
              for item in service_rows if isinstance(item, dict)}
    for row in records:
        service = joined.get((row.run_id, row.client_request_id))
        if service is not None:
            for name in SERVICE_FIELDS:
                setattr(row, name, service.get(name))


def request_summary(row: RequestRecord | None, service: dict | None, trace: str | None) -> dict:
    """Keep precomputed stage durations separate from cross-process timestamps.

    Flow: Client row, service row, and trace path supplied → Copy measured values → Return summary
    """
    return {
        "case_id": None if row is None else row.case_id,
        "client_request_id": None if row is None else row.client_request_id,
        "outcome": None if row is None else row.outcome,
        "status_code": None if row is None else row.status_code,
        "client_total_ms": None if row is None else row.total_ms,
        "client_first_output_ms": None if row is None else row.first_output_ms,
        "queue_wait_ms": None if service is None else service.get("queue_wait_ms"),
        "upload_ms": None if service is None else service.get("upload_ms"),
        "tokenization_ms": None if service is None else service.get("tokenization_ms"),
        "upstream_ms": None if service is None else service.get("upstream_ms"),
        "send_ms": None if service is None else service.get("max_send_ms"),
        "completion_tokens": None if row is None else row.completion_tokens,
        "service_record_found": service is not None,
        "trace": trace,
    }


def _read_json(path: Path) -> dict:
    """Read one JSON object.

    Flow: File path supplied → Decode JSON → Check object type → Return data or raise
    """
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected an object in {path}")
    return value


def _read_jsonl(path: Path) -> list[dict]:
    """Read JSON Lines records from one file.

    Flow: File path supplied → Read nonempty lines → Decode object records → Return rows
    """
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            value = json.loads(line)
            if isinstance(value, dict):
                rows.append(value)
    return rows


def _write_json(path: Path, value: dict) -> None:
    """Write one finite JSON object.

    Flow: Destination and mapping supplied → Create parent → Encode finite JSON → Write file
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def _write_service_config(source: str | Path, destination: Path) -> None:
    """Create an isolated service configuration for one profile run.

    Flow: Source and destination supplied → Redirect telemetry → Extend the queue wait → Save YAML
    """
    data = yaml.safe_load(_resolve(source).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("service configuration must contain a mapping")
    data.setdefault("telemetry", {})["path"] = _project_path(destination.parent / "service_requests.jsonl")
    data.setdefault("admission", {})["max_queue_wait_s"] = 30.0
    destination.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")


@contextmanager
def _campaign_lock(path: Path):
    """Hold the Idea 5 lock while one profile uses the GPU.

    Flow: Lock path supplied → Require Linux flock → Acquire exclusive lock → Yield → Release lock
    """
    if os.name != "posix":
        raise RuntimeError("run live profiles from the WSL project environment")
    import fcntl

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("another Idea 5 or Idea 6 GPU run is active") from error
        try:
            yield
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)


def _nsys_path(value: str | None) -> str:
    """Find the Nsight Systems command.

    Flow: Explicit path or environment value supplied → Check the command path → Return it or raise
    """
    selected = value or os.environ.get("NSYS_PATH") or shutil.which("nsys")
    if not selected:
        raise FileNotFoundError("set NSYS_PATH or pass --nsys with the Nsight Systems executable")
    path = Path(selected)
    if path.is_absolute() and not path.is_file():
        raise FileNotFoundError(f"Nsight Systems executable does not exist: {path}")
    return str(path) if path.is_absolute() else selected


def _ordered_traces(output_base: Path) -> list[Path]:
    """Return trace files created from one or more capture ranges.

    Flow: Output base supplied → Find Nsight reports → Sort by capture order → Return paths
    """
    traces = list(output_base.parent.glob(f"{output_base.name}*.nsys-rep"))

    def capture_order(path: Path) -> tuple[int, int, str]:
        suffix = path.stem[len(output_base.name):]
        if not suffix:
            return 0, 0, path.name
        if len(suffix) > 1 and suffix[0] in ".-" and suffix[1:].isdigit():
            return 1, int(suffix[1:]), path.name
        return 2, 0, path.name

    return sorted(traces, key=capture_order)


def _export_stats(nsys: str, trace: Path) -> list[dict]:
    """Save selected Nsight Systems summaries beside one trace.

    Flow: Tool and trace supplied → Run each summary report → Save output and status → Return artifacts
    """
    directory = trace.parent / "stats"
    directory.mkdir(parents=True, exist_ok=True)
    artifacts = []
    for report_name in STATS_REPORTS:
        destination = directory / f"{trace.stem}-{report_name}.txt"
        command = [nsys, "stats", "--report", report_name, "--format", "column", str(trace)]
        try:
            result = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=180)
            output = result.stdout + ("\n" + result.stderr if result.stderr else "")
            destination.write_text(output, encoding="utf-8")
            artifacts.append({"report": report_name, "path": _project_path(destination),
                              "status": "complete" if result.returncode == 0 else "failed",
                              "return_code": result.returncode})
        except (OSError, subprocess.SubprocessError) as error:
            destination.write_text(f"{type(error).__name__}: {error}\n", encoding="utf-8")
            artifacts.append({"report": report_name, "path": _project_path(destination),
                              "status": "failed", "error": type(error).__name__})
    return artifacts


def _load_records(path: Path) -> list[RequestRecord]:
    """Decode checked benchmark records.

    Flow: JSON Lines path supplied → Read object rows → Create checked records → Return rows
    """
    return [RequestRecord(**item) for item in _read_jsonl(path)]


def _profile_rows(run_dir: Path, worker: dict, traces: list[Path]) -> list[dict]:
    """Join client and gateway rows for each captured target.

    Flow: Worker identities and traces supplied → Read request rows → Join service records → Return case summaries
    """
    records = _load_records(run_dir / "requests.jsonl")
    services = _read_jsonl(run_dir / "service_requests.jsonl")
    correlate_service_records(records, services)
    records_by_identity = {(row.run_id, row.client_request_id): row for row in records}
    services_by_identity = {
        (row.get("run_id"), row.get("client_request_id")): row for row in services
    }
    case_items = worker.get("cases", [])
    aligned_traces = traces if len(traces) == len(case_items) else []
    result = []
    for index, item in enumerate(case_items):
        identity = (worker.get("run_id"), item.get("target_client_request_id"))
        row = records_by_identity.get(identity)
        service = services_by_identity.get(identity)
        trace = _project_path(aligned_traces[index]) if aligned_traces else None
        result.append({"name": item.get("name"),
                       "target": request_summary(row, service, trace),
                       "blockers": item.get("blockers", [])})
    return result


def _manifest(run_id: str, cfg: dict, service_path: Path, suite_path: Path,
              service, command: list[str], nsys_version: str, cases: list[dict]) -> dict:
    """Build the allowed run manifest fields.

    Flow: Run identity and controls supplied → Capture environment and model → Record settings → Return manifest
    """
    engine_python = ROOT / ".venv" / "bin" / "python"
    return {
        "schema_version": 1, "run_id": run_id,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "environment": capture_environment(str(engine_python)),
        "model": capture_model_revision(service.model["model_path"]),
        "config": {"stress_config": cfg["source"], "service_config": _project_path(service_path),
                   "suite_config": _project_path(suite_path)},
        "config_hash": hash_config({"stress": cfg["controls"], "service": cfg["service"], "cases": cases}),
        "workload": cases, "workload_hash": hash_config({"cases": cases}), "seed": cfg["seed"],
        "command": command,
        "settings": {
            "runtime": service.runtime, "engine": service.model,
            "admission": {
                "max_in_flight": service.admission.max_in_flight,
                "max_queued": service.admission.max_queued,
                "max_queue_wait_s": service.admission.max_queue_wait_s,
                "max_tokens_in_flight": service.admission.max_tokens_in_flight,
            },
            "timeouts": {"total_budget_s": service.timeouts.total_budget_s,
                         "max_total_s": service.timeouts.max_total_s},
            "nsys_version": nsys_version,
        },
        "measurement": {
            "capture": "Each NVTX range starts before client send and ends after the terminal response.",
            "client_clock": "Client durations use the client process clock.",
            "service_clock": "Service durations use service records from one process.",
            "clock_policy": "Do not subtract timestamps from different processes.",
            "trace": "CUDA, NVTX, operating system runtime, Python GIL, and process-tree context switches.",
        },
        "artifacts": {"service_config": _project_path(service_path)},
        "run_status": "running", "stop_reason": None,
    }


def _run_nsys(command: list[str], run_dir: Path, timeout_s: float) -> int:
    """Run Nsight Systems and stop its process group after a timeout.

    Flow: Command and output folder supplied → Start owned process group → Wait or stop group → Return status
    """
    log = (run_dir / "nsys.log").open("wb")
    process = subprocess.Popen(
        command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
        env={**os.environ, "NSYS_NVTX_PROFILER_REGISTER_ONLY": "0"},
        start_new_session=True,
    )
    try:
        try:
            return process.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise TimeoutError("Nsight Systems capture exceeded its time limit")
    finally:
        log.close()


def run_profiles(
    *, stress_source: str | Path = STRESS_CONFIG, suite_source: str | Path = SUITE_CONFIG,
    output_dir: str | Path = OUTPUT_DIR, nsys: str | None = None,
    selected: list[str] | None = None, timeout_s: float = 1200.0,
) -> Path:
    """Run one locked profile campaign with one engine process.

    Flow: Check Linux → Lock Idea 5 → Preflight → Capture traces → Save evidence → Return the run folder
    If capture fails: Preserve logs and incomplete evidence
    """
    if os.name != "posix":
        raise RuntimeError("run live profiles from WSL with the project virtual environment")
    if type(timeout_s) not in (int, float) or not math.isfinite(timeout_s) or timeout_s <= 0:
        raise ValueError("timeout_s must be finite and positive")
    names = list(PROFILE_CASES) if selected is None else list(selected)
    if not names or len(names) > len(PROFILE_CASES) or len(set(names)) != len(names):
        raise ValueError("select one to four unique profile cases")
    for name in names:
        if name not in PROFILE_CASES:
            raise ValueError(f"unsupported profile case: {name}")

    from benchmark.stress_suite import load_stress_config, preflight

    stress = load_stress_config(stress_source)
    campaign_dir = _resolve(stress["output_dir"])
    output_root = _resolve(output_dir)
    if output_root == campaign_dir or campaign_dir in output_root.parents:
        raise ValueError("Idea 6 output must not be inside the Idea 5 campaign")
    nsys_path = _nsys_path(nsys)
    version = subprocess.run([nsys_path, "--version"], cwd=ROOT, capture_output=True,
                             text=True, timeout=15)
    nsys_version = (version.stdout or version.stderr).strip()[:512]
    if version.returncode != 0:
        raise RuntimeError(f"Nsight Systems version check failed: {nsys_version}")
    run_id = uuid.uuid4().hex
    run_dir = output_root / f"profile-{run_id}"

    with _campaign_lock(campaign_dir / ".active-session.lock"):
        gate = preflight({**stress, "output_dir": _project_path(output_root)})
        run_dir.mkdir(parents=True, exist_ok=False)
        service_path = run_dir / "service.yaml"
        _write_service_config(stress["service_config"], service_path)
        suite_path = _resolve(suite_source)
        plans = [load_profile_plan(name, suite_path) for name in names]
        workload = [plan["target"] for plan in plans]
        service = load_service_config(service_path)
        worker = [
            sys.executable, "-m", "experiments.profile_request", "_worker",
            "--stress-config", str(_resolve(stress_source)),
            "--service-config", str(service_path), "--suite-config", str(suite_path),
            "--run-dir", str(run_dir), "--run-id", run_id, "--cases", *names,
        ]
        trace_base = run_dir / "request-profile"
        command = build_nsys_command(nsys_path, trace_base, worker, len(names))
        manifest_cfg = {
            "source": str(stress_source), "controls": stress,
            "service": service_path.read_text(encoding="utf-8"), "seed": stress["seed"],
        }
        manifest = _manifest(run_id, manifest_cfg, service_path, suite_path, service,
                            command, nsys_version, workload)
        manifest["artifacts"].update({
            "trace_base": _project_path(trace_base),
            "client_records": _project_path(run_dir / "requests.jsonl"),
            "service_records": _project_path(run_dir / "service_requests.jsonl"),
            "nsys_log": _project_path(run_dir / "nsys.log"),
        })
        _write_json(run_dir / "preflight.json", gate)
        write_manifest(run_dir / "manifest.json", manifest)
        return_code, stop_reason = None, None
        try:
            return_code = _run_nsys(command, run_dir, timeout_s)
            if return_code != 0:
                stop_reason = f"nsys_exit_{return_code}"
        except (OSError, subprocess.SubprocessError, TimeoutError) as error:
            stop_reason = f"{type(error).__name__}: {error}"[:512]

        worker_path = run_dir / "worker.json"
        worker_data = _read_json(worker_path) if worker_path.exists() else {}
        traces = _ordered_traces(trace_base)
        cases = _profile_rows(run_dir, worker_data, traces)
        stats = [{"trace": _project_path(trace), "reports": _export_stats(nsys_path, trace)}
                 for trace in traces]
        complete = (
            return_code == 0 and worker_data.get("status") == "complete"
            and len(traces) == len(names) and len(cases) == len(names)
            and all(
                profile["target"]["client_request_id"] is not None
                and profile["target"]["outcome"] == "completed"
                and profile["target"]["service_record_found"]
                for profile in cases
            )
        )
        if not complete and stop_reason is None:
            if return_code != 0:
                stop_reason = f"nsys_exit_{return_code}"
            elif worker_data.get("status") != "complete":
                stop_reason = worker_data.get("stop_reason") or "worker_incomplete"
            elif len(traces) != len(names):
                stop_reason = "capture_count_mismatch"
            elif len(cases) != len(names):
                stop_reason = "profile_count_mismatch"
            else:
                stop_reason = "target_request_join_missing"
        if complete and any(
            case["name"] == "admission-wait"
            and (case["target"]["queue_wait_ms"] is None or case["target"]["queue_wait_ms"] <= 0)
            for case in cases
        ):
            complete, stop_reason = False, "admission_wait_not_observed"
        summary = {
            "schema_version": 1, "run_id": run_id,
            "run_status": "complete" if complete else "incomplete",
            "stop_reason": stop_reason or worker_data.get("stop_reason"),
            "preflight": gate, "profiles": cases, "stats": stats,
            "worker": worker_data, "nsys_exit_code": return_code,
        }
        _write_json(run_dir / "summary.json", summary)
        manifest.update(
            run_status="completed" if complete else "failed",
            stop_reason=summary["stop_reason"], finished_monotonic_s=time.monotonic(),
        )
        manifest["artifacts"].update({
            "summary": _project_path(run_dir / "summary.json"),
            "worker": _project_path(worker_path) if worker_data else None,
            "traces": [_project_path(trace) for trace in traces], "stats": stats,
        })
        write_manifest(run_dir / "manifest.json", manifest)
        write_report(output_root)
    return run_dir


def _format(value) -> str:
    """Format one measurement without turning an unknown value into zero.

    Flow: Measurement supplied → Check type and finiteness → Return a value or unknown
    """
    if type(value) not in (int, float) or not math.isfinite(value):
        return "unknown"
    return f"{value:.2f}"


def write_report(output_dir: str | Path = OUTPUT_DIR) -> Path:
    """Write a report from saved profile summaries.

    Flow: Output directory supplied → Read saved summaries → List timings and traces → Save report path
    """
    root = _resolve(output_dir)
    lines = [
        "# Idea 6 request profiles", "",
        "GPU means graphics processing unit.",
        "CUDA means the NVIDIA GPU programming platform.",
        "NVTX means NVIDIA Tools Extension.",
        "Keep client and service clocks separate.",
        "Nsight Systems traces contain the CUDA and host timeline for each request range.", "",
        "| Profile | Outcome | Client total ms | First output ms | Upload ms | Tokenization ms | Queue wait ms | Upstream ms | Send ms | Trace |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    summaries = sorted(root.glob("profile-*/summary.json")) if root.exists() else []
    for path in summaries:
        for profile in _read_json(path).get("profiles", []):
            target = profile.get("target", {})
            trace = target.get("trace")
            if trace:
                trace_path = _resolve(trace)
                link = f"[{trace_path.name}]({trace_path.relative_to(root).as_posix()})"
            else:
                link = "missing"
            values = (
                profile.get("name", "unknown"), target.get("outcome") or "unknown",
                _format(target.get("client_total_ms")), _format(target.get("client_first_output_ms")),
                _format(target.get("upload_ms")), _format(target.get("tokenization_ms")),
                _format(target.get("queue_wait_ms")), _format(target.get("upstream_ms")),
                _format(target.get("send_ms")), link,
            )
            lines.append("| " + " | ".join(map(str, values)) + " |")
    lines += [
        "", "Use the adjacent stats files to inspect CUDA kernels, memory operations, host calls, and request markers.",
        "Open each Nsight report file in Nsight Systems to inspect execution and idle intervals.",
        "Request stage durations come from one process. Do not subtract timestamps from different processes.", "",
    ]
    destination = root / "report.md"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


async def _wait_for_admission(service, process_count: int, timeout_s: float = 20.0) -> dict:
    """Wait until the gateway uses every active slot.

    Flow: Service and slot count supplied → Poll health → Return a full-capacity snapshot or raise
    """
    deadline = time.monotonic() + timeout_s
    url = f"http://{service.host}:{service.port}/health"
    async with httpx.AsyncClient(trust_env=False, timeout=2.0) as client:
        while time.monotonic() < deadline:
            response = await client.get(url)
            if response.status_code == 200:
                body = response.json()
                admission = body.get("admission", {}) if isinstance(body, dict) else {}
                if admission.get("in_flight") == process_count and admission.get("queued") == 0:
                    return admission
            await asyncio.sleep(0.05)
    raise TimeoutError("admission blockers did not occupy every active slot")


@contextmanager
def _nvtx_range():
    """Mark one client request as the Nsight capture range.

    Flow: Request capture starts → Push the fixed NVTX range → Yield → Pop the range
    """
    from torch.cuda import nvtx

    nvtx.range_push(CAPTURE_RANGE)
    try:
        yield
    finally:
        nvtx.range_pop()


def _task_request_id(task: asyncio.Task) -> str | None:
    """Read a completed blocker identity without hiding a failed task.

    Flow: Task supplied → Check cancellation and result → Return its identity or unknown
    """
    if task.cancelled():
        return None
    try:
        row = task.result()
    except Exception:
        return None
    return row.client_request_id if isinstance(row, RequestRecord) else None


async def _worker(args: argparse.Namespace) -> None:
    """Start one service and capture each selected request range.

    Flow: Worker controls supplied → Start owned services → Warm engine → Capture requests → Save rows → Stop services
    If a request fails: Save partial rows and stop owned services
    """
    from benchmark.runner import BenchmarkClient, load_experiment_config
    from benchmark.stress_suite import _wait_ready, load_stress_config, start_services, stop_services

    run_dir = Path(args.run_dir)
    stress = load_stress_config(args.stress_config)
    stress["service_config"] = _project_path(Path(args.service_config))
    stress["output_dir"] = _project_path(run_dir)
    service = load_service_config(args.service_config)
    plans = [load_profile_plan(name, args.suite_config) for name in args.cases]
    targets = _benchmark_targets(plans)
    bench_cfg = load_experiment_config({
        "service_config": stress["service_config"], "endpoint": "gateway", "mode": "closed_loop",
        "concurrency": 2, "max_outstanding": 4, "duration_s": 60.0, "max_requests": 8,
        "request_timeout_s": 60.0, "warmup_requests": 0, "sample_interval_s": 0.5,
        "seed": stress["seed"], "workload": {"cases": targets},
    })
    client = BenchmarkClient(bench_cfg, args.run_id)
    processes, task_list, measured = {}, [], []
    status, stop_reason, engine_id = "failed", None, None
    try:
        loop = asyncio.get_running_loop()
        current = asyncio.current_task()
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.add_signal_handler(sig, current.cancel)
        processes = await start_services(stress, run_dir, service)
        engine_id = await _wait_ready(service, processes)
        await client.open()
        warmup = await client.send(
            {"case_id": "warmup", "prompt": "Return only the integer 4 + 5.",
             "max_tokens": 8, "priority": 1},
            time.monotonic(), warmup=True,
        )
        if warmup.outcome != "completed":
            raise RuntimeError(f"engine warmup failed: {warmup.outcome}")
        for plan, target_case in zip(plans, targets):
            blockers = []
            if plan["blockers"]:
                blockers = [asyncio.create_task(client.send(item, time.monotonic()))
                            for item in plan["blockers"]]
                task_list.extend(blockers)
                await _wait_for_admission(service, len(plan["blockers"]))
            with _nvtx_range():
                target = await client.send(target_case, time.monotonic())
            measured.append((plan["name"], target, blockers))
            if blockers:
                await asyncio.gather(*blockers)
        status = "complete"
    except BaseException as error:
        stop_reason = f"{type(error).__name__}: {error}"[:512]
        if isinstance(error, asyncio.CancelledError):
            raise
    finally:
        for task in task_list:
            if not task.done():
                task.cancel()
        if task_list:
            await asyncio.gather(*task_list, return_exceptions=True)
        try:
            await client.close()
        except Exception as error:
            stop_reason = stop_reason or f"client_close_{type(error).__name__}"
        try:
            await stop_services(processes)
        except Exception as error:
            stop_reason = stop_reason or f"service_stop_{type(error).__name__}"
        services = _read_jsonl(run_dir / "service_requests.jsonl")
        correlate_service_records(client.records, services)
        for row in client.records:
            record(row, run_dir / "requests.jsonl")
        case_rows = []
        for name, target, blockers in measured:
            case_rows.append({
                "name": name, "case_id": target.case_id,
                "target_client_request_id": target.client_request_id,
                "outcome": target.outcome, "queue_wait_ms": target.queue_wait_ms,
                "blockers": [identity for task in blockers
                             if (identity := _task_request_id(task)) is not None],
            })
        if status == "complete":
            status = "complete" if all(item["outcome"] == "completed" for item in case_rows) else "failed"
            if any(item["name"] == "admission-wait"
                   and (item["queue_wait_ms"] is None or item["queue_wait_ms"] <= 0)
                   for item in case_rows):
                status, stop_reason = "failed", "admission_wait_not_observed"
        if stop_reason:
            status = "failed"
        _write_json(run_dir / "worker.json", {
            "run_id": args.run_id, "status": status, "stop_reason": stop_reason,
            "engine_instance_id": engine_id, "cases": case_rows,
            "request_count": len(client.records),
        })
    if status != "complete":
        raise RuntimeError(stop_reason or "one or more profiled requests did not complete")


def _parser() -> argparse.ArgumentParser:
    """Build the preflight, capture, report, and worker commands.

    Flow: Root parser created → Add public actions → Add private worker action → Return parser
    """
    parser = argparse.ArgumentParser(description="Profile complete inference requests with Nsight Systems.")
    commands = parser.add_subparsers(dest="action", required=True)
    preflight = commands.add_parser("preflight", help="check the Idea 5 GPU and service gates")
    preflight.add_argument("--stress-config", default=STRESS_CONFIG)
    run = commands.add_parser("run", help="capture selected fixed request profiles")
    run.add_argument("--stress-config", default=STRESS_CONFIG)
    run.add_argument("--suite-config", default=SUITE_CONFIG)
    run.add_argument("--output-dir", default=OUTPUT_DIR)
    run.add_argument("--nsys")
    run.add_argument("--timeout", type=float, default=1200.0)
    run.add_argument("--case", action="append", choices=tuple(PROFILE_CASES))
    report = commands.add_parser("report", help="write a report from saved profile evidence")
    report.add_argument("--output-dir", default=OUTPUT_DIR)
    worker = commands.add_parser("_worker", help=argparse.SUPPRESS)
    worker.add_argument("--stress-config", required=True)
    worker.add_argument("--service-config", required=True)
    worker.add_argument("--suite-config", required=True)
    worker.add_argument("--run-dir", required=True)
    worker.add_argument("--run-id", required=True)
    worker.add_argument("--cases", nargs="+", choices=tuple(PROFILE_CASES), required=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    """Run one selected profile action.

    Flow: Parse action → Check controls → Run preflight, capture, report, or worker → Print result
    """
    args = _parser().parse_args(argv)
    if args.action == "preflight":
        from benchmark.stress_suite import load_stress_config, preflight

        print(json.dumps(preflight(load_stress_config(args.stress_config)), indent=2, allow_nan=False))
    elif args.action == "run":
        path = run_profiles(
            stress_source=args.stress_config, suite_source=args.suite_config,
            output_dir=args.output_dir, nsys=args.nsys,
            selected=args.case, timeout_s=args.timeout,
        )
        print(path)
    elif args.action == "report":
        print(write_report(args.output_dir))
    else:
        asyncio.run(_worker(args))


if __name__ == "__main__":
    main()
