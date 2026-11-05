"""Measure one engine or gateway through streamed requests and join delivery telemetry.

HTTP means Hypertext Transfer Protocol. GPU means graphics processing unit.
Keep client clocks separate from service clocks. Record chunk gaps without token timing claims.
Save warmup, request records, hardware samples, and a manifest under one unique run identity.

Flow: Check configuration → Build workload → Capture environment → Warm up → Start sampling →
Run bounded load → Drain requests → Join service delivery fields → Stop sampling → Save records and summary
"""
from __future__ import annotations

import asyncio
from dataclasses import asdict
from datetime import datetime, timezone
import json
import math
import re
from pathlib import Path
import time
from typing import Any
import uuid
from urllib.parse import urlparse

import httpx
import yaml

from inference.client import BackendInputError, EngineClient, RequestHandle
from inference.config import ROOT, load_service_config
from inference.request import InferenceRequest
from inference.streaming import StreamError, decode_events
from telemetry.environment import capture_environment, capture_model_revision, hash_config, write_manifest
from telemetry.gpu import sample_during_run, thermal_throttle_permitted
from telemetry.memory import memory_snapshot
from telemetry.metrics import RequestRecord, record
from .loadgen import run_closed_loop, run_open_loop, run_sequential
from .metrics import summarize, throughput
from .workloads import build_cases

MAX_ENGINE_METRICS_BYTES = 1024 * 1024
ENGINE_METRICS_TIMEOUT_S = 2.0
SERVICE_TELEMETRY_JOIN_TIMEOUT_S = 1.0


def load_runtime_config(path: str | Path) -> dict:
    """Read a runtime mapping for the compatibility caller.

    Flow: File path supplied → Read settings → Check mapping → Return settings
    """
    source = Path(path)
    source = source if source.is_absolute() else ROOT / source
    data = yaml.safe_load(source.read_text())
    if not isinstance(data, dict):
        raise ValueError("configuration must contain a mapping")
    return data


def load_experiment_config(source: str | Path | dict) -> dict:
    """Check benchmark controls and use one local endpoint.

    Flow: Configuration supplied → Read mapping when required → Check controls and limits →
    Return copied configuration
    """
    cfg = dict(source) if isinstance(source, dict) else load_runtime_config(source)
    allowed = {"service_config", "endpoint", "base_url", "mode", "rate_rps", "concurrency",
               "max_outstanding", "arrival", "duration_s", "max_requests", "request_timeout_s",
               "warmup_requests", "sample_interval_s", "seed", "output_dir", "workload",
               "thresholds", "allow_software_thermal_slowdown"}
    if set(cfg) - allowed:
        raise ValueError(f"unknown benchmark settings: {sorted(set(cfg) - allowed)}")
    defaults = {"service_config": "configs/service.yaml", "endpoint": "gateway", "mode": "closed_loop",
                "rate_rps": 1.0, "concurrency": 1, "max_outstanding": 8, "arrival": "constant",
                "duration_s": 10.0, "max_requests": 20, "request_timeout_s": 30.0,
                "warmup_requests": 2, "sample_interval_s": 0.5, "seed": 42,
                "output_dir": "results/phase2", "workload": {"name": "simple", "count": 20, "max_tokens": 32},
                "allow_software_thermal_slowdown": False,
                "thresholds": {"max_error_fraction": 0.5, "min_error_samples": 10,
                               "max_gpu_memory_fraction": 0.95, "max_gpu_temperature_c": 85.0}}
    cfg = {**defaults, **cfg}
    if type(cfg["allow_software_thermal_slowdown"]) is not bool:
        raise ValueError("allow_software_thermal_slowdown must be a boolean")
    if cfg["endpoint"] not in ("gateway", "engine") or cfg["mode"] not in ("closed_loop", "open_loop"):
        raise ValueError("endpoint or arrival mode is invalid")
    if cfg["arrival"] not in ("constant", "poisson"):
        raise ValueError("arrival must be constant or poisson")
    for key in ("concurrency", "max_outstanding", "max_requests", "seed", "warmup_requests"):
        value = cfg[key]
        minimum = 0 if key in ("seed", "warmup_requests") else 1
        if type(value) is not int or value < minimum:
            raise ValueError(f"{key} has an invalid integer value")
    for key in ("rate_rps", "duration_s", "request_timeout_s", "sample_interval_s"):
        value = cfg[key]
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
    if cfg["sample_interval_s"] < 0.1:
        raise ValueError("sample_interval_s must be at least 0.1")
    if not isinstance(cfg["thresholds"], dict):
        raise ValueError("thresholds must contain a mapping")
    if cfg["max_requests"] > 100_000 or cfg["warmup_requests"] > 1000 or max(cfg["concurrency"], cfg["max_outstanding"]) > 10_000:
        raise ValueError("benchmark request or capacity limit is too large")
    limits = {**defaults["thresholds"], **cfg["thresholds"]}
    if set(limits) != set(defaults["thresholds"]):
        raise ValueError("unknown stop threshold")
    for key in ("max_error_fraction", "max_gpu_memory_fraction"):
        if type(limits[key]) not in (int, float) or not math.isfinite(limits[key]) or not 0 < limits[key] <= 1:
            raise ValueError(f"{key} must be between zero and one")
    if type(limits["min_error_samples"]) is not int or limits["min_error_samples"] < 1:
        raise ValueError("min_error_samples must be positive")
    value = limits["max_gpu_temperature_c"]
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("max_gpu_temperature_c must be positive")
    cfg["thresholds"] = limits
    for key in ("service_config", "output_dir"):
        if not isinstance(cfg[key], str) or not cfg[key].strip():
            raise ValueError(f"{key} must contain a path")
    if cfg.get("base_url") is not None:
        if not isinstance(cfg["base_url"], str):
            raise ValueError("base_url must contain an address")
        address = urlparse(cfg["base_url"])
        if address.scheme != "http" or address.hostname not in ("127.0.0.1", "localhost", "::1") or address.username or address.password or address.query or address.fragment:
            raise ValueError("benchmark endpoint must be a local HTTP address without credentials")
    build_cases(cfg["workload"], cfg["seed"])
    return cfg


class BenchmarkClient:
    """Read real stream events from one selected local endpoint.

    Flow: Endpoint selected → Clients opened → Request sent → Events and usage observed →
    Completion or failure recorded → Incomplete engine work cancelled → Clients closed
    """
    def __init__(self, cfg: dict, run_id: str, transport=None):
        """Store experiment controls and prepare one engine client.

        Flow: Controls supplied → Service settings loaded → Endpoint selected → Clients prepared
        """
        self.cfg, self.run_id = cfg, run_id
        self.records: list[RequestRecord] = []
        self.service = load_service_config(cfg["service_config"])
        self.engine = EngineClient(self.service, transport=transport)
        self.http = httpx.AsyncClient(transport=transport, timeout=cfg["request_timeout_s"], trust_env=False,
                                     limits=httpx.Limits(max_connections=max(cfg["concurrency"], cfg["max_outstanding"]) + 2))
        self.url = cfg.get("base_url") or (f"http://{self.service.host}:{self.service.port}" if cfg["endpoint"] == "gateway" else self.service.base_url)
        if cfg["endpoint"] == "engine":
            self.engine.root_url = self.url.rstrip("/").removesuffix("/v1")

    async def open(self):
        """Open the shared engine transport.

        Flow: Client starts → Engine transport opened
        """
        await self.engine.open(max_connections=max(self.cfg["concurrency"], self.cfg["max_outstanding"]) + 2)

    async def close(self):
        """Close both pooled transports.

        Flow: Run ends → Gateway transport closed → Engine transport closed
        """
        try:
            await self.http.aclose()
        finally:
            await self.engine.close()

    async def send(self, case: dict, scheduled: float, *, warmup: bool = False) -> RequestRecord:
        """Measure one request and retain failure outcomes.

        Flow: Case supplied → Record send time → Dispatch stream → Observe text and usage →
        Confirm completion → Close transport → Return record
        If a request fails: Select failure outcome → Confirm direct-engine cleanup → Return failure record
        """
        sent = time.monotonic()
        identity = uuid.uuid4().hex
        row = RequestRecord(run_id=self.run_id, request_id=identity, client_request_id=identity,
                            case_id=case["case_id"], endpoint=self.cfg["endpoint"],
                            runtime=self.service.runtime, model=self.service.model["logical_name"],
                            served_model_name=self.service.model["served_model_name"], warmup=warmup,
                            requested_output_tokens=case["max_tokens"],
                            scheduled_monotonic_s=scheduled, sent_monotonic_s=sent,
                            late_send_ms=max(0.0, sent - scheduled) * 1000)
        self.records.append(row)
        handle, response, events = None, None, None
        terminal_at = None
        stamps = []
        try:
            async with asyncio.timeout(self.cfg["request_timeout_s"]):
                if self.cfg["endpoint"] == "engine":
                    request = InferenceRequest(prompt=case["prompt"], max_tokens=case["max_tokens"],
                                               priority=case["priority"], request_id=identity)
                    handle = RequestHandle(request, self.engine)
                    await self.engine.open_request(request, self.cfg["request_timeout_s"], handle)
                    response = handle.response
                    events = self.engine.stream(handle)
                else:
                    request = self.http.build_request("POST", self.url.rstrip("/") + "/generate",
                        json={"prompt": case["prompt"], "max_tokens": case["max_tokens"],
                              "priority": case["priority"], "stream": True,
                              "timeout_s": self.cfg["request_timeout_s"]},
                        headers={"X-Benchmark-Run-Id": self.run_id, "X-Benchmark-Request-Id": identity,
                                 "X-Benchmark-Warmup": "1" if warmup else "0"})
                    response = await self.http.send(request, stream=True)
                    row.request_id = response.headers.get("X-Request-Id", identity)
                    if not response.is_success:
                        await response.aread()
                        try:
                            failure = response.json()
                        except ValueError:
                            failure = {}
                        row.outcome = failure.get("reason", "invalid_input" if response.status_code == 422 else "backend_error") if isinstance(failure, dict) else "backend_error"
                        if isinstance(failure, dict):
                            row.request_id = failure.get("request_id", row.request_id)
                        row.status_code = response.status_code
                        terminal_at = time.monotonic()
                        return row
                    events = decode_events(response.aiter_lines())
                row.status_code = response.status_code
                async for event in events:
                    if event.event == "error":
                        row.outcome = (event.data or {}).get("reason", "backend_error")
                        raise StreamError(str(event.data))
                    if event.done:
                        row.outcome = "completed"
                        terminal_at = time.monotonic()
                        break
                    data = event.data or {}
                    if data.get("text"):
                        now = time.monotonic()
                        if not stamps:
                            row.first_output_monotonic_s = now
                            row.first_output_ms = (now - sent) * 1000
                        stamps.append(now)
                    usage = data.get("usage")
                    if isinstance(usage, dict):
                        for field in ("prompt_tokens", "completion_tokens"):
                            value = usage.get(field)
                            if type(value) is int and value >= 0:
                                setattr(row, field, value)
                        if row.prompt_tokens is not None or row.completion_tokens is not None:
                            row.token_count_method = "engine_reported_usage"
        except asyncio.CancelledError:
            row.outcome = "cancelled"
            raise
        except (TimeoutError, httpx.TimeoutException) as error:
            row.outcome, row.error = "client_timeout", type(error).__name__
        except BackendInputError as error:
            row.outcome, row.error = "invalid_input", str(error)[:512]
            if handle is not None and handle.response is not None:
                row.status_code = handle.response.status_code
        except Exception as error:
            row.outcome = row.outcome or "backend_error"
            row.error = str(error)[:512]
        finally:
            terminal_at = terminal_at or time.monotonic()
            from inference.concurrency import finish_cleanup

            async def cleanup():
                """Close the event iterator and confirm incomplete direct-engine cleanup.

                Flow: Iterator closed → Response closed → Incomplete engine work cancelled →
                Confirmation checked
                """
                try:
                    if events is not None:
                        await events.aclose()
                except Exception as error:
                    row.error = f"stream cleanup failed: {error}"[:512]
                    if row.outcome == "completed":
                        row.outcome = "client_cleanup_error"
                finally:
                    try:
                        if response is not None:
                            await response.aclose()
                    except Exception as error:
                        row.error = f"transport cleanup failed: {error}"[:512]
                        if row.outcome == "completed":
                            row.outcome = "client_cleanup_error"
                    finally:
                        if handle is not None and not handle.completed:
                            try:
                                row.abort_confirmed = await self.engine.cancel(handle)
                            except Exception:
                                row.abort_confirmed = False
                            if not row.abort_confirmed:
                                row.outcome = "abort_unconfirmed"

            await finish_cleanup(cleanup())
            row.finished_monotonic_s = time.monotonic()
            row.total_ms = (terminal_at - sent) * 1000
            row.chunk_gaps_ms = [(b - a) * 1000 for a, b in zip(stamps, stamps[1:])]
            if row.outcome is None:
                row.outcome = "backend_error"
        return row


async def read_engine_metrics_text(client: BenchmarkClient) -> str | None:
    """Read one identity-encoded engine metrics body within fixed limits.

    Flow: Engine metrics address selected → Stream bounded response → Return UTF-8 text or null
    """
    data = bytearray()
    try:
        async with asyncio.timeout(ENGINE_METRICS_TIMEOUT_S):
            async with client.http.stream(
                "GET", client.engine.root_url + "/metrics", timeout=ENGINE_METRICS_TIMEOUT_S,
                headers={"Accept-Encoding": "identity"},
            ) as response:
                response.raise_for_status()
                if response.headers.get("content-encoding", "identity").lower() != "identity":
                    return None
                async for chunk in response.aiter_bytes(chunk_size=16384):
                    data.extend(chunk)
                    if len(data) > MAX_ENGINE_METRICS_BYTES:
                        return None
        return data.decode("utf-8")
    except (httpx.HTTPError, TimeoutError, UnicodeDecodeError):
        return None


async def engine_metrics(client: BenchmarkClient) -> list[dict] | None:
    """Read available engine counters without assigning them to individual requests.

    Flow: Engine address selected → Read metrics → Keep finite engine values and labels → Return snapshot
    If metrics are unavailable: Return null
    """
    try:
        text = await read_engine_metrics_text(client)
        if text is None:
            return None
        values = []
        for line in text.splitlines():
            match = re.fullmatch(r'(vllm:[a-zA-Z0-9_]+)(\{.*\})?\s+([^\s]+)(?:\s+[^\s]+)?', line)
            if match:
                value = float(match.group(3))
                if math.isfinite(value):
                    values.append({"name": match.group(1), "labels": match.group(2), "value": value})
        return values or None
    except (httpx.HTTPError, ValueError):
        return None


async def warmup(client: BenchmarkClient, cases: list[dict], count: int) -> list[RequestRecord]:
    """Run separate warmup requests without including them in steady-state results.

    Flow: Warmup count supplied → Send sequential cases → Mark warmup records → Return records
    """
    return [await client.send(cases[i % len(cases)], time.monotonic(), warmup=True) for i in range(count)]


def write_run(directory: Path, records: list, samples: list, manifest: dict, results: dict) -> None:
    """Save each run artifact without overwriting existing files.

    Flow: Run data supplied → Append request records → Save hardware samples → Save manifest →
    Save summary
    """
    for row in records:
        record(row, directory / "requests.jsonl")
    if not records:
        (directory / "requests.jsonl").touch(exist_ok=False)
    with (directory / "samples.jsonl").open("x") as target:
        for sample in samples:
            target.write(json.dumps(sample, allow_nan=False) + "\n")
    write_manifest(directory / "manifest.json", manifest)
    with (directory / "summary.json").open("x") as target:
        json.dump(results, target, indent=2, allow_nan=False)


async def _join_service_records(
    path: Path, start_offset: int, run_id: str, client_request_ids: set[str],
) -> dict[str, dict]:
    """Read this run's appended gateway records, waiting briefly for stream cleanup.

    Flow: New request identities supplied → Read appended JSONL rows → Wait for exact matches → Return available records
    """
    joined = {}
    pending = b""
    offset = start_offset
    expected = set(client_request_ids)
    deadline = time.monotonic() + SERVICE_TELEMETRY_JOIN_TIMEOUT_S
    while True:
        try:
            with path.open("rb") as source:
                size = source.seek(0, 2)
                if size < offset:
                    offset, pending = 0, b""
                source.seek(offset)
                data = source.read()
                offset = source.tell()
        except FileNotFoundError:
            data = b""
        if data:
            lines = (pending + data).split(b"\n")
            pending = lines.pop()
            for line in lines:
                try:
                    item = json.loads(line)
                except (UnicodeDecodeError, ValueError):
                    continue
                if not isinstance(item, dict):
                    continue
                client_id = item.get("client_request_id")
                if item.get("run_id") == run_id and client_id in expected:
                    joined[client_id] = item
        if expected.issubset(joined) or time.monotonic() >= deadline:
            return joined
        await asyncio.sleep(0.02)


async def run_experiment(source: str | Path | dict, *, transport=None) -> Path:
    """Measure bounded load and save client and service delivery measurements.

    Flow: Check controls → Create run directory → Capture inputs → Warm up → Sample hardware → Run load → Drain work → Join service delivery fields → Save artifacts → Return directory
    """
    cfg = load_experiment_config(source)
    identity = uuid.uuid4().hex
    output = Path(cfg["output_dir"])
    output = output if output.is_absolute() else ROOT / output
    directory = output / identity
    directory.mkdir(parents=True, exist_ok=False)
    client = BenchmarkClient(cfg, identity, transport)
    telemetry_path = client.service.telemetry_path
    try:
        telemetry_start = telemetry_path.stat().st_size if cfg["endpoint"] == "gateway" else 0
    except FileNotFoundError:
        telemetry_start = 0
    cases = build_cases(cfg["workload"], cfg["seed"])
    engine_python = ROOT / (".venv" if client.service.runtime == "vllm" else ".venv-sglang") / "bin/python"
    manifest = {"schema_version": 2, "run_id": identity,
                "created_utc": datetime.now(timezone.utc).isoformat(), "config": cfg,
                "config_hash": hash_config(cfg), "workload": cases, "workload_hash": hash_config({"cases": cases}),
                "seed": cfg["seed"], "endpoint": cfg["endpoint"], "mode": cfg["mode"],
                "environment": await asyncio.to_thread(capture_environment, str(engine_python)),
                "model": capture_model_revision(ROOT / client.service.model["model_path"]),
                "settings": {"service": asdict(client.service.admission), "engine": client.service.model,
                             "timeouts": asdict(client.service.timeouts),
                             "request": {"max_output_tokens": client.service.max_output_tokens,
                                         "max_body_bytes": client.service.max_body_bytes,
                                         "max_upload_s": client.service.max_upload_s,
                                         "tokenization_timeout_s": client.service.tokenization_timeout_s}},
                "measurement": {"first_output_ms": "client send to first nonempty text event",
                                "total_ms": "client send to terminal response; finished timestamp includes cleanup",
                                "chunk_gaps_ms": "nonempty text event gaps; not exact token gaps"}}
    rows, samples, stop_reason = [], [], None
    load_stop, sample_stop = asyncio.Event(), asyncio.Event()
    completed_count = error_count = 0
    sampler = None
    result = None
    failure = None
    process_ids = {}
    started = finished = time.monotonic()

    def observe(sample):
        """Attach client memory and stop unsafe load at configured hardware limits.

        Flow: Hardware sample received → Attach process memory → Check limits → Signal load stop
        """
        nonlocal stop_reason
        sample["client_memory"] = memory_snapshot()
        for label, pid in process_ids.items():
            sample[label + "_memory"] = memory_snapshot(pid)
        used, total = sample.get("used_mib"), sample.get("total_mib")
        temperature = sample.get("temp_c")
        limits = cfg["thresholds"]
        if used is not None and total and used / total > limits["max_gpu_memory_fraction"]:
            stop_reason = "gpu_memory_threshold"
            load_stop.set()
        if temperature is not None and temperature > limits["max_gpu_temperature_c"]:
            stop_reason = "gpu_temperature_threshold"
            load_stop.set()
        if not thermal_throttle_permitted(
                sample, allow_software=cfg["allow_software_thermal_slowdown"]):
            stop_reason = ("gpu_thermal_status_unknown"
                           if sample.get("thermal_throttle") is None
                           else "gpu_thermal_throttle")
            load_stop.set()

    async def send(case, scheduled):
        """Record one measured response and enforce the error threshold.

        Flow: Case supplied → Request measured → Outcome counted → Check error fraction → Return record
        """
        nonlocal completed_count, error_count, stop_reason
        row = await client.send(case, scheduled)
        completed_count += 1
        error_count += row.outcome != "completed"
        limits = cfg["thresholds"]
        if completed_count >= limits["min_error_samples"] and error_count / completed_count > limits["max_error_fraction"]:
            stop_reason = "error_fraction_threshold"
            load_stop.set()
        return row

    try:
        await client.open()
        probes = [("engine", client.engine.root_url + "/_control/info")]
        if cfg["endpoint"] == "gateway":
            probes.append(("service", client.url.rstrip("/") + "/health"))
        for label, url in probes:
            try:
                probe = await client.http.get(url, timeout=2.0)
                data = probe.json()
                if isinstance(data, dict) and type(data.get("process_id")) is int:
                    process_ids[label] = data["process_id"]
                if label == "engine" and isinstance(data, dict):
                    manifest["environment"]["running_engine"] = {
                        "runtime": data.get("runtime"), "version": data.get("engine_version"),
                        "process_id": data.get("process_id")}
            except (httpx.HTTPError, ValueError):
                pass
        rows.extend(await warmup(client, cases, cfg["warmup_requests"]))
        if any(row.outcome != "completed" for row in rows):
            stop_reason = "warmup_failed"
        else:
            manifest["measurement"]["engine_metrics_before"] = await engine_metrics(client)
            sampler = asyncio.create_task(sample_during_run(sample_stop, cfg["sample_interval_s"], on_sample=observe))
            if cfg["mode"] == "closed_loop":
                result = await run_closed_loop(cases, send, cfg["concurrency"], cfg["duration_s"],
                                               max_requests=cfg["max_requests"], stop=load_stop)
            else:
                result = await run_open_loop(cases, send, cfg["rate_rps"], cfg["duration_s"],
                    cfg["max_outstanding"], cfg["seed"], cfg["arrival"],
                    max_requests=cfg["max_requests"], stop=load_stop)
            rows.extend(result["records"])
            started, finished = result["started_monotonic_s"], result["finished_monotonic_s"]
            manifest["measurement"]["engine_metrics_after"] = await engine_metrics(client)
    except BaseException as error:
        failure = error
        stop_reason = "run_cancelled" if isinstance(error, asyncio.CancelledError) else "runner_error"
        manifest["notes"] = f"{type(error).__name__}: {error}"[:512]
        finished = time.monotonic()
        rows = list(client.records)
    finally:
        from inference.concurrency import finish_cleanup
        sample_stop.set()
        try:
            if sampler is not None:
                samples = await finish_cleanup(sampler)
        except Exception as error:
            failure = failure or error
            stop_reason = "sampler_error"
            manifest["notes"] = f"{type(error).__name__}: {error}"[:512]
        finally:
            try:
                await finish_cleanup(client.close())
            except Exception as error:
                failure = failure or error
                stop_reason = "client_close_error"
                manifest["notes"] = f"{type(error).__name__}: {error}"[:512]
    if cfg["endpoint"] == "gateway":
        joined = await _join_service_records(
            telemetry_path, telemetry_start, identity,
            {row.client_request_id for row in rows if row.client_request_id},
        )
        for row in rows:
            server_row = joined.get(row.client_request_id)
            if server_row is not None:
                row.queue_wait_ms = server_row.get("queue_wait_ms")
                row.upstream_ms = server_row.get("upstream_ms")
                row.body_bytes = server_row.get("body_bytes")
                row.upload_ms = server_row.get("upload_ms")
                row.abort_confirmed = server_row.get("abort_confirmed")
                for name in ("max_send_ms", "response_started", "response_completed",
                             "timeout_stage", "requested_outcome"):
                    setattr(row, name, server_row.get(name))
                for name in ("tokenization_ms", "admission_prompt_tokens", "admission_count_method",
                             "token_cost", "reserved_tokens"):
                    setattr(row, name, server_row.get(name))
                if server_row.get("requested_output_tokens") is not None:
                    row.requested_output_tokens = server_row["requested_output_tokens"]
    for row in rows:
        row.run_id = identity
        row.endpoint = cfg["endpoint"]
        row.runtime = client.service.runtime
        row.model = client.service.model["logical_name"]
    manifest.update(run_status="failed" if failure else "stopped" if stop_reason else "completed", stop_reason=stop_reason,
                    started_monotonic_s=started, finished_monotonic_s=finished)
    results = summarize(rows)
    results["throughput"] = throughput(rows, started, finished) if result else None
    results["scheduled_count"] = result["scheduled_count"] if result else 0
    results["stop_reason"] = stop_reason
    write_run(directory, rows, samples, manifest, results)
    if isinstance(failure, asyncio.CancelledError):
        raise failure
    if failure is not None:
        raise RuntimeError(f"failed run saved in {directory}") from failure
    return directory


def run_single(cfg: dict | str | Path, prompts: list[str], repeat: int = 1, generate_fn=None) -> list[RequestRecord]:
    """Keep the explicit measurement callback used by compatibility tests.

    Flow: Settings supplied → Check explicit callback → Run sequential cases → Store supplied
    measurements → Return records
    """
    if generate_fn is None:
        raise ValueError("use run_experiment for measured streaming calls")
    cfg = load_runtime_config(cfg) if isinstance(cfg, (str, Path)) else cfg
    rows = []
    for _, ttft, tpot, total, tokens in run_sequential(prompts, generate_fn, repeat):
        rows.append(RequestRecord(outcome="completed", model=cfg.get("logical_name"), runtime=cfg.get("runtime"),
                                  ttft_ms=ttft, tpot_ms=tpot, total_ms=total, tokens=tokens,
                                  completion_tokens=tokens, token_count_method="caller_supplied"))
    return rows
