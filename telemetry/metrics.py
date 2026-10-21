"""Store checked request records and separate recovery events.

JSON means JavaScript Object Notation. JSONL stores one JSON record per line.
HTTP means Hypertext Transfer Protocol.
Request schema version 5 adds guarded response delivery measurements.
Accept request schema versions 2, 3, and 4 without rewriting saved records.
Keep unknown measurements as null values. Serialize file writes with a thread lock.
Reject nonfinite measurements before writing a record.

Flow: Caller supplies request or recovery fields → Check schema and measurements → Append to the correct log → Reader summarizes request outcomes
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
import threading
from typing import Any

_RECORD_LOCK = threading.Lock()
_RECOVERY_EVENTS = {"retry_failed", "recovered", "exhausted", "shutdown_unresolved", "worker_failed"}


@dataclass
class RequestRecord:
    """Store identities, timing boundaries, delivery state, token counts, and the final outcome.

    Unknown fields remain null. Stream chunk gaps do not represent exact token gaps.

    Flow: Caller supplies fields → Check schema and measurements → Copy chunk gaps → Store
    request record → Writer or summary reads fields
    """

    schema_version: int = 5
    record_kind: str = "benchmark"
    run_id: str | None = None
    case_id: str | None = None
    request_id: str | None = None
    client_request_id: str | None = None
    endpoint: str | None = None
    runtime: str | None = None
    model: str | None = None
    served_model_name: str | None = None
    outcome: str | None = None
    status_code: int | None = None
    body_bytes: int | None = None
    timeout_stage: str | None = None
    scheduled_monotonic_s: float | None = None
    sent_monotonic_s: float | None = None
    arrival_monotonic_s: float | None = None
    admitted_monotonic_s: float | None = None
    dispatched_monotonic_s: float | None = None
    first_output_monotonic_s: float | None = None
    finished_monotonic_s: float | None = None
    deadline_monotonic_s: float | None = None
    total_ms: float | None = None
    upload_ms: float | None = None
    tokenization_ms: float | None = None
    first_output_ms: float | None = None
    queue_wait_ms: float | None = None
    upstream_ms: float | None = None
    chunk_gaps_ms: list[float] = field(default_factory=list)
    prompt_tokens: int | None = None
    admission_prompt_tokens: int | None = None
    admission_count_method: str | None = None
    requested_output_tokens: int | None = None
    token_cost: int | None = None
    reserved_tokens: int | None = None
    completion_tokens: int | None = None
    token_count_method: str | None = None
    engine_ttft_ms: float | None = None
    engine_tpot_ms: float | None = None
    abort_confirmed: bool | None = None
    requested_outcome: str | None = None
    error: str | None = None
    warmup: bool = False
    late_send_ms: float | None = None
    ttft_ms: float | None = None
    tpot_ms: float | None = None
    tokens: int | None = None
    vram_mb: float | None = None
    gpu_util: float | None = None
    throughput_tps: float | None = None
    max_send_ms: float | None = None
    response_started: bool | None = None
    response_completed: bool | None = None

    def __post_init__(self) -> None:
        """Reject invalid schema labels, counts, flags, and numeric measurements.

        Flow: Stored fields read → Check schema, delivery flags, and token counts → Check finite timing values → Copy and check chunk gaps
        If a field fails: Raise ValueError
        """
        if type(self.schema_version) is not int or self.schema_version not in (2, 3, 4, 5):
            raise ValueError("schema_version must be 2, 3, 4, or 5")
        if self.record_kind not in ("benchmark", "service"):
            raise ValueError("record_kind must be benchmark or service")
        if type(self.warmup) is not bool:
            raise ValueError("warmup must be a boolean")
        if self.abort_confirmed is not None and type(self.abort_confirmed) is not bool:
            raise ValueError("abort_confirmed must be a boolean or null")
        for name in ("response_started", "response_completed"):
            value = getattr(self, name)
            if value is not None and type(value) is not bool:
                raise ValueError(f"{name} must be a boolean or null")
        if self.response_completed is True and self.response_started is not True:
            raise ValueError("response_completed requires response_started")
        if self.status_code is not None and (type(self.status_code) is not int
                                            or not 100 <= self.status_code <= 599):
            raise ValueError("status_code must be an HTTP status or null")
        if self.body_bytes is not None and (type(self.body_bytes) is not int or self.body_bytes < 0):
            raise ValueError("body_bytes must be a nonnegative integer or null")
        if self.timeout_stage is not None and (not isinstance(self.timeout_stage, str) or not self.timeout_stage):
            raise ValueError("timeout_stage must contain text or null")
        for name in ("prompt_tokens", "admission_prompt_tokens", "completion_tokens", "tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"{name} must be a nonnegative integer or null")
        for name in ("requested_output_tokens", "token_cost", "reserved_tokens"):
            value = getattr(self, name)
            if value is not None and (type(value) is not int or value < 1):
                raise ValueError(f"{name} must be a positive integer or null")
        for name in (
            "scheduled_monotonic_s", "sent_monotonic_s", "arrival_monotonic_s",
            "admitted_monotonic_s", "dispatched_monotonic_s", "first_output_monotonic_s",
            "finished_monotonic_s", "deadline_monotonic_s", "total_ms", "upload_ms", "tokenization_ms", "first_output_ms",
            "queue_wait_ms", "upstream_ms", "engine_ttft_ms", "engine_tpot_ms",
            "late_send_ms", "ttft_ms", "tpot_ms", "vram_mb", "gpu_util", "throughput_tps",
            "max_send_ms",
        ):
            _check_measurement(getattr(self, name), name)
        if (self.admission_count_method is not None
                and (not isinstance(self.admission_count_method, str) or not self.admission_count_method)):
            raise ValueError("admission_count_method must contain text or null")
        if (self.admission_prompt_tokens is not None
                and self.requested_output_tokens is not None
                and self.token_cost is not None
                and self.token_cost != self.admission_prompt_tokens + self.requested_output_tokens):
            raise ValueError("token_cost must equal admission_prompt_tokens plus requested_output_tokens")
        if (self.reserved_tokens is not None
                and self.token_cost is not None
                and self.reserved_tokens != self.token_cost):
            raise ValueError("reserved_tokens must equal token_cost when both values are known")
        self.chunk_gaps_ms = list(self.chunk_gaps_ms)
        for value in self.chunk_gaps_ms:
            _check_measurement(value, "chunk_gaps_ms", allow_none=False)


@dataclass
class RecoveryRecord:
    """Store one cleanup retry event outside request outcome statistics.

    Flow: Recovery transition received → Check identity, event, and reservation fields → Append to the sibling recovery log
    """

    schema_version: int = 1
    record_kind: str = "recovery"
    event: str = "retry_failed"
    runtime: str | None = None
    request_id: str | None = None
    instance_id: str | None = None
    run_id: str | None = None
    client_request_id: str | None = None
    warmup: bool = False
    attempt: int = 0
    elapsed_pending_ms: float = 0.0
    confirmed: bool = False
    reserved_tokens: int = 1
    retained_tokens: int = 1
    exhausted: bool = False
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        """Reject malformed recovery identity, event, timing, and capacity data.

        Flow: Recovery record read → Check schema, labels, identities, and flags → Check attempt and token fields → Check finite elapsed time → Return or raise ValueError
        """
        if type(self.schema_version) is not int or self.schema_version != 1:
            raise ValueError("recovery schema_version must be 1")
        if self.record_kind != "recovery" or self.event not in _RECOVERY_EVENTS:
            raise ValueError("invalid recovery record kind or event")
        if self.runtime not in (None, "vllm", "sglang"):
            raise ValueError("runtime must be vllm, sglang, or null")
        for name in ("request_id", "instance_id", "run_id", "client_request_id"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value):
                raise ValueError(f"{name} must contain text or null")
        if type(self.warmup) is not bool or type(self.confirmed) is not bool or type(self.exhausted) is not bool:
            raise ValueError("recovery flags must be booleans")
        if type(self.attempt) is not int or self.attempt < 0:
            raise ValueError("attempt must be a nonnegative integer")
        if (type(self.reserved_tokens) is not int or self.reserved_tokens < 1
                or type(self.retained_tokens) is not int
                or not 0 <= self.retained_tokens <= self.reserved_tokens):
            raise ValueError("recovery token counts are invalid")
        _check_measurement(self.elapsed_pending_ms, "elapsed_pending_ms", allow_none=False)
        if self.confirmed != (self.retained_tokens == 0):
            raise ValueError("confirmed recovery must retain zero tokens")
        if not self.confirmed and self.retained_tokens != self.reserved_tokens:
            raise ValueError("unconfirmed recovery must retain the full reservation")
        if self.confirmed != (self.event == "recovered"):
            raise ValueError("only a recovered event can confirm cleanup")
        if self.failure_reason is not None and self.failure_reason not in (
            "unconfirmed", "cancel_error", "release_error", "worker_error", "shutdown",
        ):
            raise ValueError("failure_reason must use a safe recovery category or null")
        if self.confirmed and self.failure_reason is not None:
            raise ValueError("confirmed recovery cannot contain a failure reason")


def _check_measurement(value: Any, name: str, *, allow_none: bool = True) -> None:
    """Check a numeric measurement without replacing a missing value.

    Flow: Value and field name supplied → Accept permitted null → Check numeric type, finite
    value, and nonnegative range → Return or raise ValueError
    """
    if value is None and allow_none:
        return
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be finite and nonnegative")


TelemetryRecord = RequestRecord


def record(rec: RequestRecord | RecoveryRecord, path: str | Path) -> None:
    """Check and append one request or recovery record under the write lock.

    Flow: Record and path supplied → Recheck measurements → Encode record → Create directory
    → Acquire write lock → Append one line
    """
    rec.__post_init__()
    encoded = json.dumps(asdict(rec), allow_nan=False)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with _RECORD_LOCK, target.open("a", encoding="utf-8") as stream:
        stream.write(encoded + "\n")


def record_outcome(path: str | Path, outcome: dict) -> None:
    """Normalize a service outcome through the shared schema before writing it.

    Unknown field names raise TypeError. Missing measurement fields remain null.

    Flow: Outcome mapping supplied → Copy fields → Assign service kind when absent → Create
    checked record → Append shared record
    """
    data = dict(outcome)
    data.setdefault("record_kind", "service")
    record(RequestRecord(**data), path)


def record_recovery(path: str | Path, event: dict) -> Path:
    """Append one checked recovery event beside the request log.

    Flow: Request log path and event received → Derive sibling recovery path → Check and append one recovery record → Return recovery path
    """
    source = Path(path)
    target = source.with_name(f"{source.stem}.recovery.jsonl")
    record(RecoveryRecord(**dict(event)), target)
    return target


def summary(path: str | Path) -> dict:
    """Read shared or legacy record fields and summarize their known outcomes.

    Missing files and empty files return an empty mapping.

    Flow: Path supplied → Read nonempty record lines → Create checked records → Summarize
    successful latency and all outcomes → Return summary
    """
    from benchmark.metrics import summarize

    target = Path(path)
    if not target.exists():
        return {}
    with target.open(encoding="utf-8") as stream:
        records = [RequestRecord(**json.loads(line)) for line in stream if line.strip()]
    return summarize(records) if records else {}
