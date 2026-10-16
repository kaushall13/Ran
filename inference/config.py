"""Read checked settings for one model service.

YAML means YAML Ain't Markup Language.
Resolve file paths from the repository root. Permit one service worker and one backend.
Keep engine settings in the selected runtime file.

Flow: Service file selected → Resolve repository paths → Read service and runtime settings →
Build limits → Check configuration → Return ServiceConfig
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

from .concurrency import ConcurrencyConfig
from .timeout import TimeoutPolicy

ROOT = Path(__file__).resolve().parents[1]


def _initial_admission() -> ConcurrencyConfig:
    """Return initial admission limits for two active calls and eight waiters.

    Flow: Initial limits requested → Create ConcurrencyConfig for two active calls and eight
    waiters → Check limits → Return configuration
    """
    return ConcurrencyConfig(max_in_flight=2, max_queued=8, max_queue_wait_s=2.0)


@dataclass
class ServiceConfig:
    """Store service addresses, request limits, and the selected model settings.

    Flow: Caller supplies service and model settings → Store settings and defaults → Caller
    checks configuration → Settings select one backend
    """

    runtime: str = "vllm"
    model: dict[str, Any] = field(default_factory=dict)
    base_url: str = "http://127.0.0.1:8001/v1"
    host: str = "127.0.0.1"
    port: int = 8000
    workers: int = 1
    admission: ConcurrencyConfig = field(default_factory=_initial_admission)
    timeouts: TimeoutPolicy = field(default_factory=TimeoutPolicy)
    max_output_tokens: int = 512
    telemetry_path: Path = ROOT / "results/service/requests.jsonl"
    cleanup_timeout_s: float = 5.0

    @classmethod
    def from_runtime(cls, model: dict[str, Any]) -> "ServiceConfig":
        """Convert an existing runtime mapping to common service settings.

        Flow: Runtime mapping received → Copy model settings → Build backend address → Create
        service settings → Check settings → Return configuration
        """
        cfg = cls(runtime=model.get("runtime", "vllm"), model=dict(model),
                  base_url=f"http://127.0.0.1:{model.get('port', 8001)}/v1")
        return validate_service_config(cfg)


def validate_service_config(cfg: ServiceConfig) -> ServiceConfig:
    """Reject invalid addresses, model names, capacity settings, and worker counts.

    Flow: Configuration received → Check runtime, worker, and addresses → Check output settings →
    Check engine model settings and capacity → Check admission and timeout policies → Return
    configuration
    If a setting fails: Setting check → Raise ValueError
    """
    import math

    if cfg.runtime not in ("vllm", "sglang") or cfg.model.get("runtime", cfg.runtime) != cfg.runtime:
        raise ValueError("runtime must select one matching backend")
    if type(cfg.workers) is not int or cfg.workers != 1:
        raise ValueError("service requires one worker")
    if type(cfg.port) is not int or not 1 <= cfg.port <= 65535:
        raise ValueError("service port must be between 1 and 65535")
    address = urlparse(cfg.base_url)
    if address.scheme not in ("http", "https") or not address.hostname or address.query or address.fragment:
        raise ValueError("backend base_url must contain an HTTP address")
    if address.username or address.password or address.path.rstrip("/") != "/v1":
        raise ValueError("backend address must end in /v1 without credentials")
    if address.port == cfg.port and address.hostname == cfg.host:
        raise ValueError("service and backend ports must differ")
    if type(cfg.max_output_tokens) is not int or cfg.max_output_tokens < 1:
        raise ValueError("max_output_tokens must be a positive integer")
    if not math.isfinite(cfg.cleanup_timeout_s) or cfg.cleanup_timeout_s <= 0:
        raise ValueError("cleanup_timeout_s must be finite and positive")
    from runtimes.settings import check_engine_settings
    check_engine_settings(dict(cfg.model))
    if cfg.admission.max_in_flight > cfg.model.get("max_num_seqs", 2):
        raise ValueError("admission capacity must not exceed configured engine capacity")
    if cfg.max_output_tokens > cfg.model.get("max_model_len", 4096):
        raise ValueError("output limit must not exceed model context capacity")
    cfg.admission.__post_init__()
    cfg.timeouts.__post_init__()
    return cfg


def load_service_config(path: str | Path) -> ServiceConfig:
    """Read service and runtime files. Resolve their paths from the repository root.

    Flow: Path received → Resolve service path → Read service mapping → Read runtime mapping →
    Create admission and timeout policies → Build service settings → Check and return
    configuration
    If file or settings fail: Read or check → Propagate error
    """
    source = Path(path)
    if not source.is_absolute():
        source = ROOT / source
    data = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("service file must contain a mapping")
    service, backend = data.get("service", {}), data["backend"]
    model_path = ROOT / backend["config"]
    model = yaml.safe_load(model_path.read_text(encoding="utf-8"))
    if not isinstance(model, dict):
        raise ValueError("runtime file must contain a mapping")
    return validate_service_config(ServiceConfig(
        runtime=backend["runtime"], model=model, base_url=backend["base_url"],
        host=service.get("host", "127.0.0.1"), port=service.get("port", 8000),
        workers=service.get("workers", 1),
        admission=ConcurrencyConfig.from_dict(data.get("admission", {})),
        timeouts=TimeoutPolicy.from_dict(data.get("timeouts", {})),
        max_output_tokens=data.get("request", {}).get("max_output_tokens", 512),
        telemetry_path=ROOT / data.get("telemetry", {}).get("path", "results/service/requests.jsonl"),
        cleanup_timeout_s=data.get("timeouts", {}).get("cleanup_timeout_s", 5.0),
    ))
