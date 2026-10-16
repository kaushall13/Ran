"""Keep response helpers and delegate service creation to the common request path.

API means application programming interface.
Use the common API for admission, deadlines, and request cleanup.
These helpers preserve existing caller response labels.

Flow: Caller supplies runtime settings → Common service created → Admission and deadlines
control requests → Helpers provide response labels
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict:
    """Read the runtime settings from the selected configuration file.

    Flow: Configuration path supplied → File opened → Settings read → Dictionary returned
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_response(
    prompt: str,
    text: str,
    cfg: dict,
    metrics: dict | None = None,
) -> dict:
    """Build a standardized response with output, model, runtime, prompt, and metrics.

    Flow: Prompt, text, settings, and optional metrics supplied → Response fields assigned →
    Response dictionary returned
    """
    return {
        "text": text,
        "model": cfg["logical_name"],
        "runtime": cfg.get("runtime", "vllm"),
        "served_model_name": cfg.get("served_model_name", ""),
        "metrics": metrics or {},
        "prompt": prompt,
    }


def route_hardcoded(cfg: dict) -> tuple[str, str]:
    """Return the model and runtime names from the configuration.

    Flow: Settings supplied → Configured model and runtime names read → Name pair returned
    """
    return cfg["logical_name"], cfg.get("runtime", "vllm")


def app(cfg: dict) -> Any:
    """Create the common service from existing runtime settings.

    Flow: Runtime settings supplied → Common service modules imported → ServiceConfig created →
    Common application returned
    """
    from inference.api import create_app
    from inference.config import ServiceConfig
    return create_app(ServiceConfig.from_runtime(cfg))
