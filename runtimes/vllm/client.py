"""Keep a blocking client for standalone commands.

HTTP means Hypertext Transfer Protocol.
Use the common asynchronous client in the service. Let this offline caller handle transport errors.

Flow: Offline caller supplies input → Input checked → Blocking completion requested →
Response read → Caller receives output or transport error
"""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import yaml


def load_config(path: str | Path) -> dict:
    """Read the selected runtime configuration file.

    Flow: Configuration path supplied → File opened → Settings read → Dictionary returned
    """
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def base_url_from_cfg(cfg: dict, host: str = "http://localhost") -> str:
    """Build the engine address from the host and configured port.

    Flow: Host and settings supplied → Configured or default port selected → Engine address
    returned
    """
    return f"{host}:{cfg.get('port', 8001)}/v1"


def chat(
    cfg: dict | str | Path,
    prompt: str,
    max_tokens: int = 128,
    base_url: str | None = None,
    timeout_s: float = 120.0,
) -> dict:
    """Check input and request an offline completion. Transport errors remain visible to the caller.

    Flow: Prompt and output limit checked → Positive timeout checked → Settings loaded when
    required → Completion payload built → Response requested → Output dictionary returned
    If input or timeout fails checks: Raise ValueError
    If transport fails: Error reaches caller
    """
    from inference.request import InferenceRequest
    InferenceRequest(prompt=prompt, max_tokens=max_tokens).validate()
    if timeout_s <= 0:
        raise ValueError("timeout_s must be positive")
    if isinstance(cfg, (str, Path)):
        cfg = load_config(cfg)
    url = (base_url or base_url_from_cfg(cfg)) + "/completions"
    payload = {
        "model": cfg["served_model_name"],
        "prompt": prompt,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode())


def smoke_test(cfg: dict | str | Path, base_url: str | None = None) -> bool:
    """Check the served model identity. Transport errors remain visible to the caller.

    Flow: Settings loaded when required → Model list requested → Served model name compared →
    Identity result returned
    If transport fails: Error reaches caller
    """
    if isinstance(cfg, (str, Path)):
        cfg = load_config(cfg)
    url = (base_url or base_url_from_cfg(cfg)) + "/models"
    with urllib.request.urlopen(url, timeout=10) as resp:
        data = json.loads(resp.read().decode())
    names = [m.get("id", "") for m in data.get("data", [])]
    return cfg["served_model_name"] in names
