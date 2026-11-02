"""Start the selected engine with its separate dependency environment.

Resolve environment and model paths from the repository root.
Print the command for review, or replace this process with the engine process.

Flow: Startup arguments received → Load service settings → Select engine environment → Build
checked server command → Print command or replace launcher process
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
from pathlib import Path
import shlex
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> None:
    """Read service settings and execute the selected engine command with its own interpreter.

    Flow: Read arguments → Load configuration → Select interpreter → Check interpreter exists →
    Build runtime command → Print command or execute engine from repository root
    If interpreter is absent: Raise FileNotFoundError
    """
    from inference.config import load_service_config
    from runtimes.settings import build_launch_spec

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/service.yaml")
    parser.add_argument("--print-command", action="store_true")
    parser.add_argument("--check", action="store_true", help="check settings and print launch evidence")
    args = parser.parse_args()
    cfg = load_service_config(args.config)
    environment = ".venv" if cfg.runtime == "vllm" else ".venv-sglang"
    interpreter = ROOT / environment / "bin/python"
    if not interpreter.exists():
        raise FileNotFoundError(f"engine interpreter is missing: {interpreter}")
    if args.check:
        spec = build_launch_spec(cfg.runtime, dict(cfg.model), interpreter)
        print(json.dumps(spec, ensure_ascii=False, allow_nan=False, indent=2))
        return
    module = importlib.import_module(f"runtimes.{cfg.runtime}.serve")
    command = module.build_server_command(dict(cfg.model), str(interpreter))
    if args.print_command:
        print(shlex.join(command))
        return
    os.chdir(ROOT)
    os.execv(str(interpreter), command)


if __name__ == "__main__":
    main()
