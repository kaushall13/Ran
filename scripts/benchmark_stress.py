"""Run one checked stress session or report saved campaign evidence.

GPU means graphics processing unit. JSON means JavaScript Object Notation.
Flow: Read command → Check settings → Run preflight, session, or report → Return status
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from benchmark.stress_report import write_report
from benchmark.stress_suite import load_stress_config, preflight, run_session


def _parser() -> argparse.ArgumentParser:
    """Build the command parser for preflight, run, and report actions.

    Flow: Create root parser → Add checked subcommands → Return parser
    """
    parser = argparse.ArgumentParser(description="Run one safe inference stress session.")
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("preflight", "run", "report"):
        command = commands.add_parser(action)
        command.add_argument("--config", default="configs/stress_benchmark.yaml")
        if action == "run":
            command.add_argument("--session", type=int)
        if action == "report":
            command.add_argument("--campaign")
            command.add_argument("--out")
    return parser


def _campaign_path(config: dict, supplied: str | None) -> Path:
    """Resolve the campaign path from an explicit value or checked output setting.

    Flow: Checked configuration and optional path supplied → Select path → Resolve path from project root
    """
    value = supplied or config["output_dir"]
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def main() -> None:
    """Run the selected preflight, session, or report action.

    Flow: Parse command → Load settings → Run one action → Print saved result path or evidence
    """
    args = _parser().parse_args()
    config = load_stress_config(args.config)
    if args.action == "preflight":
        print(json.dumps(preflight(config), indent=2, allow_nan=False))
        return
    if args.action == "run":
        attempt = asyncio.run(run_session(config, args.session))
        print(attempt)
        return
    report = write_report(_campaign_path(config, args.campaign), args.out)
    print(report)


if __name__ == "__main__":
    main()
