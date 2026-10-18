"""Run one checked Phase 2 benchmark configuration.

Use command options to change the baseline workload and arrival controls.
Keep direct engine measurements separate from gateway measurements.

Flow: Read arguments → Load baseline → Apply explicit options → Check conflicting controls →
Run experiment → Print summary and saved directory
"""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.runner import load_runtime_config, run_experiment


def main():
    """Check command options and run one benchmark.

    Flow: Parse options → Check arrival options → Update configuration → Run experiment → Print results
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/benchmark.yaml")
    parser.add_argument("--endpoint", choices=("gateway", "engine"))
    parser.add_argument("--mode", choices=("closed_loop", "open_loop"))
    parser.add_argument("--rate", type=float)
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--max-outstanding", type=int)
    parser.add_argument("--arrival", choices=("constant", "poisson"))
    parser.add_argument("--duration", type=float)
    parser.add_argument("--max-requests", type=int)
    parser.add_argument("--warmup", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--workload", choices=("simple", "medium", "short", "long", "mixed", "repeated_prefix", "unique_prefix"))
    parser.add_argument("--max-tokens", type=int)
    parser.add_argument("--out")
    args = parser.parse_args()
    cfg = load_runtime_config(args.config)
    mode = args.mode or cfg.get("mode", "closed_loop")
    if mode == "closed_loop" and (args.rate is not None or args.arrival is not None):
        parser.error("rate and arrival options require open_loop")
    if mode == "open_loop" and args.concurrency is not None:
        parser.error("concurrency requires closed_loop; use max-outstanding for open_loop")
    for option, key in (("endpoint", "endpoint"), ("mode", "mode"), ("rate", "rate_rps"),
        ("concurrency", "concurrency"), ("max_outstanding", "max_outstanding"), ("arrival", "arrival"),
        ("duration", "duration_s"), ("max_requests", "max_requests"), ("warmup", "warmup_requests"),
        ("seed", "seed"), ("out", "output_dir")):
        value = getattr(args, option)
        if value is not None:
            cfg[key] = value
    cfg["workload"] = dict(cfg.get("workload", {}))
    if args.workload is not None:
        cfg["workload"]["name"] = args.workload
    if args.max_tokens is not None:
        cfg["workload"]["max_tokens"] = args.max_tokens
    directory = asyncio.run(run_experiment(cfg))
    print((directory / "summary.json").read_text())
    print(f"Saved run: {directory}")


if __name__ == "__main__":
    main()
