"""Run the fixed idea benchmark against one running model service.

Start the engine and gateway before this command. The command does not own those processes.
Flow: Read options → Check suite → Run profiles → Save comparison and report → Print artifact path
"""
from __future__ import annotations

import argparse
import asyncio
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark.idea_suite import run_suite


def main() -> None:
    """Read benchmark options and save one uniquely named suite.

    Flow: Parse arguments → Run suite → Print saved directory
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/idea_benchmark.yaml")
    parser.add_argument("--service-config", default="configs/service.yaml")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", default="results/idea-benchmark")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--compare", help="Previous suite.json path")
    parser.add_argument("--protection", action="store_true", help="Run separate live behavior checks after performance profiles")
    args = parser.parse_args()
    directory = asyncio.run(run_suite(args.config, label=args.label, service_config=args.service_config,
                                     output_dir=args.out, repeats=args.repeats,
                                     previous=args.compare, protection=args.protection))
    print(f"Saved suite: {directory}")


if __name__ == "__main__":
    main()
