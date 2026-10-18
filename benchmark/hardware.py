"""Measure device copy bandwidth and matrix compute rate with small operations.

GPU means graphics processing unit. CUDA is the NVIDIA GPU programming platform.
These rates describe the selected operations. They are not theoretical hardware peaks.
Run this calibration before the engine starts.

Flow: Check device → Allocate bounded tensors → Warm operations → Time device operations →
Calculate achieved rates → Release tensors → Save calibration
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import uuid


def _elapsed_ms(torch, operation, repeats: int) -> float:
    """Time repeated device operations with device events.

    Flow: Operation supplied → Warm operation → Synchronize device → Record start and end events →
    Read average elapsed time
    """
    for _ in range(5):
        operation()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(repeats):
        operation()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) / repeats


def measure_device(repeats: int = 20) -> dict:
    """Measure achieved copy and matrix rates within a small memory budget.

    Flow: Check repeats → Import selected device library → Check device and free memory →
    Allocate tensors → Time copy and matrix operations → Calculate rates → Release allocations
    """
    if type(repeats) is not int or not 1 <= repeats <= 1000:
        raise ValueError("repeats must be an integer from 1 to 1000")
    from telemetry.gpu import sample_gpu
    before = sample_gpu()
    if before["used_mib"] is None or before["used_mib"] > 256:
        raise RuntimeError("device must be idle before calibration")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("device calibration requires CUDA")
    free, total = torch.cuda.mem_get_info()
    if free < 512 * 1024 ** 2:
        raise RuntimeError("device calibration requires 512 MiB allocation headroom")
    elements, side = 16_777_216, 1024
    source = torch.ones(elements, device="cuda", dtype=torch.bfloat16)
    target = torch.empty_like(source)
    a = torch.ones((side, side), device="cuda", dtype=torch.bfloat16)
    b, c = torch.ones_like(a), torch.empty_like(a)

    def copy():
        """Copy one bounded device tensor.

        Flow: Source tensor available → Copy into target tensor
        """
        target.copy_(source)

    def multiply():
        """Multiply two bounded matrices into an existing output tensor.

        Flow: Input matrices available → Multiply matrices → Store result
        """
        torch.mm(a, b, out=c)

    try:
        copy_ms = _elapsed_ms(torch, copy, repeats)
        matrix_ms = _elapsed_ms(torch, multiply, repeats)
        moved, operations = 2 * elements * source.element_size(), 2 * side ** 3
        return {"created_utc": datetime.now(timezone.utc).isoformat(), "device": torch.cuda.get_device_name(),
                "torch": torch.__version__, "dtype": "bfloat16", "repeats": repeats,
                "copy_bytes_read_and_written": moved, "copy_ms": copy_ms,
                "bandwidth_gbps": moved / (copy_ms / 1000) / 1e9,
                "matrix_side": side, "matrix_flops": operations, "matrix_ms": matrix_ms,
                "compute_tflops": operations / (matrix_ms / 1000) / 1e12,
                "method": "CUDA event averages after five warmup iterations; operation-specific rates"}
    finally:
        del source, target, a, b, c
        torch.cuda.empty_cache()


def main():
    """Save a calibration from the selected device environment.

    Flow: Read output option → Measure device → Create output directory → Save new artifact → Print path
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default=f"results/phase2/hardware/{uuid.uuid4().hex}.json")
    args = parser.parse_args()
    result = measure_device()
    path = Path(args.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x") as target:
        json.dump(result, target, indent=2, allow_nan=False)
    print(path)


if __name__ == "__main__":
    main()
