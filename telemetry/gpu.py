"""Sample the selected graphics processing unit (GPU) without importing an engine.

Missing or unsupported measurements remain None. MiB means 1,048,576 bytes.
Flow: Select device → Query nvidia-smi once → Check fields → Return timestamped sample
"""
from __future__ import annotations

import asyncio
import csv
import math
from pathlib import Path
from collections.abc import Callable
import shutil
import subprocess
import time


def _smi_query(fields: str, device_index: int = 0) -> str | None:
    """Read one bounded query for the selected device.

    Flow: Check device → Find executable → Run query → Return first row or None
    """
    if type(device_index) is not int or device_index < 0:
        raise ValueError("device_index must be a nonnegative integer")
    executable = shutil.which("nvidia-smi")
    fallback = Path("/usr/lib/wsl/lib/nvidia-smi")
    if executable is None and fallback.is_file():
        executable = str(fallback)
    if executable is None:
        return None
    try:
        result = subprocess.run(
            [executable, f"--id={device_index}", f"--query-gpu={fields}",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=3.0, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return result.stdout.strip().splitlines()[0]
    except (OSError, subprocess.SubprocessError):
        pass
    return None


def _number(value: str) -> float | None:
    """Return a finite nonnegative measurement or None.

    Flow: Field received → Convert number → Check range → Return value or None
    """
    try:
        number = float(value.strip())
        return number if math.isfinite(number) and number >= 0 else None
    except ValueError:
        return None


def sample_gpu(device_index: int = 0) -> dict:
    """Return one timestamped sample. Preserve unavailable fields as None.

    Flow: Set sample time → Query seven fields → Parse row → Return measurements
    """
    keys = ("used_mib", "total_mib", "utilization_pct", "temp_c", "power_w",
            "driver_version", "name")
    sample = {"time_monotonic_s": time.monotonic(), "device_index": device_index,
              **dict.fromkeys(keys)}
    line = _smi_query("memory.used,memory.total,utilization.gpu,temperature.gpu,"
                      "power.draw,driver_version,name", device_index)
    if line is not None:
        values = next(csv.reader([line]))
        if len(values) == len(keys):
            for key, value in zip(keys, values):
                sample[key] = (_number(value) if key in keys[:5]
                               else value.strip() if value.strip() not in ("", "N/A", "[N/A]") else None)
    return sample


def get_gpu_util() -> float | None:
    """Return utilization percent for device zero, or None.

    Flow: Sample device → Select utilization field → Return value
    """
    return sample_gpu()["utilization_pct"]


def get_vram() -> tuple[float | None, float | None]:
    """Return used and total device memory in MiB, or None fields.

    Flow: Sample device → Select memory fields → Return used and total values
    """
    sample = sample_gpu()
    return sample["used_mib"], sample["total_mib"]


async def sample_during_run(stop: asyncio.Event, interval_s: float = 0.5,
                            device_index: int = 0,
                            on_sample: Callable[[dict], None] | None = None) -> list[dict]:
    """Sample until the stop event is set. Run each query in a worker thread.

    Flow: Check interval → Sample in thread → Apply optional callback → Wait for interval or stop → Repeat → Return samples
    """
    if not math.isfinite(interval_s) or interval_s < 0.1:
        raise ValueError("interval_s must be finite and at least 0.1 seconds")
    samples = []
    while not stop.is_set():
        sample = await asyncio.to_thread(sample_gpu, device_index)
        if on_sample is not None:
            on_sample(sample)
        samples.append(sample)
        try:
            await asyncio.wait_for(stop.wait(), timeout=interval_s)
        except TimeoutError:
            continue
    return samples
