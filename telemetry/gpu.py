"""Sample the selected graphics processing unit (GPU) without importing an engine.

Missing or unsupported measurements remain None. MiB means 1,048,576 bytes.
Flow: Select device → Query GPU counters → Check returned fields → Return timestamped sample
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


_BASE_KEYS = ("used_mib", "total_mib", "utilization_pct", "temp_c", "power_w",
             "driver_version", "name")
_EXTRA_KEYS = ("graphics_clock_mhz", "sm_clock_mhz", "memory_clock_mhz",
               "pstate", "clock_event_reasons")
_NUMERIC_KEYS = {"used_mib", "total_mib", "utilization_pct", "temp_c", "power_w",
                 "graphics_clock_mhz", "sm_clock_mhz", "memory_clock_mhz"}
_GPU_FIELDS = ("memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw,"
               "driver_version,name,clocks.current.graphics,clocks.current.sm,"
               "clocks.current.memory,pstate,clocks_event_reasons.active")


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


def _thermal_throttle(reasons: str | None) -> bool | None:
    """Read thermal throttle bits from the active clock-event mask.

    Flow: Clock-event value supplied → Parse hexadecimal mask → Check thermal bits → Return true, false, or None
    """
    if not isinstance(reasons, str) or not reasons.strip():
        return None
    value = reasons.strip()
    try:
        mask = int(value, 0)
    except ValueError:
        lowered = value.casefold()
        if "thermal" in lowered or "temperature" in lowered:
            return True
        return None
    thermal_mask = 0x20 | 0x40
    return bool(mask & thermal_mask)


def sample_gpu(device_index: int = 0) -> dict:
    """Return one timestamped sample. Preserve unavailable fields as None.

    Flow: Set sample time → Query supported fields → Parse numeric and text values → Return sample
    """
    sample = {"time_monotonic_s": time.monotonic(), "device_index": device_index,
              **dict.fromkeys((*_BASE_KEYS, *_EXTRA_KEYS, "thermal_throttle"))}
    line = _smi_query(_GPU_FIELDS, device_index)
    if line is None:
        return sample
    values = next(csv.reader([line]))
    keys = (*_BASE_KEYS, *_EXTRA_KEYS)
    if len(values) not in (len(_BASE_KEYS), len(keys)):
        return sample
    for key, value in zip(keys, values):
        text = value.strip()
        if key in _NUMERIC_KEYS:
            sample[key] = _number(text)
        elif text not in ("", "N/A", "[N/A]"):
            sample[key] = text
    reasons = sample["clock_event_reasons"]
    sample["thermal_throttle"] = _thermal_throttle(reasons)
    return sample


def _smi_process_query(device_index: int = 0) -> str | None:
    """Read process memory for one GPU with a short timeout.

    Flow: Check device → Find NVIDIA System Management Interface → Query compute processes → Return rows or None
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
            [executable, f"--id={device_index}",
             "--query-compute-apps=pid,process_name,used_memory",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=1.0, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return result.stdout if result.returncode == 0 else None


def sample_gpu_processes(device_index: int = 0) -> list[dict] | None:
    """Return compute process identifiers and device memory when available.

    Flow: Query the selected GPU → Parse process rows → Return rows, an empty list, or None
    If the driver query fails: Return None.
    """
    raw = _smi_process_query(device_index)
    if raw is None:
        return None
    processes = []
    try:
        rows = csv.reader(raw.splitlines(), skipinitialspace=True)
        for row in rows:
            if not row:
                continue
            if len(row) != 3:
                return None
            process_id = int(row[0].strip())
            process_name = row[1].strip()
            if process_id <= 0 or not process_name:
                return None
            processes.append({
                "process_id": process_id,
                "process_name": process_name,
                "used_mib": _number(row[2]),
            })
    except ValueError:
        return None
    return sorted(processes, key=lambda row: row["process_id"])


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
