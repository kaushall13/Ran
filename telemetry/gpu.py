"""Sample the selected graphics processing unit (GPU) without importing an engine.

Missing or unsupported measurements remain None. MiB means 1,048,576 bytes.
Flow: Select device → Query GPU counters → Check returned fields → Return timestamped sample
"""
from __future__ import annotations

import asyncio
import csv
import math
import os
from pathlib import Path
import platform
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
_WINDOWS_THERMAL_FIELDS = "temperature.gpu,clocks_event_reasons.active"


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


def _is_wsl() -> bool:
    """Return whether this process runs in Windows Subsystem for Linux (WSL)."""
    release = platform.release().casefold()
    return bool(os.environ.get("WSL_INTEROP") or os.environ.get("WSL_DISTRO_NAME")
                or "microsoft" in release)


def _windows_smi_query(fields: str, device_index: int = 0) -> str | None:
    """Read one GPU query through the Windows host driver from WSL."""
    if type(device_index) is not int or device_index < 0:
        raise ValueError("device_index must be a nonnegative integer")
    executable = shutil.which("nvidia-smi.exe")
    fallback = Path("/mnt/c/Windows/System32/nvidia-smi.exe")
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


def _clock_event_bit(reasons: str | None, bit: int) -> bool | None:
    if not isinstance(reasons, str) or not reasons.strip():
        return None
    try:
        return bool(int(reasons.strip(), 0) & bit)
    except ValueError:
        lowered = reasons.casefold()
        names = {0x20: ("sw thermal", "software thermal"),
                 0x40: ("hw thermal", "hardware thermal"),
                 0x4: ("sw power cap", "software power cap")}
        if any(name in lowered for name in names.get(bit, ())):
            return True
        if "not active" in lowered or "inactive" in lowered or lowered in {"none", "0"}:
            return False
        return None


def thermal_throttle_permitted(sample: dict, *, allow_software: bool = False) -> bool:
    """Accept a clear thermal state, or a known software slowdown when scoped."""
    aggregate = sample.get("thermal_throttle") if isinstance(sample, dict) else None
    if aggregate is False:
        return (sample.get("software_thermal_slowdown") is not True
                and sample.get("hardware_thermal_slowdown") is not True)
    return (allow_software is True and aggregate is True
            and sample.get("software_thermal_slowdown") is True
            and sample.get("hardware_thermal_slowdown") is False)


def sample_gpu(device_index: int = 0) -> dict:
    """Return one timestamped sample. Preserve unavailable fields as None.

    Flow: Set sample time → Query supported fields → Parse numeric and text values → Return sample
    """
    host_source = _is_wsl()
    sample = {"time_monotonic_s": time.monotonic(), "device_index": device_index,
              "telemetry_source": "wsl_nvidia_smi" if host_source else "nvidia_smi",
              "thermal_throttle_source": "windows_host_nvidia_smi" if host_source else "nvidia_smi",
              "host_temp_c": None, "host_clock_event_reasons": None,
              **dict.fromkeys((*_BASE_KEYS, *_EXTRA_KEYS, "thermal_throttle",
                               "software_thermal_slowdown", "hardware_thermal_slowdown",
                               "software_power_cap"))}
    line = _smi_query(_GPU_FIELDS, device_index)
    if line is not None:
        values = next(csv.reader([line]))
        keys = (*_BASE_KEYS, *_EXTRA_KEYS)
        if len(values) in (len(_BASE_KEYS), len(keys)):
            for key, value in zip(keys, values):
                text = value.strip()
                if key in _NUMERIC_KEYS:
                    sample[key] = _number(text)
                elif text not in ("", "N/A", "[N/A]"):
                    sample[key] = text
    if host_source:
        host_line = _windows_smi_query(_WINDOWS_THERMAL_FIELDS, device_index)
        if host_line is not None:
            host_values = next(csv.reader([host_line]))
            if len(host_values) == 2:
                sample["host_temp_c"] = _number(host_values[0])
                event_reasons = host_values[1].strip()
                if event_reasons not in ("", "N/A", "[N/A]"):
                    sample["host_clock_event_reasons"] = event_reasons
        sample["thermal_throttle"] = _thermal_throttle(sample["host_clock_event_reasons"])
        event_reasons = sample["host_clock_event_reasons"]
    else:
        sample["thermal_throttle"] = _thermal_throttle(sample["clock_event_reasons"])
        event_reasons = sample["clock_event_reasons"]
    sample["software_thermal_slowdown"] = _clock_event_bit(event_reasons, 0x20)
    sample["hardware_thermal_slowdown"] = _clock_event_bit(event_reasons, 0x40)
    sample["software_power_cap"] = _clock_event_bit(event_reasons, 0x4)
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
