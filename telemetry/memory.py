"""Read host resident memory with explicit current and peak labels.

RSS means resident set size. MiB means 1,048,576 bytes.
Linux process status supplies current and peak RSS. Missing measurements remain None.
Flow: Select process → Read process status → Label current and peak memory → Return sample
"""
from __future__ import annotations

import os
from pathlib import Path
import platform
import time


def get_process_rss_mb() -> float | None:
    """Return this process's peak RSS in MiB. The legacy name does not mean current RSS.

    Flow: Import resource module → Read maximum RSS → Convert platform units → Return peak or None
    """
    try:
        import resource
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return peak / (1024 ** 2 if platform.system() == "Darwin" else 1024)
    except (ImportError, OSError):
        return None


def memory_snapshot(pid: int | None = None) -> dict:
    """Return current and peak resident memory for the selected process.

    Flow: Check process identity → Read Linux status → Convert KiB to MiB → Return labelled sample
    If status is unavailable: Use self peak when possible → Keep unknown values as None
    """
    selected = os.getpid() if pid is None else pid
    if type(selected) is not int or selected <= 0:
        raise ValueError("pid must be a positive integer")
    result = {"pid": selected, "current_rss_mib": None, "peak_rss_mib": None,
              "method": "unavailable", "time_monotonic_s": time.monotonic()}
    try:
        values = {}
        for line in Path(f"/proc/{selected}/status").read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("VmRSS", "VmHWM"):
                amount, unit = value.split()
                if unit != "kB":
                    raise ValueError("unsupported process memory units")
                values[key] = float(amount) / 1024
        result.update(current_rss_mib=values.get("VmRSS"), peak_rss_mib=values.get("VmHWM"),
                      method="linux_proc_status")
    except (OSError, ValueError):
        if selected == os.getpid():
            result["peak_rss_mib"] = get_process_rss_mb()
            if result["peak_rss_mib"] is not None:
                result["method"] = "resource_peak_only"
    return result
