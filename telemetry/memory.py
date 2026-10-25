"""Read host resident memory with explicit current and peak labels.

RSS means resident set size. PSS means proportional set size.
MiB means 1,048,576 bytes. Missing measurements remain None.
Flow: Select process → Read procfs data → Label memory values → Return sample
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


def host_memory_snapshot() -> dict:
    """Return host memory and swap values from Linux procfs.

    Flow: Read meminfo and vmstat → Convert kilobytes to MiB → Return host sample
    If required fields are missing: Keep those measurements as None
    """
    result = {"time_monotonic_s": time.monotonic(), "total_mib": None,
              "available_mib": None, "swap_total_mib": None, "swap_used_mib": None,
              "method": "unavailable"}
    try:
        fields = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            name, _, raw = line.partition(":")
            parts = raw.split()
            if name in ("MemTotal", "MemAvailable", "SwapTotal", "SwapFree") and len(parts) >= 2:
                if parts[1] != "kB":
                    raise ValueError("unsupported host memory units")
                fields[name] = float(parts[0]) / 1024
        result.update(total_mib=fields.get("MemTotal"), available_mib=fields.get("MemAvailable"),
                      swap_total_mib=fields.get("SwapTotal"),
                      swap_used_mib=(max(0.0, fields["SwapTotal"] - fields["SwapFree"])
                                     if "SwapTotal" in fields and "SwapFree" in fields else None),
                      method="linux_proc_meminfo")
    except (OSError, ValueError):
        pass
    return result


def process_tree_snapshot(pids: list[int] | tuple[int, ...]) -> dict:
    """Return complete resident and proportional memory for the selected process trees.

    Flow: Check root identities → Read process parents → Select descendants → Read smaps_rollup
    → Sum RSS and PSS → Return counts and coverage
    If any process sample is missing: Keep aggregate measurements as None
    """
    if not isinstance(pids, (list, tuple)) or any(type(pid) is not int or pid <= 0 for pid in pids):
        raise ValueError("pids must contain positive integers")
    roots = set(pids)
    parents = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            raw = (entry / "stat").read_text()
            close = raw.rfind(")")
            fields = raw[close + 2:].split()
            parents[int(entry.name)] = int(fields[1])
        except (OSError, ValueError, IndexError):
            continue
    selected = set(roots)
    changed = True
    while changed:
        changed = False
        for pid, parent in parents.items():
            if parent in selected and pid not in selected:
                selected.add(pid)
                changed = True
    rss, pss, sampled = 0.0, 0.0, 0
    for pid in selected:
        try:
            values = {}
            for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
                name, _, raw = line.partition(":")
                if name in ("Rss", "Pss"):
                    values[name] = float(raw.split()[0]) / 1024
            if "Rss" not in values or "Pss" not in values:
                raise ValueError("memory mapping data is incomplete")
            rss += values["Rss"]
            pss += values["Pss"]
            sampled += 1
        except (OSError, ValueError, IndexError):
            continue
    complete = bool(selected) and sampled == len(selected)
    return {"time_monotonic_s": time.monotonic(), "rss_mib": rss if complete else None,
            "pss_mib": pss if complete else None, "process_count": len(selected),
            "sampled_processes": sampled, "pids": sorted(selected),
            "method": "linux_smaps_rollup" if complete else "partial_or_unavailable"}
