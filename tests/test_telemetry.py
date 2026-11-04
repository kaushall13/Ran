"""Check missing telemetry, explicit memory labels, and asynchronous sampling.

Flow: Supply controlled process outputs → Read samples → Check nulls and units → Check event-loop progress
"""
import asyncio
import threading
from types import SimpleNamespace

import pytest

from telemetry import gpu, memory


def test_gpu_fields_and_partial_unavailability(monkeypatch):
    """Preserve zero utilization and missing fields with different values.

    Flow: Supply mixed query row → Sample device → Check numeric zero, null power, and device identity
    """
    monkeypatch.setattr(gpu, "_is_wsl", lambda: False)
    monkeypatch.setattr(gpu, "_smi_query", lambda fields, device_index=0: "200, 8192, 0, 48, [N/A], 999, Example GPU")
    sample = gpu.sample_gpu(1)
    assert sample["device_index"] == 1
    assert sample["utilization_pct"] == 0
    assert sample["power_w"] is None
    assert sample["used_mib"] == 200
    assert sample["driver_version"] == "999"
    assert sample["time_monotonic_s"] > 0


def test_gpu_process_sample_reads_pid_name_and_device_memory(monkeypatch):
    """Read per-process GPU memory and preserve unavailable values.

    Flow: Supply compute-process rows → Sample the selected device → Check parsed rows
    """
    calls = []

    def run(command, **kwargs):
        """Return controlled process rows and capture query settings.

        Flow: Receive query arguments → Save arguments → Return controlled rows
        """
        calls.append((command, kwargs))
        return SimpleNamespace(
            returncode=0,
            stdout='12, "engine worker", 640\n14, "desktop", N/A\n',
        )

    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(gpu.subprocess, "run", run)
    assert gpu.sample_gpu_processes(1) == [
        {"process_id": 12, "process_name": "engine worker", "used_mib": 640},
        {"process_id": 14, "process_name": "desktop", "used_mib": None},
    ]
    assert "--id=1" in calls[0][0]
    assert "--query-compute-apps=pid,process_name,used_memory" in calls[0][0]
    assert calls[0][1]["timeout"] == 1.0


def test_gpu_process_sample_distinguishes_no_processes_from_unavailable(monkeypatch):
    """Return an empty list when no process runs and None when the query fails.

    Flow: Supply empty and failed queries → Sample GPU processes → Check distinct results
    """
    monkeypatch.setattr(gpu.shutil, "which", lambda name: "/usr/bin/nvidia-smi")
    rows = [SimpleNamespace(returncode=0, stdout=""),
            SimpleNamespace(returncode=1, stdout="")]
    monkeypatch.setattr(gpu.subprocess, "run", lambda *args, **kwargs: rows.pop(0))
    assert gpu.sample_gpu_processes() == []
    assert gpu.sample_gpu_processes() is None


def test_gpu_missing_keeps_null(monkeypatch):
    """Keep missing GPU measurements as None through legacy helpers.

    Flow: Disable query result → Read sample and helpers → Check null fields
    """
    monkeypatch.setattr(gpu, "_is_wsl", lambda: False)
    monkeypatch.setattr(gpu, "_smi_query", lambda *args: None)
    assert gpu.sample_gpu()["utilization_pct"] is None
    assert gpu.get_gpu_util() is None
    assert gpu.get_vram() == (None, None)


def test_gpu_query_uses_wsl_fallback_and_selected_device(monkeypatch):
    """Check the selected device and the known WSL query path.

    Flow: Disable path lookup → Enable fallback file → Capture query arguments → Check device and timeout
    """
    calls = []
    monkeypatch.setattr(gpu.shutil, "which", lambda name: None)
    monkeypatch.setattr(gpu.Path, "is_file", lambda path: True)

    def run(command, **kwargs):
        """Capture the bounded query command and return one numeric field.

        Flow: Receive command → Store command and limits → Return controlled output
        """
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout="10\n")

    monkeypatch.setattr(gpu.subprocess, "run", run)
    assert gpu._smi_query("memory.used", 2) == "10"
    assert calls[0][0][0] == "/usr/lib/wsl/lib/nvidia-smi"
    assert "--id=2" in calls[0][0]
    assert calls[0][1]["timeout"] == 3.0
    with pytest.raises(ValueError):
        gpu._smi_query("memory.used", True)


def test_sampling_uses_worker_thread_and_callback(monkeypatch):
    """Check callback delivery and worker-thread sampling without a GPU.

    Flow: Replace sample query → Start sampler → Callback stops run → Check thread identity and sample count
    """
    owner = threading.get_ident()

    def sample(device_index=0):
        """Return the query thread identity for comparison.

        Flow: Query thread runs → Read thread identity → Return controlled sample
        """
        return {"thread": threading.get_ident(), "device_index": device_index}

    monkeypatch.setattr(gpu, "sample_gpu", sample)

    async def run():
        """Stop asynchronous sampling from its first callback.

        Flow: Create stop event → Start sampler → Callback sets stop → Check returned sample
        """
        stop = asyncio.Event()
        samples = await gpu.sample_during_run(stop, on_sample=lambda sample: stop.set())
        assert len(samples) == 1
        assert samples[0]["thread"] != owner
        with pytest.raises(ValueError):
            await gpu.sample_during_run(stop, interval_s=0)

    asyncio.run(run())


def test_memory_snapshot_labels_current_and_peak(monkeypatch):
    """Check Linux status units and separate resident-memory labels.

    Flow: Supply process status → Read selected process → Check current and peak MiB values
    """
    monkeypatch.setattr(memory.Path, "read_text", lambda path: "VmRSS:\t2048 kB\nVmHWM:\t4096 kB\n")
    sample = memory.memory_snapshot(123)
    assert sample["current_rss_mib"] == 2
    assert sample["peak_rss_mib"] == 4
    assert sample["method"] == "linux_proc_status"
    assert sample["pid"] == 123


def test_missing_process_memory_is_unknown():
    """Keep an unavailable process measurement as None.

    Flow: Read absent process → Check null current and peak fields → Reject invalid identity
    """
    sample = memory.memory_snapshot(2_147_483_647)
    assert sample["current_rss_mib"] is None
    assert sample["peak_rss_mib"] is None
    assert sample["method"] == "unavailable"
    with pytest.raises(ValueError):
        memory.memory_snapshot(0)

def test_gpu_extended_fields_and_throttle_state(monkeypatch):
    """Read supported clock fields and detect an active thermal reason.

    Flow: Supply extended GPU rows → Sample the device → Check clocks, state, and throttle status
    """
    monkeypatch.setattr(gpu, "_is_wsl", lambda: False)
    rows = iter([
        "200, 8192, 25, 48, 80, 999, Example GPU, 1200, 1500, 700, P0, 0x0000000000000001",
        "200, 8192, 25, 48, 80, 999, Example GPU, 1200, 1500, 700, P0, 0x0000000000000020",
    ])
    monkeypatch.setattr(gpu, "_smi_query", lambda *args: next(rows))
    idle = gpu.sample_gpu()
    hot = gpu.sample_gpu()
    assert idle["graphics_clock_mhz"] == 1200
    assert idle["sm_clock_mhz"] == 1500
    assert idle["memory_clock_mhz"] == 700
    assert idle["pstate"] == "P0"
    assert idle["thermal_throttle"] is False
    assert idle["software_thermal_slowdown"] is False
    assert idle["hardware_thermal_slowdown"] is False
    assert hot["thermal_throttle"] is True
    assert hot["software_thermal_slowdown"] is True
    assert hot["hardware_thermal_slowdown"] is False


def test_thermal_scope_allows_only_known_software_slowdown():
    software = {"thermal_throttle": True, "software_thermal_slowdown": True,
                "hardware_thermal_slowdown": False}
    hardware = {"thermal_throttle": True, "software_thermal_slowdown": False,
                "hardware_thermal_slowdown": True}
    unknown = {"thermal_throttle": None, "software_thermal_slowdown": None,
               "hardware_thermal_slowdown": None}

    assert gpu.thermal_throttle_permitted(software, allow_software=True)
    assert not gpu.thermal_throttle_permitted(software)
    assert not gpu.thermal_throttle_permitted(hardware, allow_software=True)
    assert not gpu.thermal_throttle_permitted(unknown, allow_software=True)


def test_wsl_gpu_sample_uses_native_windows_driver(monkeypatch):
    """Use the Windows Subsystem for Linux (WSL) host for thermal state only."""
    row = "0, 8188, 0, 43, 18.65, 592.82, Example GPU, 2250, 2250, 6000, P4, 0x24"
    monkeypatch.setattr(gpu, "_is_wsl", lambda: True)
    monkeypatch.setattr(gpu, "_smi_query", lambda *args: row)
    monkeypatch.setattr(gpu, "_windows_smi_query", lambda *args: "43, 0x1")
    sample = gpu.sample_gpu()
    assert sample["telemetry_source"] == "wsl_nvidia_smi"
    assert sample["thermal_throttle_source"] == "windows_host_nvidia_smi"
    assert sample["clock_event_reasons"] == "0x24"
    assert sample["host_clock_event_reasons"] == "0x1"
    assert sample["thermal_throttle"] is False
    assert sample["software_thermal_slowdown"] is False
    assert sample["hardware_thermal_slowdown"] is False


def test_wsl_gpu_sample_fails_closed_when_host_query_is_unavailable(monkeypatch):
    """Preserve unknown thermal status when the Windows host query fails."""
    monkeypatch.setattr(gpu, "_is_wsl", lambda: True)
    monkeypatch.setattr(gpu, "_smi_query", lambda *args:
                        "0, 8188, 0, 43, 18.65, 592.82, Example GPU, 2250, 2250, 6000, P4, 0x24")
    monkeypatch.setattr(gpu, "_windows_smi_query", lambda *args: None)
    sample = gpu.sample_gpu()
    assert sample["telemetry_source"] == "wsl_nvidia_smi"
    assert sample["temp_c"] == 43
    assert sample["thermal_throttle"] is None


def test_host_memory_snapshot_converts_available_values(monkeypatch):
    """Convert host memory and swap values to MiB.

    Flow: Supply controlled procfs data → Read host sample → Check total, available, and swap values
    """
    original = memory.Path.read_text

    def read_text(path, *args, **kwargs):
        """Return controlled host memory data.

        Flow: Path received → Return meminfo for the host path → Delegate other paths
        """
        if str(path) == "/proc/meminfo":
            return "MemTotal: 8192 kB\nMemAvailable: 4096 kB\nSwapTotal: 2048 kB\nSwapFree: 1024 kB\n"
        return original(path, *args, **kwargs)

    monkeypatch.setattr(memory.Path, "read_text", read_text)
    sample = memory.host_memory_snapshot()
    assert sample["total_mib"] == 8
    assert sample["available_mib"] == 4
    assert sample["swap_total_mib"] == 2
    assert sample["swap_used_mib"] == 1


def test_process_tree_snapshot_sums_only_complete_process_samples(monkeypatch):
    """Include process descendants and preserve unknown aggregate values.

    Flow: Supply a process tree and memory records → Sample the tree → Check totals and coverage
    """
    original_iterdir = memory.Path.iterdir
    original_read = memory.Path.read_text
    parents = {
        "/proc/100/stat": "100 (root process) S 1 0 0",
        "/proc/101/stat": "101 (child process) S 100 0 0",
        "/proc/200/stat": "200 (other process) S 1 0 0",
    }
    memory_rows = {
        "/proc/100/smaps_rollup": "Rss: 1024 kB\nPss: 512 kB\n",
        "/proc/101/smaps_rollup": "Rss: 2048 kB\nPss: 1024 kB\n",
    }

    def iterdir(path):
        """Return controlled process entries for procfs.

        Flow: Directory received → Return selected PID entries or original iterator
        """
        if str(path) == "/proc":
            return iter([memory.Path("/proc/100"), memory.Path("/proc/101"), memory.Path("/proc/200")])
        return original_iterdir(path)

    def read_text(path, *args, **kwargs):
        """Return controlled process identity and memory data.

        Flow: Process path received → Return matching test data → Delegate unmatched paths
        """
        value = parents.get(str(path), memory_rows.get(str(path)))
        if value is not None:
            return value
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(memory.Path, "iterdir", iterdir)
    monkeypatch.setattr(memory.Path, "read_text", read_text)
    sample = memory.process_tree_snapshot([100])
    assert sample["pids"] == [100, 101]
    assert sample["process_count"] == 2
    assert sample["sampled_processes"] == 2
    assert sample["rss_mib"] == 3
    assert sample["pss_mib"] == 1.5

    memory_rows.pop("/proc/101/smaps_rollup")
    partial = memory.process_tree_snapshot([100])
    assert partial["rss_mib"] is None
    assert partial["pss_mib"] is None
