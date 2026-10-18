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
    monkeypatch.setattr(gpu, "_smi_query", lambda fields, device_index=0: "200, 8192, 0, 48, [N/A], 999, Example GPU")
    sample = gpu.sample_gpu(1)
    assert sample["device_index"] == 1
    assert sample["utilization_pct"] == 0
    assert sample["power_w"] is None
    assert sample["used_mib"] == 200
    assert sample["driver_version"] == "999"
    assert sample["time_monotonic_s"] > 0


def test_gpu_missing_keeps_null(monkeypatch):
    """Keep missing GPU measurements as None through legacy helpers.

    Flow: Disable query result → Read sample and helpers → Check null fields
    """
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
