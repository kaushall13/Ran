"""Check stable manifests and model metadata without importing engines.

Flow: Prepare bounded inputs → Capture or hash metadata → Reject unsafe fields → Check saved identity
"""
import json
import math
import struct
import sys

import pytest

from telemetry.environment import (capture_environment, capture_model_revision, hash_config,
                                   read_safetensors_headers, write_manifest)


def test_stable_hash_and_finite_values():
    """Check key-order independence and nonfinite input rejection.

    Flow: Hash reordered mappings → Compare hashes → Reject nonfinite JSON value
    """
    assert hash_config({"a": 1, "b": [2, 3]}) == hash_config({"b": [2, 3], "a": 1})
    with pytest.raises(ValueError):
        hash_config({"rate": math.nan})


def test_environment_metadata_has_no_environment_values(monkeypatch):
    """Capture package versions without copying environment variables.

    Flow: Set secret environment value → Capture current interpreter metadata → Check keys and secret absence
    """
    monkeypatch.setenv("RAN_TEST_SECRET", "must_not_be_saved")
    monkeypatch.setattr("telemetry.environment.sample_gpu", lambda: {"name": None, "driver_version": None})
    result = capture_environment(sys.executable)
    assert result["python"]
    assert result["engine_environment"]["python"]
    assert "torch" in result["packages"]
    assert "must_not_be_saved" not in json.dumps(result)
    assert "environ" not in result


@pytest.mark.parametrize("payload", [{"environment": {"api_key": "secret"}},
                                     {"unexpected": "value"}, {"endpoint": "http://user:secret@host"},
                                     {"command": ["python", "--api-key", "secret"]},
                                     {"config": {"nested": {"password": "secret"}}}])
def test_manifest_rejects_unknown_or_credential_fields(tmp_path, payload):
    """Reject unsafe data before creating a manifest file.

    Flow: Supply unsafe manifest → Require ValueError → Check destination absence
    """
    path = tmp_path / "manifest.json"
    with pytest.raises(ValueError):
        write_manifest(path, payload)
    assert not path.exists()


def test_manifest_preserves_null_and_known_inputs(tmp_path):
    """Save checked inputs and retain unavailable measurements as null.

    Flow: Supply known manifest fields → Save JSON → Read file → Check exact data
    """
    path = tmp_path / "run" / "manifest.json"
    data = {"run_id": "test", "environment": {"gpu": {"power_w": None}}, "seed": 7,
            "run_status": "completed", "config": {"max_tokens": 512}}
    write_manifest(path, data)
    assert json.loads(path.read_text()) == data


def test_model_revision_is_header_identity_only(tmp_path):
    """Check model metadata identity without claiming tensor content verification.

    Flow: Write small model → Capture local revision → Check hashes, bytes, and declared limits
    """
    (tmp_path / "config.json").write_text('{"model_type": "example"}')
    header = json.dumps({"weight": {"dtype": "BF16", "shape": [2], "data_offsets": [0, 4]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
    identity = capture_model_revision(tmp_path)
    assert identity["tensor_bytes"] == 4
    assert len(identity["tensor_metadata_hash"]) == 64
    assert identity["upstream_revision"] is None
    assert not identity["weight_content_verified"]


def test_model_download_revision_is_explicit_metadata(tmp_path):
    """Read an available download revision without claiming weight verification.

    Flow: Write configuration and bounded source record → Capture revision → Check source label and verification limit
    """
    (tmp_path / "config.json").write_text('{"model_type": "example"}')
    directory = tmp_path / ".cache" / "huggingface" / "download"
    directory.mkdir(parents=True)
    revision = "a" * 40
    (directory / "config.json.metadata").write_text(revision + "\n" + "b" * 40 + "\n1234\n")
    identity = capture_model_revision(tmp_path)
    assert identity["upstream_revision"] == revision
    assert identity["revision_source"] == "local_download_records"
    assert not identity["weight_content_verified"]


def test_header_parser_rejects_mismatched_bytes_and_path_escape(tmp_path):
    """Reject corrupted tensor shapes and index paths outside the model directory.

    Flow: Write mismatched header → Require rejection → Write escaping index → Require rejection
    """
    header = json.dumps({"weight": {"dtype": "BF16", "shape": [3], "data_offsets": [0, 4]}}).encode()
    (tmp_path / "model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + bytes(4))
    with pytest.raises(ValueError):
        read_safetensors_headers(tmp_path)
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {"x": "../escape"}}))
    with pytest.raises(ValueError):
        read_safetensors_headers(tmp_path)

def test_power_state_records_online_and_unknown(monkeypatch):
    """Map host power state and retain unknown when the query fails.

    Flow: Supply a bounded PowerShell result → Capture power state → Check online and unavailable values
    """
    from types import SimpleNamespace
    import telemetry.environment as environment

    monkeypatch.setattr(environment.shutil, "which", lambda name: "/fake/powershell.exe")
    monkeypatch.setattr(environment.subprocess, "run",
                        lambda *args, **kwargs: SimpleNamespace(stdout="Online\n"))
    assert environment.capture_power_state() == {
        "line_status": "online", "method": "windows_system_information"
    }
    monkeypatch.setattr(environment.subprocess, "run",
                        lambda *args, **kwargs: (_ for _ in ()).throw(OSError("not available")))
    assert environment.capture_power_state() == {
        "line_status": "unknown", "method": "unavailable"
    }


def test_source_snapshot_hashes_checked_files_and_ignores_cache(tmp_path):
    """Hash selected source files without hashing generated cache files.

    Flow: Write source and cache files → Capture identity → Change source → Check hash and file count
    """
    from telemetry.environment import capture_source_snapshot

    source = tmp_path / "benchmark" / "sample.py"
    source.parent.mkdir()
    source.write_text("value = 1\n", encoding="utf-8")
    cache = tmp_path / "benchmark" / "__pycache__"
    cache.mkdir()
    (cache / "sample.cpython-312.pyc").write_bytes(b"first")
    first = capture_source_snapshot(tmp_path)
    (cache / "sample.cpython-312.pyc").write_bytes(b"changed")
    cached = capture_source_snapshot(tmp_path)
    assert first["source_hash"] == cached["source_hash"]
    assert first["file_count"] == 1
    source.write_text("value = 2\n", encoding="utf-8")
    changed = capture_source_snapshot(tmp_path)
    assert changed["source_hash"] != first["source_hash"]
    assert changed["revision"] is None
    assert changed["dirty"] is None
