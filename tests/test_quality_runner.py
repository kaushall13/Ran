"""Check serial gateway collection, cleanup, and quality artifacts."""
import asyncio
import json
from pathlib import Path
import uuid

import httpx
from starlette.testclient import TestClient

from evaluation import run_quality as runner
from inference.api import create_app
from inference.config import load_service_config
from evaluation.quality import compare_outputs, score_exact
from tests.fakes import FakeEngine


def _case(path: Path, count: int = 1) -> Path:
    rows = []
    for index in range(count):
        rows.append({"case_id": f"case-{index}", "group": "short_exact",
                     "scorer": "exact", "prompt": f"prompt-{index}",
                     "expected": "hello", "max_tokens": 4})
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _gateway_data(cfg, process_id=101):
    return {"ok": True, "process_id": process_id, "runtime": cfg.runtime,
            "model": cfg.model["logical_name"],
            "admission": {"in_flight": 0, "queued": 0, "intake_in_flight": 0,
                          "reserved_tokens_in_flight": 0},
            "abort_pending": 0,
            "recovery": {"worker_state": "running", "pending": 0}}


def _transport(cfg, *, fail_count_for=None, fail_generation=False,
               malformed_response=False, timeout_generation=False,
               change_gateway_process=False, change_engine_identity=False):
    counts = []
    generations = []
    process_ids = [101]
    adapter_ids = [uuid.uuid4().hex]

    async def handle(request):
        port, path = request.url.port, request.url.path
        if port == cfg.port:
            if path == "/health":
                process_id = 102 if change_gateway_process and generations else process_ids[0]
                return httpx.Response(200, json=_gateway_data(cfg, process_id))
            if path == "/ready":
                return httpx.Response(200, json={"ready": True, "recovery": {"pending": 0}})
            if path == "/generate":
                body = json.loads(request.content)
                generations.append((body, dict(request.headers)))
                if fail_generation:
                    return httpx.Response(503, json={"reason": "controlled_failure"})
                if timeout_generation:
                    raise httpx.ReadTimeout("controlled timeout")
                if malformed_response:
                    return httpx.Response(200, json={"text": "hello"})
                request_id = uuid.uuid4().hex
                if change_engine_identity and len(generations) == 1:
                    adapter_ids[0] = uuid.uuid4().hex
                return httpx.Response(200, json={
                    "text": "hello", "usage": {"prompt_tokens": 4, "completion_tokens": 1},
                    "request_id": request_id, "prompt": body["prompt"],
                    "model": cfg.model["logical_name"], "runtime": cfg.runtime,
                    "served_model_name": cfg.model["served_model_name"],
                }, headers={"X-Request-Id": request_id})
        if path == "/health":
            return httpx.Response(200, json={"ok": True})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": cfg.model["served_model_name"]}]})
        if path == "/_control/info":
            return httpx.Response(200, json={"protocol": 2, "runtime": cfg.runtime,
                "instance_id": adapter_ids[0], "active": {}, "process_id": 202,
                "engine_version": "controlled"})
        if path == "/tokenize":
            prompt = json.loads(request.content)["prompt"]
            counts.append(prompt)
            if prompt == fail_count_for:
                return httpx.Response(503, json={"error": "controlled_count_failure"})
            return httpx.Response(200, json={"count": 4, "tokens": [1, 2, 3, 4]})
        return httpx.Response(404, json={"path": path})

    return httpx.MockTransport(handle), counts, generations


def _patch_capture(monkeypatch, tmp_path, cfg):
    monkeypatch.setattr(runner, "RESULTS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(runner, "load_service_config", lambda _path: cfg)
    monkeypatch.setattr(runner, "_tokenizer_identity", lambda _path: {
        "files": {"tokenizer.json": "b" * 64}, "sha256": "c" * 64})
    monkeypatch.setattr(runner, "capture_environment", lambda _python: {"python": "test"})
    monkeypatch.setattr(runner, "capture_model_revision", lambda _path: {"weight_content_verified": False})
    monkeypatch.setattr(runner, "capture_source_snapshot", lambda _root: {"source_hash": "d" * 64})


def test_run_quality_collects_serial_attempts_and_saves_all_artifacts(tmp_path, monkeypatch):
    cfg = load_service_config("configs/service.yaml")
    fixture = _case(tmp_path / "cases.jsonl", count=2)
    transport, counts, generations = _transport(cfg)
    _patch_capture(monkeypatch, tmp_path, cfg)
    output_root = tmp_path / "study" / "quality"

    run_dir = asyncio.run(runner.run_quality("ignored.yaml", fixture, "controlled",
                                               transport=transport,
                                               output_root=output_root))

    outputs = [json.loads(line) for line in (run_dir / "outputs.jsonl").read_text().splitlines()]
    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert counts == ["prompt-0", "prompt-1"]
    assert [body["prompt"] for body, _headers in generations] == [
        "prompt-0", "prompt-1", "prompt-0", "prompt-1", "prompt-0", "prompt-1"]
    assert [body["stream"] for body, _headers in generations] == [False] * 6
    assert [body["max_tokens"] for body, _headers in generations] == [4] * 6
    assert all(headers["x-benchmark-warmup"] == "0" for _body, headers in generations)
    assert len({headers["x-benchmark-request-id"] for _body, headers in generations}) == 6
    assert len(outputs) == 6
    assert all(row["outcome"] == "completed" and row["score"]["passed"] for row in outputs)
    assert summary["accepted"] is True
    assert manifest["run_status"] == "completed"
    assert run_dir.parent == output_root
    assert {"cases.jsonl", "outputs.jsonl", "manifest.json", "summary.json", "report.md"} <= {
        path.name for path in run_dir.iterdir()}
    saved_outputs = (run_dir / "outputs.jsonl").read_bytes()
    assert compare_outputs(run_dir, run_dir)["accepted"] is True
    assert (run_dir / "outputs.jsonl").read_bytes() == saved_outputs


def test_count_failure_counts_remaining_cases_and_dispatches_nothing(tmp_path, monkeypatch):
    cfg = load_service_config("configs/service.yaml")
    fixture = _case(tmp_path / "cases.jsonl", count=2)
    transport, counts, generations = _transport(cfg, fail_count_for="prompt-0")
    _patch_capture(monkeypatch, tmp_path, cfg)

    run_dir = asyncio.run(runner.run_quality("ignored.yaml", fixture, "count-failure",
                                               transport=transport))

    outputs = [json.loads(line) for line in (run_dir / "outputs.jsonl").read_text().splitlines()]
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert counts == ["prompt-0", "prompt-1"]
    assert generations == []
    assert manifest["run_status"] == "incomplete"
    assert all(row["outcome"] == "not_attempted" for row in outputs)
    assert all(row["score"] is None for row in outputs)


def test_http_failure_stops_dispatch_and_preserves_unattempted_rows(tmp_path, monkeypatch):
    cfg = load_service_config("configs/service.yaml")
    fixture = _case(tmp_path / "cases.jsonl", count=2)
    transport, _counts, generations = _transport(cfg, fail_generation=True)
    _patch_capture(monkeypatch, tmp_path, cfg)

    run_dir = asyncio.run(runner.run_quality("ignored.yaml", fixture, "service-failure",
                                               transport=transport))

    outputs = [json.loads(line) for line in (run_dir / "outputs.jsonl").read_text().splitlines()]
    assert len(generations) == 1
    assert outputs[0]["outcome"] == "http_error"
    assert outputs[0]["attempted"] is True
    assert all(row["outcome"] == "not_attempted" for row in outputs[1:])


def test_malformed_response_stops_dispatch(tmp_path, monkeypatch):
    cfg = load_service_config("configs/service.yaml")
    fixture = _case(tmp_path / "cases.jsonl", count=2)
    transport, _counts, generations = _transport(cfg, malformed_response=True)
    _patch_capture(monkeypatch, tmp_path, cfg)

    run_dir = asyncio.run(runner.run_quality("ignored.yaml", fixture, "malformed",
                                               transport=transport))

    outputs = [json.loads(line) for line in (run_dir / "outputs.jsonl").read_text().splitlines()]
    assert len(generations) == 1
    assert outputs[0]["outcome"] == "invalid_response"
    assert outputs[0]["score"] is None
    assert all(row["outcome"] == "not_attempted" for row in outputs[1:])


def test_transport_timeout_stops_dispatch_and_keeps_scores_unknown(tmp_path, monkeypatch):
    cfg = load_service_config("configs/service.yaml")
    fixture = _case(tmp_path / "cases.jsonl", count=2)
    transport, _counts, generations = _transport(cfg, timeout_generation=True)
    _patch_capture(monkeypatch, tmp_path, cfg)

    run_dir = asyncio.run(runner.run_quality("ignored.yaml", fixture, "timeout",
                                               transport=transport))

    outputs = [json.loads(line) for line in (run_dir / "outputs.jsonl").read_text().splitlines()]
    assert len(generations) == 1
    assert outputs[0]["outcome"] == "transport_error"
    assert outputs[0]["score"] is None
    assert all(row["score"] is None for row in outputs)


def test_changed_engine_adapter_blocks_run_completion(tmp_path, monkeypatch):
    cfg = load_service_config("configs/service.yaml")
    fixture = _case(tmp_path / "cases.jsonl")
    transport, _counts, generations = _transport(cfg, change_engine_identity=True)
    _patch_capture(monkeypatch, tmp_path, cfg)

    run_dir = asyncio.run(runner.run_quality("ignored.yaml", fixture, "identity-change",
                                               transport=transport))

    summary = json.loads((run_dir / "summary.json").read_text())
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert len(generations) == 3
    assert summary["collection_complete"] is True
    assert summary["final_idle"] is False
    assert summary["accepted"] is False
    assert manifest["run_status"] == "incomplete"


def test_gateway_collected_response_scores_and_releases_admission(tmp_path):
    cfg = load_service_config("configs/service.yaml")
    cfg.telemetry_path = tmp_path / "requests.jsonl"
    headers = {"X-Benchmark-Run-Id": "a" * 32,
               "X-Benchmark-Request-Id": "b" * 32,
               "X-Benchmark-Warmup": "0"}

    with TestClient(create_app(cfg, client=FakeEngine())) as client:
        response = client.post("/generate", json={"prompt": "say hello", "max_tokens": 4,
                                                   "stream": False}, headers=headers)
        health = client.get("/health").json()

    answer = response.json()["text"]
    assert answer == "hello"
    assert score_exact(answer, "hello")["passed"] is True
    assert isinstance(response.json()["request_id"], str)
    assert health["admission"]["in_flight"] == 0
    assert health["admission"]["queued"] == 0
    record = json.loads(cfg.telemetry_path.read_text().splitlines()[0])
    assert record["client_request_id"] == headers["X-Benchmark-Request-Id"]
    assert record["outcome"] == "completed"
