"""Check Idea 7 workload freezing and raw measurement arithmetic."""
import json
import asyncio
import hashlib
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from benchmark import prefill_suite


def _rows(cases, *, offset=0.0, decode_last=0.95, cleanup=5.0):
    rows = []
    for index, case in enumerate(cases):
        scheduled = offset + index * 0.1
        if case["role"] == "decode":
            sent, first = scheduled, scheduled + 0.05
            terminal = offset + decode_last
            gaps = [(terminal - first) * 1000]
            total_ms = (terminal - sent) * 1000
        else:
            sent = scheduled
            first = sent + 0.1
            terminal = sent + 0.2
            gaps = []
            total_ms = (terminal - sent) * 1000
        rows.append({
            "case_id": case["case_id"], "outcome": "completed", "warmup": False,
            "response_started": True, "response_completed": True, "prompt_tokens": 100,
            "completion_tokens": 10, "requested_output_tokens": case["max_tokens"],
            "scheduled_monotonic_s": scheduled,
            "sent_monotonic_s": sent, "first_output_monotonic_s": first,
            "finished_monotonic_s": offset + cleanup, "first_output_ms": (first - sent) * 1000,
            "total_ms": total_ms, "chunk_gaps_ms": gaps,
            "late_send_ms": max(0.0, (sent - scheduled) * 1000),
        })
    return rows


def _wave(workload, wave_number, *, duration=1.0, offset=0.0):
    cases = {case["case_id"]: case for case in workload["cases"]}
    selected = [cases[case_id] for case_id in workload["waves"][wave_number - 1]]
    rows = _rows(selected, offset=offset, decode_last=0.95, cleanup=duration)
    return {"wave": wave_number, "rows": rows,
            "started_monotonic_s": offset, "finished_monotonic_s": offset + duration}


def test_prefill_workload_has_deterministic_unique_roles_and_waves():
    source = "Ideas/phase2/configs/idea-7-prefill-workload.yaml"
    workload = prefill_suite.load_prefill_workload(source)
    again = prefill_suite.load_prefill_workload(source)
    assert workload == again
    assert len(workload["cases"]) == 40
    assert [len(wave) for wave in workload["waves"]] == [8] * 5
    assert [[case["role"] for case in workload["cases"] if case["wave"] == wave]
            for wave in range(1, 6)] == [["decode"] * 6 + ["long_prompt"] * 2] * 5
    prompts = [case["prompt"] for case in workload["cases"]]
    markers = [prompt.split("\n", 1)[0] for prompt in prompts]
    assert len(set(markers)) == 40
    assert len(set(prompts + [case["prompt"] for case in workload["warmup_cases"]])) == 42
    assert all(case["priority"] == 1 for case in workload["cases"])


def test_gap_spanning_probe_counts_as_active_decode_overlap():
    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    cases = {case["case_id"]: case for case in workload["cases"]}
    selected = [cases[case_id] for case_id in workload["waves"][0]]
    rows = _rows(selected, decode_last=3.0, cleanup=5.0)
    result = prefill_suite._check_wave_overlap(rows, selected, 10.0)
    assert result["overlap_valid"] is True
    assert [len(probe["active_decode_streams"]) for probe in result["probes"]] == [6, 6]


def test_late_send_is_recomputed_from_raw_monotonic_times():
    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    cases = {case["case_id"]: case for case in workload["cases"]}
    selected = [cases[case_id] for case_id in workload["waves"][0]]
    rows = _rows(selected)
    rows[0]["sent_monotonic_s"] += 0.01
    rows[0]["late_send_ms"] = 0.0
    with pytest.raises(ValueError, match="schedule, late-send"):
        prefill_suite._check_wave_overlap(rows, selected, 10.0)


def test_request_terminal_must_precede_cleanup_finish():
    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    cases = {case["case_id"]: case for case in workload["cases"]}
    selected = [cases[case_id] for case_id in workload["waves"][0]]
    rows = _rows(selected)
    rows[0]["finished_monotonic_s"] = rows[0]["sent_monotonic_s"]
    with pytest.raises(ValueError, match="terminal cleanup"):
        prefill_suite._check_wave_overlap(rows, selected, 10.0)


def test_cleanup_time_does_not_make_a_finished_decode_overlap():
    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    cases = {case["case_id"]: case for case in workload["cases"]}
    selected = [cases[case_id] for case_id in workload["waves"][0]]
    rows = _rows(selected, decode_last=0.95, cleanup=10.0)
    for row in rows:
        if row["case_id"].startswith("w01-decode-"):
            row["sent_monotonic_s"] = row["scheduled_monotonic_s"]
            row["first_output_monotonic_s"] = row["sent_monotonic_s"] + 0.01
            terminal = row["sent_monotonic_s"] + 0.05
            row["chunk_gaps_ms"] = [(terminal - row["first_output_monotonic_s"]) * 1000]
            row["total_ms"] = 50.0
            row["finished_monotonic_s"] = 10.0
        elif row["case_id"].startswith("w01-long-"):
            row["sent_monotonic_s"] = row["scheduled_monotonic_s"]
            row["first_output_monotonic_s"] = row["sent_monotonic_s"] + 0.1
            row["finished_monotonic_s"] = 10.0
    with pytest.raises(ValueError, match="four decode streams"):
        prefill_suite._check_wave_overlap(rows, selected, 10.0)


def test_source_snapshot_hash_is_checked_within_boundary(tmp_path):
    source = tmp_path / "source.yaml"
    source.write_text("cases: []\n")
    frozen = {"source_suite": str(source),
              "source_hash": hashlib.sha256(source.read_bytes()).hexdigest()}
    prefill_suite._check_source_identity(frozen, tmp_path)
    source.write_text("changed\n")
    with pytest.raises(ValueError, match="changed"):
        prefill_suite._check_source_identity(frozen, tmp_path)


@pytest.mark.parametrize("row", [
    {"sent_monotonic_s": 0.0, "first_output_monotonic_s": None,
     "total_ms": 1000.0, "chunk_gaps_ms": []},
    {"sent_monotonic_s": 0.0, "first_output_monotonic_s": 0.1,
     "total_ms": 1000.0, "chunk_gaps_ms": [-1.0]},
    {"sent_monotonic_s": 0.0, "first_output_monotonic_s": 0.1,
     "total_ms": 100.0, "chunk_gaps_ms": [200.0]},
    {"sent_monotonic_s": 0.0, "first_output_monotonic_s": 0.1,
     "total_ms": float("inf"), "chunk_gaps_ms": []},
])
def test_stream_timeline_rejects_missing_nonfinite_and_impossible_times(row):
    with pytest.raises(ValueError):
        prefill_suite._timeline(row)


def test_prefill_throughput_sums_tokens_and_wave_durations():
    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    durations = [1.0, 2.0, 4.0, 8.0, 16.0]
    offset = 0.0
    runs = []
    for index, duration in enumerate(durations, 1):
        runs.append(_wave(workload, index, duration=duration, offset=offset))
        offset += duration
    for run in runs:
        for row in run["rows"]:
            row["completion_tokens"] = 10 if "-decode-" in row["case_id"] else 5
            row["requested_output_tokens"] = 256 if "-decode-" in row["case_id"] else 32
    summary = prefill_suite.summarize_prefill_runs(runs, workload)
    assert summary["metrics"]["output_tokens"] == 350
    assert summary["metrics"]["active_wave_output_tokens_per_s"] == pytest.approx(350 / sum(durations))
    assert summary["metrics"]["suite_wall_output_tokens_per_s"] == pytest.approx(350 / sum(durations))
    mean_of_wave_rates = sum(70 / duration for duration in durations) / len(durations)
    assert summary["metrics"]["active_wave_output_tokens_per_s"] != pytest.approx(mean_of_wave_rates)


def test_schedule_hash_covers_pilot_mode_and_cadence():
    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    controls = workload["controls"]
    default = prefill_suite._schedule_hash(controls, pilot=False, rate=10.0)
    assert default != prefill_suite._schedule_hash(controls, pilot=True, rate=10.0)
    assert default != prefill_suite._schedule_hash(controls, pilot=False, rate=5.0)


def test_contained_warmup_path_rejects_symlink_escape(tmp_path):
    campaign = tmp_path / "campaign"
    campaign.mkdir()
    outside = tmp_path / "warmup.jsonl"
    outside.write_text("{}\n")
    link = campaign / "warmup.jsonl"
    link.symlink_to(outside)
    with pytest.raises(ValueError, match="inside its campaign"):
        prefill_suite._contained_file(link, campaign, "prefill warmup file")


def test_cancel_and_join_stops_sibling_tasks():
    async def exercise():
        stop = asyncio.Event()
        cancelled = asyncio.Event()

        async def wait_for_stop():
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        tasks = [asyncio.create_task(wait_for_stop()),
                 asyncio.create_task(asyncio.Event().wait())]
        await asyncio.sleep(0)
        await prefill_suite._cancel_and_join(tasks, stop, timeout_s=1)
        assert stop.is_set()
        assert cancelled.is_set()
        assert all(task.done() for task in tasks)

    asyncio.run(exercise())


def test_suite_timeout_cancels_blocked_work():
    async def exercise():
        cancelled = asyncio.Event()

        async def blocked():
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()

        with pytest.raises(asyncio.TimeoutError):
            await prefill_suite._within(blocked(), time.monotonic() + 0.02)
        assert cancelled.is_set()

    asyncio.run(exercise())


def test_frozen_workload_rejects_changed_roles_and_duplicate_markers():
    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    workload["cases"][0]["role"] = "long_prompt"
    with pytest.raises(ValueError):
        prefill_suite.load_prefill_workload(workload)

    workload = prefill_suite.load_prefill_workload(
        "Ideas/phase2/configs/idea-7-prefill-workload.yaml")
    workload["cases"][1]["prompt"] = workload["cases"][0]["prompt"]
    with pytest.raises(ValueError, match="unique"):
        prefill_suite.load_prefill_workload(workload)


def test_counter_delta_requires_matching_known_counters():
    before = [{"name": "vllm:prefix_cache_hits", "labels": "{}", "value": 4}]
    after = [{"name": "vllm:prefix_cache_hits", "labels": "{}", "value": 4}]
    manifest = {"measurement": {"engine_metrics_before": before,
                                 "engine_metrics_after": after}}
    assert prefill_suite._counter_delta(manifest, "prefix_cache_hits") == 0
    manifest["measurement"]["engine_metrics_after"] = []
    assert prefill_suite._counter_delta(manifest, "prefix_cache_hits") is None


def test_admission_rejects_unknown_queue_and_head_blocking_evidence(tmp_path):
    target = tmp_path / "admission.jsonl"
    state = {"process_id": 7, "ok": True, "admission": {
        "queued": 0, "in_flight": 2, "token_head_blocked": False,
        "reserved_tokens_in_flight": 100,
        "max_in_flight": 8, "max_queued": 8, "max_intake": 16,
        "max_tokens_in_flight": 32768,
    }}
    rows = [
        {"health": state, "power": {"line_status": "online"}, "error": None, "critical": None},
        {"health": state, "power": {"line_status": "online"}, "error": None, "critical": None},
    ]
    target.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    assert prefill_suite._check_admission(target, 7)["max_queued"] == 0
    state["admission"]["token_head_blocked"] = None
    target.write_text("\n".join(json.dumps(row) for row in rows) + "\n")
    with pytest.raises(ValueError, match="token-head-blocking"):
        prefill_suite._check_admission(target, 7)


def test_resolver_checks_pinned_result_and_passes_checked_configuration(monkeypatch):
    calls = []

    def run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(stdout='{"max_num_seqs":8,"max_num_batched_tokens":512,'
                                 '"enable_chunked_prefill":true}\n')

    monkeypatch.setattr(prefill_suite.subprocess, "run", run)
    result = prefill_suite.resolve_prefill_settings({"model_path": "/model"}, "/venv/bin/python")
    assert result == {"max_num_seqs": 8, "max_num_batched_tokens": 512,
                      "enable_chunked_prefill": True}
    assert calls[0][0][:3] == ["/venv/bin/python", "-I", "-c"]
    assert calls[0][1]["timeout"] == 90


def test_resolver_rejects_nonfinite_or_malformed_output(monkeypatch):
    monkeypatch.setattr(prefill_suite.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(stdout='{"max_num_seqs":8,"max_num_batched_tokens":NaN,'
                                           '"enable_chunked_prefill":true}'))
    with pytest.raises(ValueError):
        prefill_suite.resolve_prefill_settings({"model_path": "/model"}, "/venv/bin/python")


def test_live_prefill_readback_requires_exact_service_match(monkeypatch):
    expected = {"max_num_seqs": 8, "max_num_batched_tokens": 512,
                "enable_chunked_prefill": True}
    service = SimpleNamespace(runtime="vllm", model=expected)
    monkeypatch.setattr(prefill_suite, "read_vllm_scheduler_settings", lambda pid: expected)
    assert prefill_suite.read_prefill_settings(service, 17) == expected
    monkeypatch.setattr(prefill_suite, "read_vllm_scheduler_settings", lambda pid: {
        **expected, "max_num_batched_tokens": 1024})
    with pytest.raises(RuntimeError, match="differ"):
        prefill_suite.read_prefill_settings(service, 17)
