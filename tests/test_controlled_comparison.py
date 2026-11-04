"""Check recipe, leg order, artifact safety, and comparison requirements.

Flow: Checked inputs supplied → Prepare campaign or reject evidence → Check saved state
"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

import benchmark.controlled_comparison as comparison


def _capacity_settings(sequences: int, tokens: int = 32768) -> tuple[dict, dict]:
    """Build normalized capacity settings for treatment checks.

    Flow: Limits supplied → Build service and engine mappings → Return both mappings
    """
    return ({"admission": {"max_in_flight": sequences, "max_tokens_in_flight": tokens}},
            {"max_num_seqs": sequences})


def _prefill_settings(budget: int = 2048) -> tuple[dict, dict]:
    service = {
        "admission": {"max_in_flight": 8, "max_queued": 8, "max_intake": 16,
                      "max_tokens_in_flight": 32768, "max_queue_wait_s": 30.0},
        "timeouts": {"total_budget_s": 60.0, "max_total_s": 60.0, "allow_override": True},
        "request": {"max_output_tokens": 512},
    }
    engine = {"runtime": "vllm", "max_num_seqs": 8, "max_model_len": 4096,
              "dtype": "bfloat16", "gpu_memory_utilization": 0.85,
              "enforce_eager": False, "max_num_batched_tokens": budget,
              "enable_chunked_prefill": True}
    return service, engine


def test_version_three_prefill_treatment_changes_only_the_budget():
    """Accept one token-budget difference and reject changes to fixed controls."""
    old_service, old_engine = _prefill_settings(2048)
    new_service, new_engine = _prefill_settings(1024)
    comparison._check_treatment(
        3, "treatment", "chunked_prefill_budget",
        {"engine.max_num_batched_tokens": (2048, 1024)},
        old_service, new_service, old_engine, new_engine)
    comparison._check_treatment(
        3, "control", "chunked_prefill_budget", {},
        old_service, old_service, old_engine, old_engine)
    with pytest.raises(ValueError, match="max_num_batched_tokens only"):
        comparison._check_treatment(
            3, "treatment", "chunked_prefill_budget",
            {"engine.max_num_batched_tokens": (2048, 1024),
             "engine.dtype": ("bfloat16", "float16")},
            old_service, new_service, old_engine, new_engine)
    wrong = dict(new_engine, enable_chunked_prefill=False)
    with pytest.raises(ValueError, match="fixed Idea 6"):
        comparison._check_treatment(
            3, "treatment", "chunked_prefill_budget",
            {"engine.max_num_batched_tokens": (2048, 1024)},
            old_service, new_service, old_engine, wrong)
    with pytest.raises(ValueError, match="chunked prefill budget"):
        comparison._check_treatment(
            3, "control", "token_budget", {},
            old_service, old_service, old_engine, old_engine)


def test_version_three_recipe_uses_prefill_workload_loader(tmp_path, monkeypatch):
    """Load version three recipes through the dedicated prefill workload boundary."""
    paths = {name: tmp_path / name for name in (
        "baseline.yaml", "candidate.yaml", "workload.yaml", "source.yaml",
        "engine-a.yaml", "engine-b.yaml")}
    for path in paths.values():
        path.write_text("value: true\n")
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump({
        "version": 3, "mode": "treatment", "study": "chunked_prefill_budget", "pairs": 3,
        "baseline_service": str(paths["baseline.yaml"]),
        "candidate_service": str(paths["candidate.yaml"]), "suite": str(paths["workload.yaml"]),
    }))
    old_service, old_engine = _prefill_settings(2048)
    new_service, new_engine = _prefill_settings(1024)
    monkeypatch.setattr(comparison, "_inside", lambda path, root: True)
    monkeypatch.setattr(comparison, "_normal_service", lambda path: (
        (old_service, old_engine, paths["engine-a.yaml"])
        if path.name == "baseline.yaml" else
        (new_service, new_engine, paths["engine-b.yaml"])))
    loaded = []
    monkeypatch.setattr(comparison, "load_prefill_workload",
                        lambda path: loaded.append(path) or {"source_suite": str(paths["source.yaml"])})

    recipe = comparison.load_recipe(recipe_path)

    assert recipe["study"] == "chunked_prefill_budget"
    assert set(recipe["differences"]) == {"engine.max_num_batched_tokens"}
    assert loaded == [paths["workload.yaml"]]



def test_version_three_selected_values_contains_prefill_metrics():
    """Select every declared prefill metric for paired comparison."""
    aggregate = {
        name: {"median": index + 1}
        for index, name in enumerate(comparison.PREFILL_METRICS)
    }

    selected = comparison._selected_values({"aggregate": {"prefill": aggregate}})

    assert set(selected) == {f"prefill.{name}" for name in comparison.PREFILL_METRICS}
    assert selected["prefill.decode_max_chunk_gap_ms.p90"] is not None


def test_version_three_collect_dispatches_prefill_suite(tmp_path, monkeypatch):
    """Dispatch a prepared version three leg to the prefill runner and validator."""
    phase2 = tmp_path / "phase2"
    campaign_dir = phase2 / "artifacts" / "campaign"
    leg_dir = campaign_dir / "legs" / "pair-01-A"
    campaign_dir.mkdir(parents=True)
    leg_dir.mkdir(parents=True)
    suite_snapshot = campaign_dir / "inputs" / "suite.yaml"
    service_path = campaign_dir / "service.yaml"
    suite_snapshot.parent.mkdir()
    suite_snapshot.write_text("version: 1\n", encoding="utf-8")
    service_path.write_text("service: {}\n", encoding="utf-8")
    leg = {
        "id": "pair-01-A", "pair": 1, "condition": "A", "status": "prepared",
        "directory": str(leg_dir), "service_config": str(service_path),
        "suite_snapshot": str(suite_snapshot),
        "launch": {"engine_version": "0.30.0"},
    }
    manifest = {
        "campaign_id": "campaign-1", "recipe_version": 3,
        "study": "chunked_prefill_budget", "mode": "treatment",
        "status": "prepared", "legs": [leg],
    }
    (campaign_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(comparison, "PHASE2", phase2)
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(comparison, "_verify_leg_inputs", lambda *args: None)
    monkeypatch.setattr(comparison, "_verify_recipe_snapshot", lambda *args: None)
    monkeypatch.setattr(comparison, "_require_fresh_service", lambda *args: None)
    monkeypatch.setattr(comparison, "load_service_config", lambda path: object())
    monkeypatch.setattr(comparison, "_conditions", lambda: {"gpu": {"temp_c": 45}})
    identity = {"gateway_pid": 101, "engine_pid": 202, "instance_id": "a" * 32}
    monkeypatch.setattr(comparison, "_service_observations", lambda *args: dict(identity))
    calls = []

    async def run(source, *, label, service_config, output_dir):
        calls.append((source, label, service_config, output_dir))
        result = Path(output_dir) / "run-1"
        result.mkdir(parents=True)
        (result / "suite.json").write_text(json.dumps({"status": "completed"}), encoding="utf-8")
        return result

    validated = []
    monkeypatch.setattr(comparison, "run_prefill_suite", run)
    monkeypatch.setattr(comparison, "check_prefill_suite",
                        lambda run_dir, root: validated.append((run_dir, root)) or {})
    result = comparison.collect_leg(campaign_dir, "pair-01-A")

    assert result == Path(calls[0][3]) / "run-1"
    assert calls[0][:3] == (str(suite_snapshot), "pair-01-A", str(service_path))
    assert validated == [(result, campaign_dir)]
    saved = json.loads((campaign_dir / "manifest.json").read_text())
    assert saved["legs"][0]["status"] == "completed"

def test_version_three_prepare_freezes_all_workload_inputs(tmp_path, monkeypatch):
    """Snapshot the source suite and workload config with each prepared version-three leg."""
    monkeypatch.setattr(comparison, "ROOT", tmp_path)
    monkeypatch.setattr(comparison, "PHASE2", tmp_path)
    monkeypatch.setattr(comparison, "ARTIFACT_ROOT", tmp_path / "artifacts")
    source_suite = tmp_path / "source-suite.yaml"
    source_suite.write_text("version: 1\n")
    workload_config = tmp_path / "workload.yaml"
    workload_config.write_text("version: 1\n")
    engine_paths = [tmp_path / "engine-a.yaml", tmp_path / "engine-b.yaml"]
    old_service, old_engine = _prefill_settings(2048)
    new_service, new_engine = _prefill_settings(1024)
    for path, engine in zip(engine_paths, (old_engine, new_engine)):
        path.write_text(yaml.safe_dump({"runtime": "vllm", **engine}))
    service_paths = [tmp_path / "baseline.yaml", tmp_path / "candidate.yaml"]
    service_data = {
        "service": {"host": "127.0.0.1", "port": 8000, "workers": 1},
        "backend": {"runtime": "vllm", "config": "engine.yaml", "base_url": "http://127.0.0.1:8001/v1"},
        **old_service,
    }
    for path in service_paths:
        path.write_text(yaml.safe_dump(service_data))
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump({
        "version": 3, "mode": "treatment", "study": "chunked_prefill_budget", "pairs": 3,
        "baseline_service": str(service_paths[0]), "candidate_service": str(service_paths[1]),
        "suite": str(workload_config),
    }))
    cases = [{"case_id": "decode-1", "prompt": "x", "max_tokens": 1, "priority": 1,
              "role": "decode", "wave": 1}]
    workload = {"version": 1, "source_suite": str(source_suite), "source_hash": "a" * 64,
                "controls": {}, "cases": cases, "waves": [["decode-1"]],
                "warmup_cases": [{"case_id": "warmup-1", "prompt": "y", "max_tokens": 1,
                                  "priority": 1, "role": "warmup"}]}
    monkeypatch.setattr(comparison, "load_prefill_workload", lambda path: workload)
    monkeypatch.setattr(comparison, "_normal_service", lambda path: (
        (old_service, old_engine, engine_paths[0]) if path == service_paths[0]
        else (new_service, new_engine, engine_paths[1])))
    monkeypatch.setattr(comparison, "load_service_config", lambda path:
                        SimpleNamespace(runtime="vllm", model=old_engine))
    monkeypatch.setattr(comparison, "build_launch_spec", lambda runtime, cfg, interpreter: {
        "runtime": runtime, "engine_version": "0.30.0", "command": [str(interpreter), "engine"]})

    folder = comparison.prepare_comparison(recipe_path)

    manifest = json.loads((folder / "manifest.json").read_text())
    assert Path(manifest["workload_config_snapshot"]).read_text() == workload_config.read_text()
    assert Path(manifest["source_suite_snapshot"]).read_text() == source_suite.read_text()
    for leg in manifest["legs"]:
        assert set(leg["input_hashes"]) == {
            "suite", "engine", "service", "launch", "workload_config", "source_suite"}
        comparison._verify_leg_inputs(manifest, leg, folder)
    comparison._verify_recipe_snapshot(manifest, folder)


def test_recipe_checks_current_control_and_pair_order():
    """Accept the checked-in A/A control and produce its two legs.

    Flow: Current recipe loaded → Control identity checked → Ordered legs returned
    """
    recipe = comparison.load_recipe("Ideas/phase2/controlled-comparison.yaml")
    assert recipe["differences"] == {}
    assert comparison._condition_order(recipe) == [(1, "A"), (1, "B")]


def test_recipe_validates_suite_schema_before_preparing(monkeypatch):
    """Reject a suite that the existing runner cannot load during preparation.

    Flow: Valid recipe resolves → Suite validator rejects its contents → Recipe preparation fails
    """
    def reject_suite(path):
        raise ValueError("invalid benchmark suite")

    monkeypatch.setattr(comparison, "load_suite", reject_suite)
    with pytest.raises(ValueError, match="invalid benchmark suite"):
        comparison.load_recipe("Ideas/phase2/controlled-comparison.yaml")


def test_treatment_order_is_balanced():
    """Alternate the condition order over three treatment pairs.

    Flow: Treatment mode selected → Pair order expanded → A-B, B-A, A-B returned
    """
    assert comparison._condition_order({"mode": "treatment"}) == [
        (1, "A"), (1, "B"), (2, "B"), (2, "A"), (3, "A"), (3, "B")]


def test_recipe_rejects_unknown_fields_and_pair_count(tmp_path):
    """Reject recipe extensions and pair counts outside the mode contract.

    Flow: Valid recipe copied → Unknown field or pair count changed → Validation error raised
    """
    source = Path("Ideas/phase2/controlled-comparison.yaml")
    recipe = yaml.safe_load(source.read_text())
    recipe["extra"] = True
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="required fields"):
        comparison.load_recipe(path)
    recipe.pop("extra")
    recipe["pairs"] = 3
    path.write_text(yaml.safe_dump(recipe))
    with pytest.raises(ValueError, match="requires 1 pair"):
        comparison.load_recipe(path)


def test_capacity_treatments_require_exact_coupled_fields():
    """Accept the two capacity studies and reject unrelated setting changes.

    Flow: Capacity settings supplied → Check exact sequence and token treatments → Extra change rejected
    """
    old_service, old_engine = _capacity_settings(2)
    new_service, new_engine = _capacity_settings(4)
    differences = {"admission.max_in_flight": (2, 4), "engine.max_num_seqs": (2, 4)}
    comparison._check_treatment(2, "treatment", "sequence_capacity", differences,
                                old_service, new_service, old_engine, new_engine)
    fixed_service, fixed_engine = _capacity_settings(4, 6144)
    full_service, full_engine = _capacity_settings(4, 16384)
    comparison._check_treatment(2, "treatment", "token_budget",
                                {"admission.max_tokens_in_flight": (6144, 16384)},
                                fixed_service, full_service, fixed_engine, full_engine)
    with pytest.raises(ValueError, match="sequence capacity"):
        comparison._check_treatment(2, "treatment", "sequence_capacity",
                                    {**differences, "engine.dtype": ("bfloat16", "float16")},
                                    old_service, new_service, old_engine, new_engine)


def test_capacity_treatment_rejects_uncoupled_slots():
    """Reject capacity settings whose admission and engine sequence limits differ.

    Flow: Uncoupled limits supplied → Check sequence treatment → Validation error raised
    """
    old_service, old_engine = _capacity_settings(2)
    new_service, new_engine = _capacity_settings(4)
    new_service["admission"]["max_in_flight"] = 8
    with pytest.raises(ValueError, match="must equal"):
        comparison._check_treatment(2, "treatment", "sequence_capacity",
                                    {"admission.max_in_flight": (2, 8),
                                     "engine.max_num_seqs": (2, 4)},
                                    old_service, new_service, old_engine, new_engine)


def test_capacity_control_also_requires_coupled_sequence_limits():
    """Require engine and gateway capacity to agree even in an A/A control.

    Flow: Identical but internally inconsistent conditions supplied → Control checked → Rejected
    """
    service, engine = _capacity_settings(2)
    service["admission"]["max_in_flight"] = 4
    with pytest.raises(ValueError, match="must equal"):
        comparison._check_treatment(2, "control", "sequence_capacity", {},
                                    service, service, engine, engine)


def test_version_two_recipe_uses_capacity_loader(tmp_path, monkeypatch):
    """Load a version-two recipe through the capacity workload boundary.

    Flow: Capacity recipe supplied → Normalize service settings → Capacity loader called → Recipe returned
    """
    paths = {name: tmp_path / name for name in ("baseline.yaml", "candidate.yaml", "capacity.yaml")}
    for path in paths.values():
        path.write_text("value: true\n")
    recipe_path = tmp_path / "recipe.yaml"
    recipe_path.write_text(yaml.safe_dump({
        "version": 2, "mode": "treatment", "study": "sequence_capacity", "pairs": 3,
        "baseline_service": str(paths["baseline.yaml"]),
        "candidate_service": str(paths["candidate.yaml"]), "suite": str(paths["capacity.yaml"]),
    }))
    old_service, old_engine = _capacity_settings(2)
    new_service, new_engine = _capacity_settings(4)
    monkeypatch.setattr(comparison, "_inside", lambda path, root: True)
    monkeypatch.setattr(comparison, "_normal_service", lambda path: (
        (old_service, old_engine, path) if path.name == "baseline.yaml"
        else (new_service, new_engine, path)))
    loaded = []
    monkeypatch.setattr(comparison, "load_capacity_workload", lambda path: loaded.append(path) or {})

    recipe = comparison.load_recipe(recipe_path)

    assert recipe["study"] == "sequence_capacity"
    assert set(recipe["differences"]) == {"admission.max_in_flight", "engine.max_num_seqs"}
    assert loaded == [paths["capacity.yaml"]]


def test_prepare_snapshots_all_legs_inside_campaign(tmp_path, monkeypatch):
    """Save suite, configs, and commands below the selected artifact root.

    Flow: A/A recipe checked → Launch spec controlled → Campaign prepared → Paths checked
    """
    monkeypatch.setattr(comparison, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(comparison, "PHASE2", tmp_path)
    monkeypatch.setattr(comparison, "build_launch_spec", lambda runtime, cfg, interpreter: {
        "runtime": runtime, "engine_version": "0.30.0", "command": [str(interpreter), "engine"]})
    folder = comparison.prepare_comparison("Ideas/phase2/controlled-comparison.yaml")
    manifest = json.loads((folder / "manifest.json").read_text())
    assert manifest["status"] == "prepared"
    assert [leg["id"] for leg in manifest["legs"]] == ["pair-01-A", "pair-01-B"]
    for leg in manifest["legs"]:
        assert Path(leg["service_config"]).is_file()
        assert Path(leg["directory"], "engine.yaml").is_file()
        assert Path(leg["directory"], "launch.json").is_file()
        assert folder.resolve() in Path(leg["service_config"]).resolve().parents
        assert set(leg["input_hashes"]) == {"suite", "engine", "service", "launch"}
    first = manifest["legs"][0]
    engine_path = Path(first["directory"], "engine.yaml")
    engine_path.write_text(engine_path.read_text() + "\n# changed\n")
    with pytest.raises(ValueError, match="snapshot is missing or changed"):
        comparison._verify_leg_inputs(manifest, first, folder)


def test_collect_refuses_out_of_order_leg_before_service_access(tmp_path, monkeypatch):
    """Enforce saved leg order before contacting the local service.

    Flow: Campaign with first leg pending → Second leg requested → Order error raised
    """
    monkeypatch.setattr(comparison, "PHASE2", tmp_path)
    folder = tmp_path / "campaign"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({
        "legs": [{"id": "pair-01-A", "status": "prepared"}]}))
    with pytest.raises(ValueError, match="saved order"):
        comparison.collect_leg(folder, "pair-01-B")


def test_compare_rejects_incomplete_campaign_and_external_paths(tmp_path, monkeypatch):
    """Reject incomplete legs before reading run data and contain saved paths.

    Flow: Incomplete campaign supplied → Comparison refused → External campaign path refused
    """
    monkeypatch.setattr(comparison, "PHASE2", tmp_path)
    folder = tmp_path / "campaign"
    folder.mkdir()
    (folder / "manifest.json").write_text(json.dumps({
        "campaign_id": "campaign", "mode": "control",
        "legs": [{"status": "prepared"}]}))
    with pytest.raises(ValueError, match="incomplete legs"):
        comparison.compare_campaign(folder)
    with pytest.raises(ValueError, match="inside Ideas/phase2"):
        comparison.compare_campaign(tmp_path.parent)


def test_manifest_writer_rejects_nonfinite_values(tmp_path):
    """Keep campaign JSON finite and report invalid data at serialization.

    Flow: Nonfinite manifest value supplied → JSON encoding rejects it
    """
    with pytest.raises(ValueError):
        comparison._atomic_json(tmp_path / "manifest.json", {"value": float("nan")})


def test_idea4_recipe_prepares_six_single_setting_change_legs(tmp_path, monkeypatch):
    """Prepare all treatment snapshots with only the eager switch changed.

    Flow: Idea 4 recipe supplied → Six ordered snapshots prepared → Settings and paths checked
    """
    monkeypatch.setattr(comparison, "ARTIFACT_ROOT", tmp_path)
    monkeypatch.setattr(comparison, "PHASE2", tmp_path)
    monkeypatch.setattr(comparison, "build_launch_spec", lambda runtime, cfg, interpreter: {
        "runtime": runtime, "engine_version": "0.30.0", "command": [str(interpreter), "engine"]})
    recipe = comparison.load_recipe("Ideas/phase2/idea-4-eager-vs-compiled.yaml")
    assert recipe["differences"] == {"engine.enforce_eager": [True, False]}
    folder = comparison.prepare_comparison("Ideas/phase2/idea-4-eager-vs-compiled.yaml")
    manifest = json.loads((folder / "manifest.json").read_text())
    assert [leg["id"] for leg in manifest["legs"]] == [
        "pair-01-A", "pair-01-B", "pair-02-B", "pair-02-A", "pair-03-A", "pair-03-B"]
    assert [yaml.safe_load(Path(leg["directory"], "engine.yaml").read_text())["enforce_eager"]
            for leg in manifest["legs"]] == [True, False, False, True, True, False]
    assert all(folder.resolve() in Path(leg["service_config"]).resolve().parents
               for leg in manifest["legs"])


def test_fresh_identity_uses_historical_service_observation():
    """Reject a reused engine even when an older top-level identity is null.

    Flow: Historical completed leg supplied → Read service observation → Reused instance rejected
    """
    campaign = {"legs": [{"status": "completed", "instance_id": None,
                          "service_before": {"instance_id": "old", "gateway_pid": 100},
                          "service_after": {"gateway_pid": 100}}]}
    with pytest.raises(ValueError, match="restart the engine"):
        comparison._require_fresh_service(campaign, {
            "instance_id": "old", "gateway_pid": 101, "engine_pid": 201})
    with pytest.raises(ValueError, match="restart the gateway"):
        comparison._require_fresh_service(campaign, {
            "instance_id": "new", "gateway_pid": 100, "engine_pid": 202})
    comparison._require_fresh_service(campaign, {
        "instance_id": "new", "gateway_pid": 102, "engine_pid": 202})


def test_engine_sequence_count_reads_one_bounded_native_argument(tmp_path):
    """Read one effective sequence count and reject oversized process arguments.

    Flow: Process arguments supplied → Parse native sequence flag → Return value or reject oversized input
    """
    process = tmp_path / "123"
    process.mkdir()
    command = process / "cmdline"
    command.write_bytes(b"python\0-m\0server\0--max-num-seqs\08\0")
    assert comparison._engine_sequence_count(123, tmp_path) == 8
    command.write_bytes(b"x" * 65537)
    with pytest.raises(ValueError, match="exceeds"):
        comparison._engine_sequence_count(123, tmp_path)


def test_service_observation_checks_running_limits(monkeypatch):
    """Accept matching live capacity and reject a changed gateway slot limit.

    Flow: Live observations supplied → Compare gateway and process limits → Return evidence or reject mismatch
    """
    admission = {"max_in_flight": 4, "max_queued": 8, "max_intake": 16,
                 "max_tokens_in_flight": 32768, "in_flight": 0, "queued": 0,
                 "reserved_tokens_in_flight": 0}
    bodies = {
        "/health": {"ok": True, "process_id": 100, "model": "model",
                    "admission": admission, "abort_pending": 0},
        "/ready": {"ready": True},
        "/_control/info": {"runtime": "vllm", "instance_id": "engine-instance",
                           "engine_version": "0.30.0", "process_id": 200, "active": {}},
    }

    class Response:
        def __init__(self, value):
            self.value = value
            self.content = json.dumps(value).encode()

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def raise_for_status(self):
            return None

        def iter_bytes(self, chunk_size):
            assert chunk_size == 8192
            yield self.content

    class Client:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def stream(self, method, url):
            assert method == "GET"
            return Response(next(value for suffix, value in bodies.items() if url.endswith(suffix)))

    cfg = SimpleNamespace(host="127.0.0.1", port=8000, runtime="vllm",
                          model={"port": 8001, "logical_name": "model", "max_num_seqs": 4},
                          admission=SimpleNamespace(max_in_flight=4, max_queued=8,
                                                    max_intake=16, max_tokens_in_flight=32768))
    monkeypatch.setattr(comparison.httpx, "Client", lambda timeout: Client())
    monkeypatch.setattr(comparison, "_engine_sequence_count", lambda process_id: 4)
    observed = comparison._service_observations(cfg, "0.30.0")
    assert observed["engine_max_num_seqs"] == 4
    admission["max_in_flight"] = 8
    with pytest.raises(RuntimeError, match="identity-matched"):
        comparison._service_observations(cfg, "0.30.0")


def test_checked_suite_rebuilds_runs_and_rejects_external_raw_paths(tmp_path, monkeypatch):
    """Recompute saved suite values from contained raw run directories.

    Flow: Suite and raw run paths supplied → Check containment and coverage → Rebuild aggregates
    """
    campaign = tmp_path / "campaign"
    suite_dir = campaign / "suite"
    suite_dir.mkdir(parents=True)
    case_ids = [f"case-{index}" for index in range(10)]
    cases = [{"case_id": case_id} for case_id in case_ids]
    runs = []
    for profile in ("sequential", "concurrent", "overload"):
        raw_dir = campaign / "runs" / profile
        raw_dir.mkdir(parents=True)
        runs.append({"profile": profile, "repeat": 1, "directory": str(raw_dir),
                     "run_id": profile, "workload_hash": profile})
    suite = {"status": "completed", "planned_repeats": 1, "cases": cases, "runs": runs}
    (suite_dir / "suite.json").write_text(json.dumps(suite))

    def summarize(raw_dir, selected_cases):
        profile = raw_dir.name
        normal = profile != "overload"
        return {"run_id": profile, "workload_hash": profile, "stop_reason": None,
                "context_check": {"over_capacity": []},
                "case_counts": {case_id: 1 for case_id in case_ids} if normal else {},
                "metrics": {
                    "outcomes": {"completed": 10 if normal else 2,
                                 "counts": {"rejected": 1, "failed": 0, "unknown": 0}},
                    "prompt_tokens": {"known_requests": 10 if normal else 2},
                    "completion_tokens": {"known_requests": 10 if normal else 2},
                    "admission_parity": {"missing_pairs": 0, "mismatches": 0},
                }, "throughput": {"output_tokens_per_s": 100.0},
                "hardware": {}, "cases": {}}

    monkeypatch.setattr(comparison, "summarize_run", summarize)
    checked = comparison._checked_suite(suite_dir, campaign)
    assert [run["profile"] for run in checked["runs"]] == ["sequential", "concurrent", "overload"]
    assert checked["aggregate"]["concurrent"]["throughput.output_tokens_per_s"]["median"] == 100.0

    external = tmp_path / "external"
    external.mkdir()
    suite["runs"][0]["directory"] = str(external)
    (suite_dir / "suite.json").write_text(json.dumps(suite))
    with pytest.raises(ValueError, match="inside the campaign"):
        comparison._checked_suite(suite_dir, campaign)


def test_paired_summary_reports_direction_and_observed_range():
    """Retain all pair changes and summarize their observed distribution.

    Flow: Three paired changes supplied → Calculate median and range → Return all pair values
    """
    pairs = [{"metrics": {"throughput": {"relative_change_pct": value}}}
             for value in (10.0, -10.0, 30.0)]
    summary = comparison._paired_summary(pairs)["throughput"]
    assert summary == {"pair_changes_pct": [10.0, -10.0, 30.0], "known_pairs": 3,
                       "median_change_pct": 10.0, "min_change_pct": -10.0,
                       "max_change_pct": 30.0}
    assert comparison._paired_summary([{"metrics": {"throughput": {
        "relative_change_pct": None}}}])["throughput"]["median_change_pct"] is None


def test_selected_values_includes_decode_heavy_case_metrics():
    """Read the actual flattened per-case paths returned by suite aggregation.

    Flow: Aggregated profile metrics supplied → Decode-heavy latency and output counts selected
    → Values returned for pair comparison
    """
    suite = {"aggregate": {
        "sequential": {
            "cases.short-prefill-long-decode.total_ms.p50": {"median": 1200.0},
            "cases.short-prefill-long-decode.completion_tokens.sum": {"median": 256},
        },
        "concurrent": {
            "cases.short-prefill-long-decode.total_ms.p50": {"median": 900.0},
            "cases.short-prefill-long-decode.completion_tokens.sum": {"median": 256},
        },
    }}

    selected = comparison._selected_values(suite)
    assert selected["sequential.cases.short-prefill-long-decode.total_ms.p50"] == 1200.0
    assert selected["sequential.cases.short-prefill-long-decode.completion_tokens.sum"] == 256
    assert selected["concurrent.cases.short-prefill-long-decode.total_ms.p50"] == 900.0
    assert selected["concurrent.cases.short-prefill-long-decode.completion_tokens.sum"] == 256


def test_selected_values_uses_capacity_throughput_and_latency():
    """Select the primary capacity rate and its latency tradeoff.

    Flow: Capacity aggregate supplied → Read selected medians → Return comparison values
    """
    suite = {"aggregate": {"capacity": {
        "throughput.output_tokens_per_s": {"median": 120.0},
        "metrics.total_ms.p90": {"median": 800.0},
    }}}
    values = comparison._selected_values(suite)
    assert values["capacity.throughput.output_tokens_per_s"] == 120.0
    assert values["capacity.metrics.total_ms.p90"] == 800.0


def test_compare_command_returns_one_for_invalid_evidence(monkeypatch, capsys):
    """Return failure status when saved evidence cannot support a comparison.

    Flow: Invalid comparison result supplied → Print result → Return status one
    """
    monkeypatch.setattr(comparison, "compare_campaign", lambda _: {"valid": False})
    assert comparison.main(["compare", "--campaign", "campaign"]) == 1
    assert '"valid": false' in capsys.readouterr().out
