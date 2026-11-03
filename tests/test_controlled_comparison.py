"""Check recipe, leg order, artifact safety, and comparison requirements.

Flow: Checked inputs supplied → Prepare campaign or reject evidence → Check saved state
"""
import json
from pathlib import Path

import pytest
import yaml

import benchmark.controlled_comparison as comparison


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


def test_compare_command_returns_one_for_invalid_evidence(monkeypatch, capsys):
    """Return failure status when saved evidence cannot support a comparison.

    Flow: Invalid comparison result supplied → Print result → Return status one
    """
    monkeypatch.setattr(comparison, "compare_campaign", lambda _: {"valid": False})
    assert comparison.main(["compare", "--campaign", "campaign"]) == 1
    assert '"valid": false' in capsys.readouterr().out
