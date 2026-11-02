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
