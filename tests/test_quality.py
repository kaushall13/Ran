"""Check fixed-case validation, answer scoring, and saved-run comparison."""
import hashlib
import json
from pathlib import Path

import pytest

from evaluation.quality import (
    PASSES,
    QualityCase,
    compare_outputs,
    load_cases,
    score_case,
    score_exact,
    score_numeric,
)

CASE_FIELDS = {"case_id", "group", "scorer", "prompt", "expected", "max_tokens"}


def _row(case_id="one", group="short_exact", scorer="exact", expected="CEDAR-17", **values):
    row = {"case_id": case_id, "group": group, "scorer": scorer, "prompt": "Return the answer.",
           "expected": expected, "max_tokens": 8}
    if scorer == "numeric":
        row.update(atol="0", rtol="0")
    row.update(values)
    return row


def _write_cases(path: Path, rows: list[dict]) -> bytes:
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()
    path.write_bytes(data)
    return data


def _run(tmp_path: Path, name: str, *, texts=None, quality_changes=None, status="completed",
         score_changes=None, extra_outputs=None, engine="vllm", weight="weight-a") -> Path:
    directory = tmp_path / name
    directory.mkdir()
    rows = [_row(), _row("two", "short_numeric", "numeric", "2", atol="0", rtol="0")]
    case_bytes = _write_cases(directory / "cases.jsonl", rows)
    cases = load_cases(directory / "cases.jsonl")
    texts = texts or {}
    score_changes = score_changes or {}
    output_rows = []
    client_id = service_id = 0
    for case in cases:
        for pass_number in range(1, PASSES + 1):
            client_id += 1
            service_id += 1
            text = texts.get((case.case_id, pass_number), "CEDAR-17" if case.scorer == "exact" else "2")
            score = score_case(case, text)
            score.update(score_changes.get((case.case_id, pass_number), {}))
            output_rows.append({"run_id": name[0] * 32, "case_id": case.case_id,
                "pass_number": pass_number, "attempted": True, "outcome": "completed", "text": text,
                "client_request_id": f"{client_id:032x}", "request_id": f"{service_id + 100:032x}",
                "score": score})
    if extra_outputs:
        output_rows.extend(extra_outputs)
    (directory / "outputs.jsonl").write_text(
        "".join(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n" for row in output_rows),
        encoding="utf-8")
    quality = {"scorer_version": 1, "protocol_version": 1, "evaluator_hash": "a" * 64,
        "tokenizer_identity": {"tokenizer.json": "b" * 64}, "prompt_counts": {"one": 5, "two": 6},
        "logical_model": "qwen-test"}
    quality.update(quality_changes or {})
    manifest = {"run_id": name[0] * 32, "run_status": status,
        "workload": {"cases_sha256": hashlib.sha256(case_bytes).hexdigest(),
            "case_count": len(cases), "pass_count": PASSES},
        "settings": {"quality": quality, "engine": engine},
        "model": {"weight": weight}}
    (directory / "manifest.json").write_text(json.dumps(manifest, allow_nan=False), encoding="utf-8")
    accepted = all(row["score"]["passed"] is True for row in output_rows[:len(cases) * PASSES])
    (directory / "summary.json").write_text(json.dumps({"accepted": accepted}), encoding="utf-8")
    return directory


def test_loader_accepts_exact_and_numeric_cases(tmp_path):
    path = tmp_path / "cases.jsonl"
    _write_cases(path, [_row(), _row("two", "short_numeric", "numeric", "2")])

    cases = load_cases(path)

    assert cases == [
        QualityCase("one", "short_exact", "exact", "Return the answer.", "CEDAR-17", 8),
        QualityCase("two", "short_numeric", "numeric", "Return the answer.", "2", 8, "0", "0"),
    ]


@pytest.mark.parametrize("contents", [
    "",
    "{broken}\n",
    "[]\n",
    "\n",
    json.dumps(_row(extra=True)) + "\n",
    json.dumps({key: value for key, value in _row().items() if key != "expected"}) + "\n",
    json.dumps(_row(max_tokens=True)) + "\n",
    json.dumps(_row(prompt="x" * 65_537)) + "\n",
    json.dumps(_row(case_id="  ")) + "\n",
    json.dumps(_row(group="short_numeric")) + "\n",
    json.dumps(_row("n", "short_numeric", "numeric", "1e33")) + "\n",
    json.dumps(_row("n", "short_numeric", "numeric", "1", atol="-1")) + "\n",
    json.dumps(_row("n", "short_numeric", "numeric", "1", atol="NaN")) + "\n",
    json.dumps(_row(atol="0", rtol="0")) + "\n",
])
def test_loader_rejects_invalid_schemas_and_values(tmp_path, contents):
    path = tmp_path / "cases.jsonl"
    path.write_text(contents, encoding="utf-8")

    with pytest.raises(ValueError):
        load_cases(path)


def test_loader_rejects_duplicate_ids_blank_lines_and_oversized_files(tmp_path):
    path = tmp_path / "cases.jsonl"
    _write_cases(path, [_row(), _row()])
    with pytest.raises(ValueError, match="duplicated"):
        load_cases(path)
    path.write_text(json.dumps(_row()) + "\n\n", encoding="utf-8")
    with pytest.raises(ValueError, match="blank"):
        load_cases(path)
    path.write_bytes(b"x" * (1_048_576 + 1))
    with pytest.raises(ValueError, match="mebibyte"):
        load_cases(path)


def test_loader_limits_case_count(tmp_path):
    path = tmp_path / "cases.jsonl"
    _write_cases(path, [_row(str(index)) for index in range(65)])

    with pytest.raises(ValueError, match="64 cases"):
        load_cases(path)


def test_exact_score_trims_outer_whitespace_and_preserves_unicode():
    assert score_exact(" \n café\t", "café") == {
        "scorer": "exact", "reference": "café", "normalized_answer": "café",
        "passed": True, "reason": "exact_match",
    }


@pytest.mark.parametrize("answer", ["cedar-17", "CEDAR 17", "CEDAR-17.", "reason: CEDAR-17", "", "   "])
def test_exact_score_rejects_changed_text(answer):
    score = score_exact(answer, "CEDAR-17")
    assert score["passed"] is False
    assert score["reason"] == ("empty_answer" if not answer.strip() else "exact_mismatch")


@pytest.mark.parametrize("answer", ["0.625", ".625", "6.25e-1", "+6.25E-1"])
def test_numeric_score_accepts_equivalent_decimal_literals(answer):
    score = score_numeric(answer, "0.625", "0", "0")
    assert score["passed"] is True
    assert score["actual"] == "0.625"
    assert score["absolute_error"] == "0.000"


@pytest.mark.parametrize(("answer", "reason"), [
    ("0.625 kg", "invalid_numeric_literal"), ("1,000", "invalid_numeric_literal"),
    ("5/8", "invalid_numeric_literal"), ("0.625 or 1", "invalid_numeric_literal"),
    ("answer is 0.625", "invalid_numeric_literal"), ("Infinity", "invalid_numeric_literal"),
    ("1e33", "exponent_out_of_range"), ("1" * 65, "numeric_too_long"),
    ("", "empty_answer"),
])
def test_numeric_score_rejects_nonliteral_answers(answer, reason):
    score = score_numeric(answer, "0.625", "0", "0")
    assert score["passed"] is False
    assert score["reason"] == reason


def test_numeric_score_checks_inclusive_absolute_and_relative_boundaries():
    assert score_numeric("1.000001", "1", "0.000001", "0")["passed"] is True
    assert score_numeric("1.0000010000000001", "1", "0.000001", "0")["passed"] is False
    assert score_numeric("102", "100", "0", "0.02")["passed"] is True
    assert score_numeric("102.0001", "100", "0", "0.02")["passed"] is False


def test_numeric_score_handles_zero_and_negative_references():
    assert score_numeric("0.01", "0", "0.01", "0.5")["passed"] is True
    assert score_numeric("0.0101", "0", "0.01", "0.5")["passed"] is False
    assert score_numeric("-102", "-100", "0", "0.02")["passed"] is True


def test_score_case_uses_the_declared_scorer():
    exact = QualityCase("e", "short_exact", "exact", "p", "BLUE", 4)
    numeric = QualityCase("n", "short_numeric", "numeric", "p", "-84", 4, "0", "0")

    assert score_case(exact, "BLUE")["passed"] is True
    assert score_case(numeric, "-84")["passed"] is True


def test_comparator_accepts_complete_compatible_runs_and_keeps_treatments(tmp_path):
    baseline = _run(tmp_path, "a-baseline", engine="vllm-eager", weight="bf16")
    candidate = _run(tmp_path, "b-candidate", engine="vllm-compiled", weight="fp8")

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is True
    assert result["transitions"] == []
    assert result["changed_answers"] == []


def test_comparator_reports_changed_text_even_when_both_answers_pass(tmp_path):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate", texts={("two", 2): "2.0"})

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is True
    assert result["changed_answers"] == [{"case_id": "two", "pass_number": 2,
        "baseline": "2", "candidate": "2.0"}]


def test_comparator_rejects_candidate_failure_and_reports_transition(tmp_path):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate", texts={("one", 2): "CEDAR 17"})

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "candidate_quality_failed" in result["reasons"]
    assert result["transitions"] == [{"case_id": "one", "pass_number": 2, "from": True, "to": False}]


def test_comparator_rejects_identical_wrong_answers(tmp_path):
    wrong = {("one", pass_number): "CEDAR 17" for pass_number in range(1, PASSES + 1)}
    baseline = _run(tmp_path, "a-baseline", texts=wrong)
    candidate = _run(tmp_path, "b-candidate", texts=wrong)

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "baseline_quality_failed" in result["reasons"]
    assert "candidate_quality_failed" in result["reasons"]


@pytest.mark.parametrize("quality_changes, reason", [
    ({"tokenizer_identity": {"tokenizer.json": "c" * 64}}, "incompatible_tokenizer_identity"),
    ({"evaluator_hash": "d" * 64}, "incompatible_evaluator_hash"),
    ({"logical_model": "other"}, "incompatible_logical_model"),
    ({"prompt_counts": {"one": 7, "two": 6}}, "incompatible_prompt_counts"),
    ({"protocol_version": 2}, "candidate_invalid"),
])
def test_comparator_rejects_incompatible_required_identity(tmp_path, quality_changes, reason):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate", quality_changes=quality_changes)

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert any(reason in item for item in result["reasons"])


def test_comparator_recomputes_raw_text_instead_of_trusting_saved_flags(tmp_path):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate", texts={("one", 1): "CEDAR 17"},
                     score_changes={("one", 1): {"passed": True}})

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "candidate_invalid: attempts contain failed or inconsistent scores" in result["reasons"]


def test_comparator_rejects_missing_duplicate_and_unknown_attempts(tmp_path):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate")
    rows_path = candidate / "outputs.jsonl"
    rows = [json.loads(line) for line in rows_path.read_text().splitlines()]
    rows.pop()
    rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "candidate_invalid: attempt coverage is incomplete" in result["reasons"]

    candidate = _run(tmp_path, "c-duplicate")
    rows = [json.loads(line) for line in (candidate / "outputs.jsonl").read_text().splitlines()]
    rows.append(dict(rows[0]))
    (candidate / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = compare_outputs(baseline, candidate)
    assert "candidate_invalid: attempt identity is duplicated" in result["reasons"]

    candidate = _run(tmp_path, "d-unknown")
    rows = [json.loads(line) for line in (candidate / "outputs.jsonl").read_text().splitlines()]
    rows[-1]["case_id"] = "unknown"
    (candidate / "outputs.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    result = compare_outputs(baseline, candidate)
    assert "candidate_invalid: attempt identity is unknown" in result["reasons"]


def test_comparator_rejects_changed_case_snapshot(tmp_path):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate")
    case_path = candidate / "cases.jsonl"
    case_path.write_text(case_path.read_text(encoding="utf-8").replace("CEDAR-17", "CEDAR-18"), encoding="utf-8")

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "candidate_invalid: manifest case hash does not match cases.jsonl" in result["reasons"]


def test_comparator_rejects_incomplete_manifest(tmp_path):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate", status="incomplete")

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "candidate_invalid: run did not complete final checks" in result["reasons"]


def test_comparator_rejects_missing_tokenizer_identity_even_when_both_runs_match(tmp_path):
    missing = {"tokenizer_identity": None}
    baseline = _run(tmp_path, "a-baseline", quality_changes=missing)
    candidate = _run(tmp_path, "b-candidate", quality_changes=missing)

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "baseline_invalid: tokenizer identity is missing" in result["reasons"]


def test_comparator_rejects_summary_acceptance_that_disagrees_with_raw_answers(tmp_path):
    baseline = _run(tmp_path, "a-baseline")
    candidate = _run(tmp_path, "b-candidate")
    (candidate / "summary.json").write_text('{"accepted":false}', encoding="utf-8")

    result = compare_outputs(baseline, candidate)

    assert result["accepted"] is False
    assert "candidate_summary_mismatch" in result["reasons"]


def test_shipped_suite_has_frozen_references_when_present():
    path = Path(__file__).resolve().parents[1] / "evaluation" / "cases.jsonl"
    if not path.is_file():
        pytest.skip("parent agent has not added the shipped corpus")

    cases = load_cases(path)

    assert len(cases) == 12
    assert {case.case_id: case.expected for case in cases} == {
        "exact-label": "CEDAR-17", "exact-record": "R42", "exact-rule": "BLUE",
        "exact-unicode": "café", "numeric-add": "95", "numeric-negative": "-84",
        "numeric-decimal": "0.625", "numeric-rounded": "0.3333333333333333",
        "long-start": "LARK-41", "long-end": "PINE-63", "long-update": "27", "long-sum": "37",
    }
    assert sum(case.group == "short_exact" for case in cases) == 4
    assert sum(case.group == "short_numeric" for case in cases) == 4
    assert sum(case.scorer == "exact" for case in cases) == 6
    assert sum(case.scorer == "numeric" for case in cases) == 6
    assert {case.case_id: (case.atol, case.rtol) for case in cases if case.scorer == "numeric"} == {
        "numeric-add": ("0", "0"), "numeric-negative": ("0", "0"),
        "numeric-decimal": ("0", "0"), "numeric-rounded": ("0.000001", "0"),
        "long-update": ("0", "0"), "long-sum": ("0", "0"),
    }
