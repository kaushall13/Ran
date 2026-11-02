"""Load fixed quality cases, score answers, and compare saved quality runs.

JSONL means JavaScript Object Notation Lines. Decimal tolerance compares one numeric answer with a fixed reference.
Flow: Read checked cases → Score completed answers → Validate run evidence → Return verdicts
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, DecimalException, localcontext
import hashlib
import json
from pathlib import Path
import re

SCORER_VERSION = 1
PROTOCOL_VERSION = 1
PASSES = 3
MAX_CASES = 64
MAX_CASE_FILE_BYTES = 1_048_576
MAX_PROMPT_CHARS = 65_536
MAX_NUMBER_CHARS = 64
MAX_DECIMAL_EXPONENT = 32
_MAX_ARTIFACT_BYTES = 16 * 1_048_576
_CASE_FIELDS = frozenset(("case_id", "group", "scorer", "prompt", "expected", "max_tokens"))
_NUMERIC_FIELDS = frozenset(("atol", "rtol"))
_NUMBER = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE]([+-]?\d+))?\Z")
_HEX_ID = re.compile(r"[a-f0-9]{32}\Z")
_SHA256 = re.compile(r"[a-f0-9]{64}\Z")


@dataclass(frozen=True)
class QualityCase:
    """Store one checked prompt and its fixed scoring reference.

    Flow: Checked JSON fields received → Immutable case stored → Scorer reads case fields
    """

    case_id: str
    group: str
    scorer: str
    prompt: str
    expected: str
    max_tokens: int
    atol: str | None = None
    rtol: str | None = None


def _reject_constant(value: str) -> None:
    """Reject non-finite JSON values during artifact parsing.

    Flow: JSON constant received → Raise a stable parsing error
    """
    raise ValueError(f"invalid JSON constant: {value}")


def _json_loads(data: str | bytes) -> object:
    """Decode finite JSON data.

    Flow: JSON text received → Parse without non-finite constants → Return the decoded value
    """
    return json.loads(data, parse_constant=_reject_constant)


def _decimal_value(value: object) -> tuple[Decimal | None, str | None]:
    """Parse one bounded finite decimal literal.

    Flow: Decimal text received → Check syntax and bounds → Return the Decimal or a reason
    """
    if not isinstance(value, str):
        return None, "invalid_numeric_literal"
    text = value.strip()
    if not text:
        return None, "empty_answer"
    if len(text) > MAX_NUMBER_CHARS:
        return None, "numeric_too_long"
    match = _NUMBER.fullmatch(text)
    if match is None:
        return None, "invalid_numeric_literal"
    exponent = match.group(1)
    if exponent is not None and abs(int(exponent)) > MAX_DECIMAL_EXPONENT:
        return None, "exponent_out_of_range"
    try:
        number = Decimal(text)
    except DecimalException:
        return None, "invalid_numeric_literal"
    if not number.is_finite():
        return None, "non_finite_number"
    return number, None


def load_cases(path: str | Path) -> list[QualityCase]:
    """Load and validate a bounded JSONL case file.

    Flow: File path received → Check byte and row limits → Validate fields and references → Return ordered cases
    If a case is invalid: Raise ValueError with its line number
    """
    source = Path(path)
    try:
        with source.open("rb") as stream:
            data = stream.read(MAX_CASE_FILE_BYTES + 1)
    except OSError as error:
        raise ValueError(f"cannot read case file: {source}") from error
    if len(data) > MAX_CASE_FILE_BYTES:
        raise ValueError("case file exceeds one mebibyte")
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ValueError("case file must use UTF-8") from error
    cases: list[QualityCase] = []
    seen: set[str] = set()
    for line_number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            raise ValueError(f"line {line_number}: blank lines are not permitted")
        try:
            row = _json_loads(line)
        except (json.JSONDecodeError, ValueError) as error:
            raise ValueError(f"line {line_number}: invalid JSON") from error
        if not isinstance(row, dict):
            raise ValueError(f"line {line_number}: case must be an object")
        scorer = row.get("scorer")
        expected_fields = _CASE_FIELDS | (_NUMERIC_FIELDS if scorer == "numeric" else frozenset())
        if set(row) - expected_fields:
            raise ValueError(f"line {line_number}: unknown case fields")
        if expected_fields - set(row):
            raise ValueError(f"line {line_number}: missing case fields")
        if any(not isinstance(row.get(key), str) for key in ("case_id", "group", "scorer", "prompt", "expected")):
            raise ValueError(f"line {line_number}: case text fields must be strings")
        case_id = row["case_id"]
        group = row["group"]
        prompt = row["prompt"]
        expected = row["expected"]
        if not case_id.strip() or case_id in seen:
            raise ValueError(f"line {line_number}: case identifier is empty or duplicated")
        seen.add(case_id)
        if group not in ("short_exact", "short_numeric", "long_context"):
            raise ValueError(f"line {line_number}: unknown case group")
        if scorer not in ("exact", "numeric"):
            raise ValueError(f"line {line_number}: unknown scorer")
        if (group == "short_exact" and scorer != "exact") or (group == "short_numeric" and scorer != "numeric"):
            raise ValueError(f"line {line_number}: scorer does not match case group")
        if not prompt.strip() or len(prompt) > MAX_PROMPT_CHARS:
            raise ValueError(f"line {line_number}: prompt is empty or too long")
        if not expected.strip():
            raise ValueError(f"line {line_number}: reference is empty")
        max_tokens = row["max_tokens"]
        if type(max_tokens) is not int or not 1 <= max_tokens <= 64:
            raise ValueError(f"line {line_number}: max_tokens must be an integer from 1 to 64")
        if scorer == "numeric":
            for key in ("atol", "rtol"):
                number, reason = _decimal_value(row[key])
                if reason is not None or number is None or number < 0:
                    raise ValueError(f"line {line_number}: {key} must be a bounded nonnegative decimal")
            _, reason = _decimal_value(expected)
            if reason is not None:
                raise ValueError(f"line {line_number}: numeric reference is invalid")
        cases.append(QualityCase(case_id, group, scorer, prompt, expected, max_tokens,
                                 row.get("atol"), row.get("rtol")))
        if len(cases) > MAX_CASES:
            raise ValueError("case file exceeds 64 cases")
    if not cases:
        raise ValueError("case file contains no cases")
    return cases


def score_exact(text: str, expected: str) -> dict:
    """Compare an answer with an exact reference after trimming outer whitespace.

    Flow: Answer and reference received → Strip surrounding whitespace → Return an exact verdict
    """
    normalized = text.strip() if isinstance(text, str) else ""
    reference = expected.strip() if isinstance(expected, str) else ""
    passed = bool(normalized) and normalized == reference
    reason = "empty_answer" if not normalized else "exact_match" if passed else "exact_mismatch"
    return {"scorer": "exact", "reference": reference, "normalized_answer": normalized,
            "passed": passed, "reason": reason}


def score_numeric(text: str, expected: str, atol: str, rtol: str) -> dict:
    """Check one numeric answer against an inclusive absolute and relative tolerance.

    Flow: Answer, reference, and tolerances received → Parse bounded decimals → Return errors and verdict
    """
    normalized = text.strip() if isinstance(text, str) else ""
    result = {"scorer": "numeric", "reference": expected.strip() if isinstance(expected, str) else "",
              "normalized_answer": normalized, "actual": None, "absolute_error": None,
              "allowed_error": None, "passed": False, "reason": None}
    actual, reason = _decimal_value(text)
    if reason is not None or actual is None:
        result["reason"] = reason or "invalid_numeric_literal"
        return result
    reference, reason = _decimal_value(expected)
    if reason is not None or reference is None:
        result["reason"] = "invalid_reference"
        return result
    absolute, reason = _decimal_value(atol)
    if reason is not None or absolute is None or absolute < 0:
        result["reason"] = "invalid_tolerance"
        return result
    relative, reason = _decimal_value(rtol)
    if reason is not None or relative is None or relative < 0:
        result["reason"] = "invalid_tolerance"
        return result
    try:
        with localcontext() as context:
            context.prec = 128
            error = abs(actual - reference)
            allowed = max(absolute, relative * abs(reference))
    except DecimalException:
        result["reason"] = "decimal_arithmetic_error"
        return result
    passed = error <= allowed
    result.update(actual=str(actual), absolute_error=str(error), allowed_error=str(allowed),
                  passed=passed, reason="within_tolerance" if passed else "outside_tolerance")
    return result


def score_case(case: QualityCase, text: str) -> dict:
    """Score answer text with the case's declared scorer.

    Flow: Checked case and answer received → Select exact or numeric scoring → Return score mapping
    """
    if case.scorer == "exact":
        return score_exact(text, case.expected)
    if case.scorer == "numeric":
        return score_numeric(text, case.expected, case.atol or "", case.rtol or "")
    raise ValueError("case scorer is not supported")


def _read_bounded(path: Path, limit: int = _MAX_ARTIFACT_BYTES) -> bytes:
    """Read one artifact below its byte limit.

    Flow: Artifact path received → Read bytes → Return bounded content or raise ValueError
    """
    try:
        with path.open("rb") as stream:
            data = stream.read(limit + 1)
    except OSError as error:
        raise ValueError(f"missing or unreadable artifact: {path.name}") from error
    if len(data) > limit:
        raise ValueError(f"artifact exceeds size limit: {path.name}")
    return data


def _read_json(path: Path) -> object:
    """Read one bounded finite JSON artifact.

    Flow: JSON artifact received → Check size → Decode finite JSON → Return the value
    """
    try:
        return _json_loads(_read_bounded(path))
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"invalid JSON artifact: {path.name}") from error


def _read_jsonl(path: Path) -> list[dict]:
    """Read bounded JSONL records and reject blank or non-object rows.

    Flow: JSONL artifact received → Check size and rows → Return object records
    """
    try:
        content = _read_bounded(path).decode("utf-8")
        lines = content.splitlines()
        if any(not line.strip() for line in lines):
            raise ValueError("blank lines are not permitted")
        rows = [_json_loads(line) for line in lines]
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as error:
        raise ValueError(f"invalid JSONL artifact: {path.name}") from error
    if any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"JSONL rows must be objects: {path.name}")
    return rows


def _run_evidence(directory: str | Path) -> dict:
    """Read one run and check its manifest, cases, attempts, identities, and scores.

    Flow: Run directory received → Read bounded artifacts → Recompute scores → Return checked evidence
    If saved evidence is invalid: Raise ValueError
    """
    root = Path(directory)
    if not root.is_dir():
        raise ValueError("run path is not a directory")
    case_bytes = _read_bounded(root / "cases.jsonl", MAX_CASE_FILE_BYTES)
    cases = load_cases(root / "cases.jsonl")
    manifest = _read_json(root / "manifest.json")
    summary = _read_json(root / "summary.json")
    rows = _read_jsonl(root / "outputs.jsonl")
    if not isinstance(manifest, dict) or not isinstance(summary, dict):
        raise ValueError("manifest and summary must be objects")
    if manifest.get("run_status") != "completed":
        raise ValueError("run did not complete final checks")
    run_id = manifest.get("run_id")
    if not isinstance(run_id, str) or not _HEX_ID.fullmatch(run_id):
        raise ValueError("run identifier is invalid")
    workload = manifest.get("workload")
    quality = manifest.get("settings", {}).get("quality") if isinstance(manifest.get("settings"), dict) else None
    if not isinstance(workload, dict) or not isinstance(quality, dict):
        raise ValueError("manifest workload or quality settings are missing")
    case_hash = hashlib.sha256(case_bytes).hexdigest()
    if workload.get("cases_sha256") != case_hash:
        raise ValueError("manifest case hash does not match cases.jsonl")
    if type(workload.get("case_count")) is not int or workload["case_count"] != len(cases):
        raise ValueError("manifest case count does not match cases.jsonl")
    if type(workload.get("pass_count")) is not int or workload["pass_count"] != PASSES:
        raise ValueError("manifest pass count is not supported")
    if type(quality.get("scorer_version")) is not int or quality["scorer_version"] != SCORER_VERSION:
        raise ValueError("scorer version is missing or unsupported")
    if type(quality.get("protocol_version")) is not int or quality["protocol_version"] != PROTOCOL_VERSION:
        raise ValueError("protocol version is missing or unsupported")
    if not isinstance(quality.get("evaluator_hash"), str) or not _SHA256.fullmatch(quality["evaluator_hash"]):
        raise ValueError("evaluator identity is missing or invalid")
    tokenizer_identity = quality.get("tokenizer_identity")
    valid_tokenizer_identity = (
        isinstance(tokenizer_identity, str) and _SHA256.fullmatch(tokenizer_identity) is not None
    ) or (
        isinstance(tokenizer_identity, dict) and bool(tokenizer_identity)
        and all(isinstance(name, str) and name.strip() and isinstance(digest, str)
                and _SHA256.fullmatch(digest) for name, digest in tokenizer_identity.items())
    )
    if not valid_tokenizer_identity:
        raise ValueError("tokenizer identity is missing")
    logical_model = quality.get("logical_model")
    if not isinstance(logical_model, str) or not logical_model.strip():
        raise ValueError("logical model identity is missing")
    prompt_counts = quality.get("prompt_counts")
    if (not isinstance(prompt_counts, dict) or set(prompt_counts) != {case.case_id for case in cases}
            or any(type(count) is not int or count < 1 for count in prompt_counts.values())):
        raise ValueError("prompt count coverage is missing or invalid")
    expected_keys = {(case.case_id, pass_number) for case in cases for pass_number in range(1, PASSES + 1)}
    case_by_id = {case.case_id: case for case in cases}
    attempts: dict[tuple[str, int], dict] = {}
    client_ids: set[str] = set()
    service_ids: set[str] = set()
    score_errors = []
    for row in rows:
        case_id, pass_number = row.get("case_id"), row.get("pass_number")
        if not isinstance(case_id, str) or type(pass_number) is not int:
            raise ValueError("attempt identity is invalid")
        key = case_id, pass_number
        if key not in expected_keys:
            raise ValueError("attempt identity is unknown")
        if key in attempts:
            raise ValueError("attempt identity is duplicated")
        attempts[key] = row
        if row.get("run_id") != run_id:
            raise ValueError("attempt run identity does not match its manifest")
        client_id = row.get("client_request_id")
        service_id = row.get("service_request_id", row.get("request_id"))
        if (not isinstance(client_id, str) or not _HEX_ID.fullmatch(client_id)
                or not isinstance(service_id, str) or not _HEX_ID.fullmatch(service_id)):
            raise ValueError("request identity is missing or invalid")
        if row.get("request_id", service_id) != service_id:
            raise ValueError("service request identities do not match")
        if client_id in client_ids or service_id in service_ids:
            raise ValueError("request identity is duplicated")
        client_ids.add(client_id)
        service_ids.add(service_id)
        if row.get("attempted") is not True or row.get("outcome") != "completed":
            score_errors.append("attempt_failed")
            continue
        text = row.get("text")
        if not isinstance(text, str):
            score_errors.append("attempt_text_missing")
            continue
        computed = score_case(case_by_id[case_id], text)
        if row.get("score") != computed:
            score_errors.append("saved_score_mismatch")
        row["_computed_score"] = computed
    if set(attempts) != expected_keys:
        raise ValueError("attempt coverage is incomplete")
    if score_errors:
        raise ValueError("attempts contain failed or inconsistent scores")
    passed_count = sum(row["_computed_score"]["passed"] is True for row in attempts.values())
    return {"run_id": run_id, "case_bytes": case_bytes, "case_hash": case_hash,
            "cases": cases, "manifest": manifest, "quality": quality, "attempts": attempts,
            "passed_count": passed_count, "attempt_count": len(attempts),
            "summary_matches": (type(summary.get("accepted")) is bool
                                and summary["accepted"] is (passed_count == len(attempts)))}


def compare_outputs(baseline_dir: str | Path, candidate_dir: str | Path) -> dict:
    """Compare two complete saved quality runs and recompute every verdict.

    Flow: Baseline and candidate paths received → Check evidence compatibility → Recompute scores → Return acceptance and differences
    """
    result = {"accepted": False, "reasons": [], "transitions": [], "changed_answers": [],
              "baseline": None, "candidate": None}
    try:
        baseline = _run_evidence(baseline_dir)
    except ValueError as error:
        result["reasons"].append(f"baseline_invalid: {error}")
        return result
    try:
        candidate = _run_evidence(candidate_dir)
    except ValueError as error:
        result["reasons"].append(f"candidate_invalid: {error}")
        return result
    result["baseline"] = {"run_id": baseline["run_id"], "passed": baseline["passed_count"],
                          "attempts": baseline["attempt_count"]}
    result["candidate"] = {"run_id": candidate["run_id"], "passed": candidate["passed_count"],
                           "attempts": candidate["attempt_count"]}
    if baseline["case_bytes"] != candidate["case_bytes"]:
        result["reasons"].append("case_corpus_mismatch")
    for field in ("scorer_version", "protocol_version", "evaluator_hash", "tokenizer_identity",
                  "logical_model", "prompt_counts"):
        if baseline["quality"].get(field) != candidate["quality"].get(field):
            result["reasons"].append(f"incompatible_{field}")
    if baseline["passed_count"] != baseline["attempt_count"]:
        result["reasons"].append("baseline_quality_failed")
    if candidate["passed_count"] != candidate["attempt_count"]:
        result["reasons"].append("candidate_quality_failed")
    if not baseline["summary_matches"]:
        result["reasons"].append("baseline_summary_mismatch")
    if not candidate["summary_matches"]:
        result["reasons"].append("candidate_summary_mismatch")
    for key in sorted(baseline["attempts"].keys() & candidate["attempts"].keys()):
        left = baseline["attempts"][key]
        right = candidate["attempts"][key]
        left_passed = left["_computed_score"]["passed"] is True
        right_passed = right["_computed_score"]["passed"] is True
        if left_passed != right_passed:
            result["transitions"].append({"case_id": key[0], "pass_number": key[1],
                                           "from": left_passed, "to": right_passed})
        if left["text"] != right["text"]:
            result["changed_answers"].append({"case_id": key[0], "pass_number": key[1],
                                              "baseline": left["text"], "candidate": right["text"]})
    result["accepted"] = not result["reasons"]
    return result
