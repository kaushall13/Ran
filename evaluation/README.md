# Numerical answer quality checks

GPU means graphics processing unit.
HTTP means Hypertext Transfer Protocol.
JSON means JavaScript Object Notation.
JSONL stores one JSON object on each line.

Flow: Check fixed cases → Collect serial answers → Score each answer → Save evidence → Compare runs

## Purpose

Use this suite to check twelve fixed exact and numerical answers.
The suite checks a selected model before an optimization experiment.
It measures only these prompts and answer rules.

## Run a baseline

Start the selected engine and gateway with the existing service commands.
Do not run another workload while the suite collects answers.
Run the collector from the repository root:

```bash
.venv/bin/python -m evaluation.run_quality run \
  --service-config configs/service.yaml \
  --cases evaluation/cases.jsonl \
  --label baseline \
  --engine-python .venv/bin/python
```

The runner uses the existing gateway and selected engine.
It does not start or stop either service.
It checks readiness and idle state before collection.
It counts every prompt with the selected engine tokenizer.
It sends three serial passes with `stream=false`.
It stores one unique run directory below `results/quality/`.

The fixtures contain complete prompts rendered with the local Qwen chat template.
They request answer-only output and disable thinking in that template.
Keep the tokenizer identity and case file unchanged when comparing runs.
Edit a prompt or reference only when a new baseline is required.

## Compare saved runs

Run the offline comparison after a candidate run:

```bash
.venv/bin/python -m evaluation.run_quality compare \
  --baseline /absolute/path/to/baseline-run \
  --candidate /absolute/path/to/candidate-run
```

The comparison does not contact a service or change either run directory.
It checks suite, scorer, protocol, evaluator, tokenizer, model, and prompt-count compatibility.
It requires complete attempts and recomputes scores from the saved raw answers.
It reports every answer change and pass-to-fail or fail-to-pass transition.

## Acceptance

Accept a run only when all 36 answers pass and the final service check is idle.
Each case must pass on each of its three repetitions.
Keep completed incorrect answers in the results.
Keep unattempted answers explicit when collection stops early.
Do not weaken a tolerance or remove a case to make a run pass.

Exact scoring strips outer whitespace and compares case-sensitive text.
Numeric scoring accepts one complete finite decimal literal.
It uses the fixed absolute and relative tolerances in the case file.
It rejects units, explanations, fractions, multiple values, and non-finite values.

Each run stores `cases.jsonl`, `outputs.jsonl`, `manifest.json`, `summary.json`, and `report.md`.
The manifest records source, evaluator, tokenizer, model, and service identity.
The output file preserves raw answers and per-attempt scores.
The manifest can mark collection complete even when answer acceptance fails.

Use `--output-root /path/to/study/quality` when another experiment owns the artifacts.
The runner creates a unique quality run directly below that directory.
Without this option, it keeps the existing `results/quality/` location.

Exit code 0 means accepted evidence.
Exit code 1 means quality rejection, incomplete evidence, or incompatible runs.
Exit code 2 means invalid command arguments or input files.

## Limits

Twelve cases do not measure general reasoning, factuality, safety, or broad language quality.
Three repetitions do not establish statistical confidence.
The suite makes no latency, throughput, or performance claim.
Matching model headers do not verify every model weight file.
Read the [Idea 1 report](../Ideas/Metrics/numerical-answer-quality-report.md) for the first live results.
