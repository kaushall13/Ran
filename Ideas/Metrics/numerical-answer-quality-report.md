# Idea 1 report: Numerical answer quality checks

Report date: 2026-11-02.

GPU means graphics processing unit.
HTTP means Hypertext Transfer Protocol.
ID means identifier.
JSONL stores one JSON object on each line.

## Method

The evaluator checked twelve fixed cases with three serial repetitions.
It sent collected requests through the existing gateway with streaming disabled.
The selected service used vLLM 0.30.0 and Qwen3.5-0.8B.
The model used the selected bfloat16 configuration and a 4096-token context limit.
The case file used the local Qwen chat template with thinking disabled.
The scorer required exact text or one finite decimal literal.
The suite accepted a run only when all 36 attempts passed and the service ended idle.

## Prompt-format correction

The first collection used plain completion prompts.
It completed 36 attempts and passed 0.
Most answers contained reasoning or did not match the strict answer format.
Inspection showed that the selected Qwen model required its chat template.
The fixtures now store complete chat-template-formatted prompts.
The references and tolerances did not change.
The changed case hash required a new baseline.

The first run remains at `results/quality/quality-3d5986ae49a648ea96ce8613a6d8f09f/`.
It is not comparable to the revised case suite.
Its case hash is `470097448dc17db6f6e2ee467a522978af836377629e6bf0c0beb76c30249ba5`.

## Revised baseline

The revised run completed all 36 attempts and all final service checks.
It passed 27 attempts and failed 9.
Its run ID is `7b0f9d9ee40e4c3ba2d74cf1dc432b86`.
Its artifacts are at `results/quality/quality-7b0f9d9ee40e4c3ba2d74cf1dc432b86/`.
Its case hash is `0dea354d6f10d28d51a4956fbaad1dea5783983e3f02ffb3ed4e4118e0b0ab27`.

| Group | Cases | Attempts | Passed | Failed |
|---|---:|---:|---:|---:|
| `short_exact` | 4 | 12 | 12 | 0 |
| `short_numeric` | 4 | 12 | 9 | 3 |
| `long_context` | 4 | 12 | 6 | 6 |
| **Total** | **12** | **36** | **27** | **9** |

The same three numeric cases failed on all three repetitions.

| Case | Expected | Answer on each pass | Absolute error |
|---|---:|---:|---:|
| `numeric-add` | 95 | 195 | 100 |
| `long-update` | 27 | 10 | 17 |
| `long-sum` | 37 | 15 | 22 |

All three cases used zero tolerance.
Do not change their references or tolerances to pass the gate.

## Long-context token counts

The runner counted each prompt with the selected engine tokenizer before generation.

| Case | Native prompt tokens | Required range |
|---|---:|---:|
| `long-start` | 2334 | 2048–3584 |
| `long-end` | 2335 | 2048–3584 |
| `long-update` | 2370 | 2048–3584 |
| `long-sum` | 2345 | 2048–3584 |

All long prompts fit within the selected 4096-token context.

## Service checks

The gateway completed all 36 requests without a transport failure.
The final readiness check passed.
The gateway reported zero active requests, waiters, reserved tokens, and pending recovery.
The engine reported zero active requests.
The adapter instance ID remained `ff058d6629de4efaab74131e34e776b8` throughout collection.
Both services stopped after evidence collection.

## Decision

The collector, scorer, artifacts, comparison command, and focused tests are implemented.
The focused suite passed 63 tests.
The live acceptance gate failed because 9 of 36 answers were incorrect.
Keep this idea incomplete until a valid baseline passes all 36 attempts.
Do not start Idea 2 before that gate passes.

## Limits

The suite measures only twelve fixed cases.
It does not measure general reasoning, safety, factuality, or broad language quality.
Three repetitions do not establish statistical confidence.
The baseline manifest reports a dirty source tree and records source and evaluator hashes.
Model headers do not verify every model weight file.
The run makes no latency, throughput, or performance claim.

Run IDs: `3d5986ae49a648ea96ce8613a6d8f09f` (initial prompt format), `7b0f9d9ee40e4c3ba2d74cf1dc432b86` (revised suite).
