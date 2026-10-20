# Idea 3: Automatic cancellation recovery

Date: 2026-10-20.
Status: Three matched benchmark passes and both live engine checks completed.

## Scope

Condition A used Idea 2 source at revision `d296449a02b12c9c78a32423d32d89f1384075be`.
Condition B used the Idea 3 working tree at the same base revision.
The source hashes for condition B are in [the run-order record](../../results/idea-benchmark/idea3/run_order.json).

The tests used Qwen3.5-0.8B, vLLM 0.30.0, Python 3.12.3, and an RTX 4060 Laptop GPU.
Both conditions used the same model revision, runtime packages, service limits, and request cases.
The case hash and schedule hash match across all six suites.

Each suite ran one repeat and two warmups per profile.
The three pass orders were A-B, B-A, and A-B.
The engine and gateway restarted together before every suite.
The engine cache stayed warm between profiles inside each suite.
This order reduces fixed-order bias. It does not remove cache, startup, or temperature effects.

After the six suites, a small recovery change preserved the failed worker state during shutdown.
The telemetry file also received a final line-ending cleanup.
The B hashes in the run-order record identify the measured snapshot.
They differ from the current file hashes because of those later edits.
The normal benchmark did not trigger worker failure.
The final live recovery checks ran after the worker-state change.
Use the benchmark for normal-path comparison and the live checks for final recovery behavior.

Each suite report stores its p10, p50, and p90 values.
The table shows the median of each reported percentile across the three passes.
Throughput shows the median completed-request rate and its observed range.
The overload profile attempted 30 requests in each pass.

## Performance results

| Profile | Condition | Total p10 / p50 / p90 (ms) | First output p10 / p50 / p90 (ms) | Requests/s, median (range) | Completed / failed by pass |
|---|---|---:|---:|---:|---|
| Sequential | A | 232 / 1068 / 6572 | 75 / 81 / 186 | 0.463 (0.460–0.467) | 10/0, 10/0, 10/0 |
| Sequential | B | 235 / 1048 / 6616 | 77 / 82 / 180 | 0.464 (0.460–0.466) | 10/0, 10/0, 10/0 |
| Concurrent | A | 292 / 1458 / 7157 | 80 / 106 / 133 | 0.771 (0.770–0.773) | 10/0, 10/0, 10/0 |
| Concurrent | B | 290 / 1387 / 7110 | 87 / 106 / 134 | 0.772 (0.764–0.788) | 10/0, 10/0, 10/0 |
| Overload | A | 398 / 1483 / 3707 | 84 / 424 / 1969 | 1.869 (1.722–1.920) | 13/17, 14/16, 13/17 |
| Overload | B | 399 / 1588 / 3285 | 89 / 519 / 1783 | 1.567 (1.512–1.798) | 13/17, 14/16, 12/18 |

The normal profiles show similar results across the two conditions.
Their small p50 changes fall within the observed pass ranges.
The overload results vary more between passes.
Condition B had fewer completions in its third overload pass.
Three passes do not identify the cause of this difference.
The normal workload did not create uncertain aborts.
The performance results do not prove a recovery speedup or a causal performance change.

Each run includes request records, hardware samples, a manifest, and a summary.
The GPU temperature samples reached 55 to 57 degrees Celsius during the benchmark runs.
The runs did not control temperature at one fixed starting value.
The reports do not establish statistical significance or output quality.

## Recovery behavior results

The live tests used one actual vLLM engine and one actual SGLang engine at a time.
The test client returned false for the first abort attempt.
The recovery worker then used the real adapter and required matching confirmation.

| Runtime | Live checks | Confirmed recovery attempts | Registration to recovery event | Reservation before / after |
|---|---:|---:|---:|---:|
| vLLM | 3 passed | 1 | 56.7 ms | 524 / 0 tokens |
| SGLang | 3 passed | 1 | 2010.0 ms | 524 / 0 tokens |

Both engines also passed three live-service checks and four token-admission checks.
The combined existing live suite passed seven checks for each engine.
Wrong adapter identity returned HTTP 409 for both runtimes.
Each test observed no change to the engine active-request map.

The exhaustion test declined the initial abort and both configured retries.
The service retained one request slot and 524 tokens after exhaustion.
The readiness check returned HTTP 503 and new generation stayed blocked.
The test then confirmed engine cleanup directly for safe test teardown.
The service stayed blocked because it did not receive that external confirmation.
The service has no endpoint to clear exhausted ownership.
An operator must verify engine state before restarting the gateway.

Raw request records, recovery events, and test output are in [the vLLM evidence folder](../../results/idea-recovery/vllm/live-final-20261020/) and [the SGLang evidence folder](../../results/idea-recovery/sglang/live-final-20261020/).

## Raw benchmark suites

| Pass | Order | Condition A suite | Condition B suite |
|---|---|---|---|
| 1 | A-B | [Report](../../results/idea-benchmark/idea3/0a14e5e940b445369ba00c7b8b638fa2/report.md) | [Report](../../results/idea-benchmark/idea3/e7372fd9f43841b3b7c1c2f5f47c7989/report.md) |
| 2 | B-A | [Report](../../results/idea-benchmark/idea3/67806b181ccc4dec909dbe800407d05c/report.md) | [Report](../../results/idea-benchmark/idea3/963050d11b30440e8adefeda7ad38a27/report.md) |
| 3 | A-B | [Report](../../results/idea-benchmark/idea3/acd8357aaffa432796ca0bbcb2ef98dc/report.md) | [Report](../../results/idea-benchmark/idea3/07e819bead47420ba135617b61b8fdc7/report.md) |

Keep the full JSON records and run manifests beside each report.
