# Idea 12: Prompt-lookup speculative decoding report

Report date: 2026-11-08.

Study: `20261108-exploratory-v7`.
Implementation status: `exploratory performance comparison complete; output equivalence unverified`.
Input validation: `passed`.
Selected candidate: `ngram-k4`.
Screening rank: `True`.

This is a learning experiment. It does not promote a service default.
Quality scores were not measured. Generated token counts show work differences only.

## Fixed comparison scope

The study uses the original BF16 Qwen3.5-0.8B checkpoint and vLLM 0.30.0.
Both conditions use synchronous scheduling and disabled prefix caching.
The candidate uses CPU n-gram prompt lookup with a screened draft length.
Software thermal slowdown and a software power cap are allowed with disclosure.
Hardware thermal slowdown, GPU temperature above 80°C, memory at or above 92%,
offline power, unknown thermal status, and incomplete cleanup block a leg.


**Exploratory scope:** exact token agreement was unverified. Screening, latency, throughput, and profiling results characterize engine behavior only; they do not establish equivalent outputs or a speedup for equivalent work.

## Support and token agreement

| Condition | Status | Draft tokens | Accepted tokens | Rejected draft tokens | Token differences | Idle | Cleanup |
|---|---|---:|---:|---:|---:|---|---|
| baseline | passed | n/a | n/a | n/a | 0 | True | completed |
| ngram-k1 | token_parity_unverified | 2052.0 | 2038.0 | 14.0 | 1 | True | completed |
| ngram-k2 | passed | 2720.0 | 2695.0 | 25.0 | 0 | True | completed |
| ngram-k4 | passed | 3340.0 | 3218.0 | 122.0 | 0 | True | completed |

Support checks use eight fixed probes sequentially and at concurrency eight.
Native counters describe the engine interval. They do not identify individual requests.
Missing counters remain unavailable. They are not reported as zero.

## Draft-length screening

Rejected-proposal coverage: `observed`.
Rejected draft-token totals combine support and screening observations by candidate.

| Candidate | Rejected draft tokens | Known observations | Missing observations | Status |
|---|---:|---:|---:|---|
| ngram-k1 | 27 | 3 | 0 | observed |
| ngram-k2 | 48 | 3 | 0 | observed |
| ngram-k4 | 218 | 3 | 0 | observed |

| Candidate | Copy matched cases | Copy p50 latency (ms) | Ordinary p50 latency (ms) |
|---|---:|---:|---:|
| ngram-k1 | 8 | 1554.10 | 1543.17 |
| ngram-k2 | 8 | 1074.24 | 1077.35 |
| ngram-k4 | 8 | 682.72 | 700.11 |

Selection reason: exploratory ranking by matched-work copy latency; output token equivalence is unverified.
Only candidates allowed by the frozen parity policy and with observed rejection enter selection.

## Paired performance

Candidate-minus-baseline changes use the same direction when B ran first.
The reversed second pair ran B before A.

| Pair | Cell | Run order | A p50 (ms) | B p50 (ms) | B−A p50 (ms) | Matched cases | Δ generated tokens | Δ requests/s | Δ output tokens/s | Candidate acceptance |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A/A | copy-sequential | A → A | 2475.63 | 2456.12 | -19.51 | 16 | n/a | n/a | n/a | n/a |
| A/A | ordinary-sequential | A → A | 2474.13 | 2427.59 | -46.53 | 16 | n/a | n/a | n/a | n/a |
| A/A | copy-concurrent | A → A | 3354.97 | 3392.50 | 37.53 | 32 | n/a | n/a | n/a | n/a |
| A/A | ordinary-concurrent | A → A | 3375.81 | 3364.63 | -11.18 | 32 | n/a | n/a | n/a | n/a |
| 1 | copy-sequential | A → B | 2464.79 | 687.59 | -1777.20 | 16 (Δ -1777.20 ms) | 0 | 1.04 | 266.17 | 1.00 |
| 1 | ordinary-sequential | A → B | 2445.88 | 694.88 | -1751.00 | 16 (Δ -1751.00 ms) | 0 | 0.96 | 245.40 | 0.97 |
| 1 | copy-concurrent | A → B | 3372.68 | 1393.15 | -1979.53 | 32 (Δ -1979.53 ms) | 0 | 3.32 | 848.94 | 1.00 |
| 1 | ordinary-concurrent | A → B | 3349.45 | 1418.14 | -1931.31 | 32 (Δ -1931.31 ms) | 0 | 2.83 | 724.26 | 0.99 |
| 2 | copy-sequential | B → A | 2441.12 | 693.23 | -1747.90 | 16 (Δ -1747.90 ms) | 0 | 1.03 | 264.63 | 1.00 |
| 2 | ordinary-sequential | B → A | 2423.30 | 690.35 | -1732.95 | 16 (Δ -1732.95 ms) | 0 | 0.98 | 250.31 | 0.97 |
| 2 | copy-concurrent | B → A | 3359.07 | 1391.57 | -1967.50 | 32 (Δ -1967.50 ms) | 0 | 3.31 | 846.67 | 1.00 |
| 2 | ordinary-concurrent | B → A | 3364.46 | 1387.51 | -1976.96 | 32 (Δ -1976.96 ms) | 0 | 2.93 | 749.92 | 0.99 |
| 3 | copy-sequential | A → B | 2439.88 | 693.27 | -1746.61 | 16 (Δ -1746.61 ms) | 0 | 1.04 | 265.02 | 1.00 |
| 3 | ordinary-sequential | A → B | 2429.92 | 687.08 | -1742.83 | 16 (Δ -1742.83 ms) | 0 | 0.98 | 250.44 | 0.97 |
| 3 | copy-concurrent | A → B | 3390.42 | 1389.65 | -2000.78 | 32 (Δ -2000.78 ms) | 0 | 3.36 | 859.22 | 1.00 |
| 3 | ordinary-concurrent | A → B | 3338.45 | 1418.32 | -1920.14 | 32 (Δ -1920.14 ms) | 0 | 2.82 | 722.99 | 0.99 |

Comparison status: `completed`.
Missing legs: `none`.
Generated-work differences and equal-work subsets are recorded in `comparison.json`.
Each pair, the A/A control, and all-work values remain visible in raw artifacts.

| Cell | A/B latency p50 changes (ms) | Median (ms) | Range (ms) | Δ requests/s median | Δ output tokens/s median |
|---|---|---:|---:|---:|---:|
| copy-sequential | [-1777.2019630010618, -1747.8955770002358, -1746.6138599993428] | -1747.90 | [-1777.2019630010618, -1746.6138599993428] | 1.04 | 265.02 |
| ordinary-sequential | [-1751.0027560019807, -1732.9500160012685, -1742.833160000373] | -1742.83 | [-1751.0027560019807, -1732.9500160012685] | 0.98 | 250.31 |
| copy-concurrent | [-1979.5255010012625, -1967.4976610003796, -2000.7762079985696] | -1979.53 | [-2000.7762079985696, -1967.4976610003796] | 3.32 | 848.94 |
| ordinary-concurrent | [-1931.308105999051, -1976.9552769994334, -1920.1354599990736] | -1931.31 | [-1976.9552769994334, -1920.1354599990736] | 2.83 | 724.26 |

## Hardware, power, and cache observations

| Cell | Baseline max °C | Candidate max °C | Baseline peak MiB | Candidate peak MiB | Software thermal samples | Software power-cap samples |
|---|---:|---:|---:|---:|---:|---:|
| 1 copy-sequential | 69.00 | 65.00 | 5785 | 5783 | 0 / 0 | 0 / 0 |
| 1 ordinary-sequential | 67.00 | 66.00 | 5785 | 5783 | 0 / 0 | 0 / 0 |
| 1 copy-concurrent | 73.00 | 71.00 | 5881 | 5941 | 0 / 0 | 0 / 0 |
| 1 ordinary-concurrent | 69.00 | 72.00 | 5881 | 5941 | 0 / 0 | 0 / 0 |
| 2 copy-sequential | 66.00 | 65.00 | 5785 | 5783 | 0 / 0 | 0 / 0 |
| 2 ordinary-sequential | 69.00 | 64.00 | 5785 | 5783 | 0 / 0 | 0 / 0 |
| 2 copy-concurrent | 73.00 | 70.00 | 5881 | 5939 | 0 / 0 | 0 / 0 |
| 2 ordinary-concurrent | 74.00 | 72.00 | 5881 | 5939 | 0 / 0 | 0 / 0 |
| 3 copy-sequential | 67.00 | 64.00 | 5785 | 5783 | 0 / 0 | 0 / 0 |
| 3 ordinary-sequential | 71.00 | 68.00 | 5785 | 5783 | 0 / 0 | 0 / 0 |
| 3 copy-concurrent | 74.00 | 71.00 | 5883 | 5939 | 0 / 0 | 0 / 0 |
| 3 ordinary-concurrent | 75.00 | 72.00 | 5883 | 5939 | 0 / 0 | 0 / 0 |

Startup metrics, service logs, power samples, cache paths, and process cleanup records remain in the study artifacts.
Cache capacity or recurrent-state size is reported only when the pinned engine exposes a native value.

## Profiling diagnostics

Nsight Systems status: `partial-or-unavailable`.
- baseline / copy: `unavailable`. RuntimeError: GPU temp_c is unavailable
- baseline / ordinary: `unavailable`. safety sample failed: GPU temp_c is unavailable
- ngram-k4 / copy: `unavailable`. profile service cleanup failed
- ngram-k4 / ordinary: `unavailable`. RuntimeError: a managed service process exited during startup

The K4 ordinary capture failed after a recovery command ran while that profile remained active.
Treat that capture as operator-interrupted, not as evidence of a model failure.
The other failures came from missing temperature telemetry or process-group cleanup validation.
Profiler timings are separate diagnostics. They do not enter paired performance results.

## Validation and limitations

Frozen input check: `passed`.
The study checks throughput, request latency, native token agreement, and draft acceptance.
It does not score semantic answer quality or claim a production speedup.
A single local GPU and one model limit generalization.

Study manifest: [`study.json`](../phase2/artifacts/idea-12-prompt-lookup-20261108-exploratory-v7/study.json).
Raw artifacts: [`idea-12-prompt-lookup-20261108-exploratory-v7`](../phase2/artifacts/idea-12-prompt-lookup-20261108-exploratory-v7/).

## Cross-run parity context

The exploratory policy was frozen because the user prioritized inference learning over answer quality.
The policy permits screening and measurement only when token parity is the sole support failure.
The standard recipe keeps strict token parity as its default.
The v7 [scope decision](../phase2/artifacts/idea-12-prompt-lookup-20261108-exploratory-v7/scope-decision.md) and [vLLM backport](../phase2/artifacts/idea-12-prompt-lookup-20261108-exploratory-v7/engine-patch.md) record this study's limits and runtime provenance.

In v7, K2 and K4 matched the baseline, while K1 diverged on `support-04` at token position 0.
In the earlier [v6 K4 attempt](../phase2/artifacts/idea-12-prompt-lookup-20261108-v030-patch56531-v6/support/attempt-support-ngram-k4-76f74029f9/support.json), K4 differed at that same probe and position.
This run-to-run variation leaves K4 parity unverified overall.

Two profiling attempts produced raw traces, but all four captures remain marked unavailable.
The [baseline ordinary trace](../phase2/artifacts/idea-12-prompt-lookup-20261108-exploratory-v7/diagnostics/attempt-profile-baseline-ordinary-f82391ed58/idea12-request.1.nsys-rep) and [K4 copy trace](../phase2/artifacts/idea-12-prompt-lookup-20261108-exploratory-v7/diagnostics/attempt-profile-ngram-k4-copy-8ddd921128/idea12-request.1.nsys-rep) failed safety or cleanup validation.
Do not use those traces for accepted component-timing claims.
