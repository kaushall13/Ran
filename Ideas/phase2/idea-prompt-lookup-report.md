# Idea 12: Prompt-lookup speculative decoding report

Report date: 2026-11-05.

Implementation status: **implemented; support unverified**.

Study: [`20261105-local-v4`](../phase2/artifacts/idea-12-prompt-lookup-20261105-local-v4/study.json).
Frozen source and input validation passed. The report uses the final v4 support attempts; earlier development attempts remain available in the artifact directory.

This was a learning experiment on the original BF16 Qwen3.5-0.8B checkpoint and vLLM 0.30.0. Both conditions used synchronous scheduling and disabled prefix caching. Software thermal slowdown and software power-cap signals were allowed with disclosure. No semantic answer-quality evaluation was performed.

## Result

The baseline passed. CPU n-gram prompt lookup ran for draft lengths 1, 2, and 4, and native counters recorded both accepted and rejected proposals. **All three candidates failed the exact generated-token agreement gate.** The candidates therefore did not qualify for screening or performance measurement.

| Condition | Support result | Draft tokens | Accepted | Rejected | Acceptance | Token agreement |
|---|---|---:|---:|---:|---:|---|
| Baseline | Passed | n/a | n/a | n/a | n/a | Stable across repeats |
| CPU n-gram, K=1 | Token parity unverified | 2,050 | 2,009 | 41 | 98.00% | Failed at concurrency 8 |
| CPU n-gram, K=2 | Token parity unverified | 2,744 | 2,680 | 64 | 97.67% | Failed at concurrency 8 |
| CPU n-gram, K=4 | Token parity unverified | 3,528 | 3,138 | 390 | 88.95% | Failed sequentially and at concurrency 8 |

These are native support-interval counters, not per-request performance measurements. Acceptance describes the fraction of proposed tokens accepted by the verifier; it does not establish output parity or a speedup.

## Token-agreement evidence

The stable baseline repeated the fixed probes consistently. For K=1 and K=2, sequential candidate runs and their sequential repeats matched the baseline, but `support-04` differed at concurrency 8 from the first generated token: baseline token ID `814`, candidate token ID `35944`. For K=4, the same token-ID mismatch occurred both sequentially and at concurrency 8. Repeated candidate outputs were internally stable, but remained different from the baseline. The study did not determine the cause; it records the mismatch as `token_parity_unverified` rather than treating self-consistency as parity.

Raw token sequences, text, usage, repeat probes, and first-difference records are in each [`support.json`](../phase2/artifacts/idea-12-prompt-lookup-20261105-local-v4/support/). The engine logs and process records are retained alongside them.

## Startup resource observations

These are engine startup allocations, not measured request performance. Prompt lookup reduced the exposed KV-cache token capacity and increased CUDA graph pool allocation as draft length grew.

| Condition | KV-cache capacity (tokens) | CUDA graph pool (GiB, actual) |
|---|---:|---:|
| Baseline | 213,736 | 0.03 |
| K=1 | 167,936 | 0.04 |
| K=2 | 137,336 | 0.06 |
| K=4 | 98,125 | 0.09 |

vLLM also warned that the fixed 2,048-token scheduling budget may limit speculative scheduling. It was retained as a fixed control, so its effect was not isolated. The baseline and candidates all reported prefix caching disabled and Mamba cache mode `none`.

## Host and cleanup evidence

| Condition | Maximum temperature | Peak GPU memory fraction | Hardware thermal slowdown (true / samples) | Software slowdown and power-cap flags (both true / samples) | External power |
|---|---:|---:|---:|---:|---|
| Baseline | 70°C | 71.7% | 0 / 197 | 138 / 197 | Online |
| K=1 | 70°C | 71.9% | 0 / 126 | 69 / 126 | Online |
| K=2 | 69°C | 71.9% | 0 / 122 | 59 / 122 | Online |
| K=4 | 69°C | 72.8% | 0 / 297 | 152 / 297 | Online |

All latest support attempts finished cleanup and returned the service to idle. Software slowdown and power-cap signals are disclosed because they appeared during support; hardware thermal slowdown was not observed. A separate earlier K=4 attempt with an incomplete temperature sample is retained, and the candidate was retried successfully through host checks before its token-parity gate failed.

## Measurements not collected

Draft-length screening, the A/A control, all three A/B pairs, and Nsight diagnostics were not run because no candidate passed exact token agreement. There is no latency, throughput, or speedup result, and no candidate was selected. These gates remain in force for any follow-up.

The next useful learning step is to investigate the `support-04` divergence across sequential and concurrent execution, including hybrid recurrent-state handling, then rerun the support gate in a new study. Do not compare performance until a candidate passes token agreement.

## Artifact and report notes

The v4 study is the authoritative final support run. Earlier retained studies document collector development: the initial run stopped on an input-size limit, the next hit a report-serialization error, and v3 exposed the initial K=1 parity failure. They were not used to compute this report.

The built-in report helper currently selects the first historical support attempt for each condition and cannot handle the earlier K=4 attempt whose `idle` field is null. To preserve frozen source hashes and attempt evidence, this report was assembled from the latest eligible raw support attempts. The report-helper issue is recorded for a future maintenance change; no study source was changed after v4 was initialized.

The artifact directory contains the frozen recipe, source hashes, support attempts, power and GPU samples, logs, token vectors, cache records, and empty screening/performance/diagnostic stages:
[`idea-12-prompt-lookup-20261105-local-v4`](../phase2/artifacts/idea-12-prompt-lookup-20261105-local-v4/).
