# Idea 6. Sequence and token capacity tuning report

Status: Complete.
Measurement date: 2026-11-03.

GPU means graphics processing unit.
KV means key-value.
A/A compares identical settings under two labels.
A/B compares a reference setting with one treatment.

Flow: Verify support → Validate the collector → Screen sequence capacity → Confirm S8 → Screen token budgets → Confirm T-full → Observe regression

## Result

Eight engine sequences and eight gateway slots improved capacity throughput in all three confirmation pairs.
The median improvement over two sequences was 148.07%.
Median p90 total latency fell 62.27%.

A 32,768-token reservation budget improved throughput over 6,144 tokens in all three pairs.
The median improvement was 89.78% at fixed S8 capacity.
Median p90 total latency fell 32.00%.

The final experimental setting is S8 with a 32,768-token reservation budget.
This experiment did not change the default service configuration.

The machine-readable study summary is [study.json](../phase2/artifacts/idea-6-capacity-20261103/study.json).

## Fixed controls

| Control | Value |
|---|---|
| Model | Qwen3.5-0.8B |
| Engine | vLLM 0.30.0 |
| Execution | Compiled, `enforce_eager: false` |
| Precision | bfloat16 |
| Context | 4,096 tokens |
| GPU memory fraction | 0.85 |
| Native iteration budget | 2,048 tokens |
| Chunked prefill | Enabled |
| Clients | Eight closed-loop clients |
| Work | Forty measured requests, four per case |
| Warmup | Two requests outside measured work |
| Queue and intake | Eight waiters and sixteen intake permits |
| Request limits | 30-second queue wait and 60-second total budget |
| Safety limits | 80°C and 92% GPU memory |

The pinned vLLM configuration resolved a 2,048-token iteration budget for S2, S4, and S8.
Read [the saved scheduler evidence](../phase2/artifacts/idea-6-capacity-20261103/support/scheduler.json).

## Support checks

All sequence points started without rescue changes.
Each point used a separate compiler cache.
All points retained the inductor backend and `FULL_AND_PIECEWISE` graph mode.

| Point | Cold readiness s | Derived graph sizes | Actual graph pool GiB | KV tokens | Peak GPU MiB | Peak °C |
|---|---:|---|---:|---:|---:|---:|
| S2 | 159.23 | 1, 2, 4 | 0.02 | 169,691 | 5,705 | 67 |
| S4 | 151.87 | 1, 2, 4, 8 | 0.03 | 168,228 | 5,701 | 68 |
| S8 | 146.80 | 1, 2, 4, 8, 16 | 0.03 | 167,936 | 5,725 | 69 |

Higher sequence capacity expanded the derived graph capture set.
Reported KV capacity fell by 1,755 tokens from S2 to S8.
KV-token capacity does not include every hybrid linear-state cost.

Read the [S2](../phase2/artifacts/idea-6-capacity-20261103/support/S2/startup.json), [S4](../phase2/artifacts/idea-6-capacity-20261103/support/S4/startup.json), and [S8](../phase2/artifacts/idea-6-capacity-20261103/support/S8/startup.json) evidence.

## Collector control

The capacity A/A campaign passed every raw-evidence check.
Both legs completed forty requests with fresh engine and gateway identities.

| A throughput | B throughput | Change | A output tokens | B output tokens | Peak GPU change |
|---:|---:|---:|---:|---:|---:|
| 185.10 | 191.15 | +3.26% | 3,294 | 3,327 | +0.31% |

The A/A throughput difference provides short-run noise context.
The one-percent output-count difference also changed measured work.

Read the [A/A comparison](../phase2/artifacts/controlled-comparison-430fa4b060274866b35d365c58371833/comparison.json).

## Sequence screening

The reservation budget stayed at 32,768 tokens for every sequence point.
Every point completed all forty requests with known usage and prompt parity.

| Point | Output tokens/s | Requests/s | Output tokens | Total p50 ms | Total p90 ms | Queue p50 ms | Peak GPU MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| S2 | 193.13 | 2.335 | 3,309 | 1,061.58 | 8,325.27 | 479.91 | 5,837 |
| S4 | 313.58 | 3.799 | 3,302 | 953.59 | 4,630.50 | 352.89 | 5,827 |
| S8 | 416.28 | 4.950 | 3,364 | 878.51 | 3,569.29 | 0.00 | 5,907 |

S8 was the strongest screening point.
Screening results did not enter confirmation arithmetic.

Read the [sequence screening artifacts](../phase2/artifacts/idea-6-capacity-20261103/screening/sequences/).

## Sequence confirmation

The campaign changed only `engine.max_num_seqs` and `admission.max_in_flight` from 2 to 8.
Every pair passed identity, settings, workload, hardware, and raw-coverage checks.

| Pair | S2 tokens/s | S8 tokens/s | Change | Output tokens A/B | Total p90 ms A/B | Peak GPU MiB A/B |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 172.23 | 427.25 | +148.07% | 3,326 / 3,311 | 9,176.27 / 3,341.38 | 5,837 / 5,853 |
| 2 | 173.06 | 423.95 | +144.98% | 3,293 / 3,333 | 8,956.72 / 3,400.85 | 5,837 / 5,857 |
| 3 | 166.17 | 426.21 | +156.49% | 3,264 / 3,364 | 9,350.06 / 3,527.85 | 5,837 / 5,877 |

| Median comparison | Change |
|---|---:|
| Output throughput | +148.07% |
| Request throughput | +148.87% |
| Total p50 latency | -32.60% |
| Total p90 latency | -62.27% |
| First-output p50 latency | -88.78% |
| Queue-wait p50 latency | -100.00% |
| Peak GPU memory | +0.34% |
| Upstream p50 latency | +34.35% |

S2 sampled two active calls and six queued calls in every pair.
S8 sampled eight active calls and no queued calls.
Individual upstream calls became slower because S8 admitted more simultaneous work.
Removed gateway queueing produced the larger end-to-end improvement.

Read the [sequence comparison](../phase2/artifacts/controlled-comparison-959e36d41aa54383b828f68553cd651a/comparison.json).

## Token-budget screening

The sequence and gateway slot limits stayed fixed at eight.
Native prompt counts placed every case below the 4,096-token context limit.

| Point | Budget | Output tokens/s | Total p90 ms | Max active | Max queued | Head-blocked samples | Peak reservation |
|---|---:|---:|---:|---:|---:|---:|---:|
| T-low | 4,096 | 175.94 | 9,670.82 | 3 | 7 | 16 / 20 | 4,096 |
| T-current | 6,144 | 218.53 | 4,440.85 | 5 | 6 | 12 / 17 | 6,109 |
| T-full | 32,768 | 413.23 | 3,569.88 | 8 | 0 | 0 / 10 | 15,661 |

The sampled head-blocking evidence shows that T-low and T-current constrained admission.
T-full removed sampled token head blocking and gateway queueing.

Read the [token screening artifacts](../phase2/artifacts/idea-6-capacity-20261103/screening/tokens/).

## Token-budget confirmation

The campaign changed only `admission.max_tokens_in_flight` from 6,144 to 32,768.
Every pair passed identity, settings, workload, hardware, and raw-coverage checks.

| Pair | T-current tokens/s | T-full tokens/s | Change | Output tokens A/B | Total p90 ms A/B | Peak GPU MiB A/B |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 214.17 | 425.51 | +98.67% | 3,348 / 3,364 | 8,051.33 / 3,558.99 | 5,877 / 5,907 |
| 2 | 229.67 | 435.87 | +89.78% | 3,364 / 3,364 | 5,081.73 / 3,455.66 | 5,907 / 5,907 |
| 3 | 233.44 | 427.48 | +83.12% | 3,364 / 3,364 | 5,008.17 / 3,481.96 | 5,905 / 5,875 |

| Median comparison | Change |
|---|---:|
| Output throughput | +89.78% |
| Request throughput | +89.78% |
| Total p50 latency | -13.67% |
| Total p90 latency | -32.00% |
| First-output p50 latency | -74.67% |
| Queue-wait p50 latency | -100.00% |
| Peak GPU memory | 0.00% |
| Upstream p50 latency | +9.18% |

T-current sampled token head blocking in 34 of 49 samples across confirmation.
T-full sampled no token head blocking in 29 samples.
T-full also sampled eight active calls and no queued calls in every pair.

Read the [token comparison](../phase2/artifacts/controlled-comparison-09bd4006894943e48d7221ef957d4eec/comparison.json).

## Final-setting per-case evidence

These values combine the three T-full confirmation legs.
Each case has twelve observations.
Timing values use milliseconds.

| Case | Total p50/p90 | First output p50/p90 | Queue p50/p90 | Upstream p50/p90 | Output tokens |
|---|---|---|---|---|---:|
| arithmetic | 200.02 / 448.42 | 108.34 / 121.63 | 0 / 0 | 189.93 / 430.18 | 96 |
| fact-extraction | 282.76 / 543.21 | 84.37 / 225.39 | 0 / 0 | 276.25 / 521.41 | 144 |
| structured-extraction | 602.05 / 925.67 | 82.56 / 225.22 | 0 / 0 | 593.84 / 900.15 | 444 |
| unicode | 779.54 / 1,127.15 | 81.81 / 225.10 | 0 / 0 | 772.12 / 1,100.96 | 576 |
| long-prefill-short-answer | 516.28 / 892.80 | 95.96 / 413.59 | 0 / 0 | 502.07 / 848.70 | 384 |
| long-prefill-long-decode | 3,558.99 / 4,184.33 | 95.57 / 413.43 | 0 / 0 | 3,539.88 / 4,146.31 | 3,072 |
| short-prefill-long-decode | 3,485.49 / 4,148.46 | 83.71 / 404.41 | 0 / 0 | 3,478.68 / 4,123.94 | 3,072 |
| shared-prefix-a | 883.63 / 1,437.97 | 85.16 / 336.62 | 0 / 0 | 872.04 / 1,418.10 | 768 |
| shared-prefix-b | 919.59 / 1,118.30 | 81.58 / 159.98 | 0 / 0 | 909.59 / 1,108.30 | 768 |
| unique-prefix-control | 981.42 / 1,136.65 | 83.56 / 148.77 | 0 / 0 | 968.81 / 1,125.70 | 768 |

## Regression observation

The unchanged historical suite completed at S8 with the T-full budget.
This observation does not compare against an older default run.

| Profile | Completed / measured | Token usage known | Prompt mismatches | Output tokens/s | Stop reason |
|---|---:|---:|---:|---:|---|
| Sequential | 10 / 10 | 10 / 10 | 0 | 94.35 | None |
| Concurrent | 10 / 10 | 10 / 10 | 0 | 165.83 | None |
| Overload | 30 / 30 | 30 / 30 | 0 | 349.12 | None |

Read the [regression suite](../phase2/artifacts/idea-6-capacity-20261103/regression/6dde10c7717440fe8d6cf0d76802547e/suite.json).

## Safety and engine state

Twenty valid capacity runs recorded complete raw evidence.
The vLLM preemption counter changed by zero in every valid capacity run.
Across 488 GPU samples, peak temperature was 72°C and peak memory was 5,907 MiB.
No saved hardware sample reported thermal throttling.
All required power samples reported online power.
Final cleanup left zero measured GPU memory and no compute process.

The standalone screening and A/A suites use schema version 1. They contain per-run GPU samples and first/final admission power samples, but no separate `conditions_before` and `conditions_after` fields. The validator checked those saved samples and online power observations. New capacity suites use schema version 2 and require explicit hardware snapshots at both run boundaries. The three paired campaign manifests already retained their own before/after hardware observations.

An independent audit added SHA256 hashes for the existing recipe, suite, engine, service, and launch snapshots in all three completed campaigns. The raw measurements were unchanged. Each campaign was re-compared from its saved evidence and remained valid.

## Excluded attempts

One S8 screening host connected to a stale S4 instance after an interrupted stop signal.
The effective-settings check exposed four sequences and rejected S8 attribution.
The stale owned process groups were identified, stopped, and verified idle.

One sequence campaign failed before measurement because a temporary tool nested `asyncio.run`.
The owned processes stopped in its cleanup path.
A fresh campaign replaced that attempt.

These attempts did not enter screening or confirmation arithmetic.

## Limitations

The workload uses ordered closed-loop requests with warm model and prefix caches.
It does not represent every production arrival pattern.
Forty requests per leg do not support strong tail-latency claims.
Three pairs provide exploratory evidence, not statistical significance.

Output counts changed by up to 3.06% in the sequence comparison.
All throughput values use actual reported output tokens.
Client first output does not equal exact engine first-token latency.
Sampled active calls do not prove exact GPU batch size.
Sampled head blocking does not measure exact blocked duration.

The startup logs did not expose a separate linear-state allocation value.
The scheduler value came from the pinned vLLM configuration resolver.
The running service command and graph logs provided the other effective setting evidence.

Answer quality remained observational.
This experiment did not rerun numerical-answer remediation.
