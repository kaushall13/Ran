# Idea 7. Chunked-prefill budget tuning

Status: Four-budget screening and one A/A control completed. One of three confirmation pairs completed. Remaining live work is blocked by unavailable host telemetry.
Study: [Idea 7 artifacts](../phase2/artifacts/idea-7-prefill-20261104/study.json).
Confirmation campaign: [saved manifest](../phase2/artifacts/controlled-comparison-56c8574f38a742aaadc3605f57218067/manifest.json).

GPU means graphics processing unit. The p50 and p90 values are the 50th and 90th percentiles. An A/A control compares identical settings under two labels.

## Method

The study changed only the engine's maximum tokens per iteration. It kept eight sequences, a 4,096-token context, and a 32,768-token reservation budget.
It used a fixed 10-request-per-second arrival cadence for screening.
Each budget used a fresh engine. All five workload waves completed, and each run passed the overlap check.

The study used an 85°C temperature ceiling. It required online power, known GPU temperature and memory readings, and inactive hardware thermal slowdown.
The scoped protocol recorded software thermal slowdown and software power-cap events without treating them as hardware thermal slowdown.

## Screening results

| Iteration budget | Long-prompt first-output p50 | Decode chunk-gap p50 | Active-wave output rate | Suite-wall output rate | GPU temperature |
|---:|---:|---:|---:|---:|---:|
| 512 tokens | 673.33 ms | 59.67 ms | 359.68 tokens/s | 296.46 tokens/s | 53°C to 58°C |
| 1,024 tokens | 401.09 ms | 53.40 ms | 388.43 tokens/s | 315.57 tokens/s | 49°C to 55°C |
| 2,048 tokens | 344.03 ms | 101.48 ms | 386.42 tokens/s | 316.56 tokens/s | 51°C to 57°C |
| 4,096 tokens | 299.16 ms | 167.90 ms | 383.42 tokens/s | 315.63 tokens/s | 54°C to 59°C |

All screening aggregates recorded zero prefix-cache hit tokens and zero preemptions.
They recorded zero hardware thermal slowdown samples.
They recorded software thermal slowdown and software power-cap indicators in every GPU sample.
Treat the software indicators as a limit on how strongly these observations generalize.

The 1,024-token setting matched the other larger budgets' throughput in screening. It also produced a lower decode-gap p50 than 2,048 or 4,096 tokens.
Its long-prompt first-output p50 was 57 ms slower than the 2,048-token reference.
This makes 1,024 tokens the provisional confirmation candidate.

## Controls and confirmation

The one-pair B2048 A/A control passed validation.
Its two runs differed by 2.94% in active-wave throughput and 6.71% in decode-gap p50.
One pair gives only a limited view of normal variation.

| Confirmation pair 1 metric | B2048 reference | B1024 candidate | Change |
|---|---:|---:|---:|
| Active-wave output rate | 391.05 tokens/s | 372.97 tokens/s | -4.62% |
| Long-prompt first-output p50 | 344.53 ms | 412.84 ms | +19.83% |
| Decode chunk-gap p50 | 98.94 ms | 58.87 ms | -40.50% |
| Prefix-cache hit tokens | 0 | 0 | — |
| Preemptions | 0 | 0 | — |

The first confirmation pair shows the expected latency tradeoff. It does not establish a winner.
Pairs 2 and 3 remain prepared in the campaign manifest.
The historical regression suite has not run at a retained budget.

## Current blocker

At 10:28 UTC on 2026-11-04, the collector could not verify power or GPU state.
The 10:35 UTC recheck returned the same unavailable readings.
Windows interop failed with a socket error.
WSL NVML reported that GPU access was blocked by the operating system.
The collector did not start an engine after this preflight.
See the saved [preflight record](../phase2/artifacts/idea-7-prefill-20261104/support/thermal-scope-20261104/current-preflight-20261104-1028/preflight.json).

## Next steps

1. Restore readable Windows power and GPU telemetry.
2. Complete confirmation pairs 2 and 3 in the saved order.
3. Run the historical regression at the retained budget.
4. Rebuild the campaign comparison and update the final result.

Do not call the current result a final budget selection.
Do not treat unavailable telemetry as zero.
