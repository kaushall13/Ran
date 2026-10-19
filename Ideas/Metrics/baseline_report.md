# Baseline report: Intake disabled

Measurement date: 2026-10-19.

GPU means graphics processing unit. HTTP means Hypertext Transfer Protocol.
JSON means JavaScript Object Notation. RSS means resident set size.
MiB means 1,048,576 bytes. The p10, p50, and p90 values represent the 10th, 50th, and 90th percentiles.
Timing tables use milliseconds. Percentiles use the nearest-rank method.

Flow: Warm ten cases → Alternate gateway treatments → Measure four paired repeats → Join service records → Compare protection → Confirm cleanup

## Result

This condition measured 200 requests. Outcomes were `{"completed": 131, "queue_full": 20, "queue_timeout": 49}`.
All 80 normal-profile requests completed. Overload outcomes remain separate.
The analysis excluded 24 profile warmup requests from this condition.
An additional ten-case engine preconditioning pass ran before both conditions. It is excluded from both results.

## Method and scope

This comparison uses current code with only the request intake middleware enabled or removed.
The disabled condition is an experimental ablation. It does not reconstruct every historical pre-Idea-1 source file.
A separate local gateway factory changes middleware registration. It changes no service source or normal configuration file.
Both conditions use one Qwen3.5-0.8B model and vLLM 0.30.0 on one RTX 4060 Laptop GPU with 8188 MiB.
The engine uses bfloat16 weights, eager execution, a 4096-token context limit, and a 0.85 memory fraction.
Both conditions retain two active engine calls, eight waiters, and a two-second queue wait limit.
The request client uses a 30-second timeout. Each profile has two separate warmup requests.
The intake-enabled condition adds 16 intake permits, a 262144-byte body cap, and a five-second upload cap.
The disabled condition does not enforce those intake controls. It retains generation admission and generation deadlines.
Windows reported the Balanced power scheme. Battery and external-power state were not captured.

The eight block treatments were without, with, with, without, with, without, without, with.
Each block ran sequential, concurrent, and overload profiles in that order.
This order balances which treatment runs earlier. It reduces order bias without eliminating thermal or scheduling variation.
The engine stayed running. The experiment restarted the gateway for each block.
The ten-case preconditioning pass warmed input prefixes before the first timed block.
The experiment did not reset the engine cache between blocks.
The workload hashes, schedules, model metadata, engine versions, and device identity matched.
Selected source hashes matched before and after measurement. The middleware treatment was the only recorded setting difference.

Client timing boundaries are identical in both conditions.
Without middleware, the internal service deadline begins after parsing. With middleware, it begins at application entry.
The report compares client timing. It does not mix these different internal arrival boundaries.
The disabled condition lacks intake benchmark metadata. The analysis joins service records through response request identities in both conditions.
Raw client records remain unchanged. Each run also stores joined-requests.jsonl.
The join retains the client's warmup flag. Missing measurements remain null.

## Profile statistics

The following percentiles pool successful requests within each profile across four repeats.
Failed requests do not enter successful latency. Outcome counts still include those requests.

| Profile | Completed / measured | First-output p10 / p50 / p90 ms | Total p10 / p50 / p90 ms | Output tokens |
|---|---:|---|---|---:|
| sequential | 40 / 40 | 81.103 / 86.426 / 101.098 | 262.377 / 1314.011 / 7520.623 | 3236 |
| concurrent | 40 / 40 | 102.841 / 111.178 / 131.885 | 320.215 / 1561.541 / 7770.812 | 3364 |
| overload | 51 / 120 | 94.260 / 649.610 / 1911.680 | 450.100 / 1682.628 / 3462.490 | 1856 |

| Profile | Request/s median [min, max] | Output token/s median [min, max] | Outcomes |
|---|---|---|---|
| sequential | 0.419 [0.413, 0.424] | 33.874 [33.396, 34.325] | `{"completed": 40}` |
| concurrent | 0.725 [0.719, 0.731] | 60.977 [60.442, 61.474] | `{"completed": 40}` |
| overload | 1.551 [1.438, 1.742] | 57.181 [54.350, 59.552] | `{"completed": 51, "queue_full": 20, "queue_timeout": 49}` |

Throughput counts completed work over each run window, including final request drain.
Rate summaries use the median and range of four repeat rates. They do not average incompatible profile rates.

## Stage timing and measurement coverage

| Profile | Queue p10 / p50 / p90 ms | Upstream p10 / p50 / p90 ms | Upload p10 / p50 / p90 ms | Known upload samples |
|---|---|---|---|---:|
| sequential | 0.000 / 0.000 / 0.000 | 253.968 / 1308.088 / 7515.596 | null / null / null | 0 |
| concurrent | 0.000 / 0.000 / 0.000 | 313.123 / 1555.776 / 7763.876 | null / null / null | 0 |
| overload | 0.000 / 541.647 / 1800.765 | 304.617 / 1109.152 / 2039.302 | null / null / null | 0 |

Known service body sizes: 0/200. Known service upload times: 0/200.
A missing intake measurement does not mean a zero-byte body or a zero-duration upload.
Upload time covers application entry through body receipt. It does not measure all gateway overhead.

## Per-prompt timing

Each row contains four successful requests from one normal profile.
These small-sample percentiles describe observations. They do not establish tail reliability.

| Profile | Case | Input tokens min / max | Output tokens per request min / max | First-output p10 / p50 / p90 ms | Total p10 / p50 / p90 ms |
|---|---|---|---|---|---|
| sequential | arithmetic | 15.000 / 15.000 | 8.000 / 8.000 | 79.293 / 81.103 / 85.515 | 252.505 / 256.394 / 262.377 |
| sequential | fact-extraction | 26.000 / 26.000 | 12.000 / 12.000 | 78.268 / 82.042 / 85.864 | 394.990 / 399.726 / 403.470 |
| sequential | structured-extraction | 27.000 / 27.000 | 37.000 / 37.000 | 81.643 / 83.145 / 88.586 | 1114.999 / 1127.539 / 1314.011 |
| sequential | unicode | 29.000 / 29.000 | 16.000 / 16.000 | 83.298 / 83.505 / 95.116 | 513.485 / 521.028 / 539.185 |
| sequential | long-prefill-short-answer | 3186.000 / 3186.000 | 32.000 / 32.000 | 110.902 / 116.129 / 118.234 | 972.514 / 974.857 / 982.048 |
| sequential | long-prefill-long-decode | 3190.000 / 3190.000 | 256.000 / 256.000 | 97.128 / 98.463 / 101.098 | 6974.865 / 7424.981 / 7798.827 |
| sequential | short-prefill-long-decode | 69.000 / 69.000 | 256.000 / 256.000 | 81.101 / 82.872 / 94.478 | 7154.676 / 7520.623 / 7773.253 |
| sequential | shared-prefix-a | 1314.000 / 1314.000 | 64.000 / 64.000 | 83.195 / 85.334 / 93.706 | 1840.881 / 1855.846 / 1909.817 |
| sequential | shared-prefix-b | 1314.000 / 1314.000 | 64.000 / 64.000 | 83.578 / 87.038 / 97.282 | 1773.646 / 1862.503 / 1944.760 |
| sequential | unique-prefix-control | 1314.000 / 1314.000 | 64.000 / 64.000 | 81.473 / 86.481 / 93.214 | 1696.071 / 1839.333 / 1929.769 |
| concurrent | arithmetic | 15.000 / 15.000 | 8.000 / 8.000 | 97.989 / 106.890 / 112.533 | 295.633 / 305.935 / 320.215 |
| concurrent | fact-extraction | 26.000 / 26.000 | 12.000 / 12.000 | 126.031 / 135.477 / 142.798 | 463.950 / 471.044 / 488.680 |
| concurrent | structured-extraction | 27.000 / 27.000 | 37.000 / 37.000 | 101.044 / 105.966 / 109.184 | 1133.402 / 1201.583 / 1209.670 |
| concurrent | unicode | 29.000 / 29.000 | 48.000 / 48.000 | 102.841 / 104.195 / 111.089 | 1460.443 / 1553.171 / 1561.541 |
| concurrent | long-prefill-short-answer | 3186.000 / 3186.000 | 32.000 / 32.000 | 120.276 / 130.089 / 132.226 | 1023.239 / 1089.316 / 1095.364 |
| concurrent | long-prefill-long-decode | 3190.000 / 3190.000 | 256.000 / 256.000 | 108.766 / 115.960 / 118.865 | 7714.324 / 7740.620 / 8112.846 |
| concurrent | short-prefill-long-decode | 69.000 / 69.000 | 256.000 / 256.000 | 103.904 / 106.166 / 112.870 | 7736.341 / 7770.812 / 8110.764 |
| concurrent | shared-prefix-a | 1314.000 / 1314.000 | 64.000 / 64.000 | 106.927 / 111.360 / 113.726 | 1999.423 / 2026.533 / 2121.619 |
| concurrent | shared-prefix-b | 1314.000 / 1314.000 | 64.000 / 64.000 | 107.802 / 109.319 / 116.597 | 1947.018 / 2024.751 / 2083.328 |
| concurrent | unique-prefix-control | 1314.000 / 1314.000 | 64.000 / 64.000 | 101.405 / 109.766 / 111.839 | 1758.213 / 1918.160 / 1953.466 |

## Hardware observations

The sampler recorded 343 samples at a configured 0.5-second interval.

| Measurement | Known samples | Mean | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Device memory MiB | 343 | 5871.000 | 5871.000 | 5871.000 |
| Device utilization percent | 343 | 36.953 | 29.000 | 57.000 |
| Temperature degrees Celsius | 343 | 54.933 | 52.000 | 58.000 |
| Power watts | 343 | 22.403 | 16.020 | 33.330 |
| Gateway current RSS MiB | 343 | 57.649 | 57.270 | 58.359 |

Sampling can miss short peaks. Gateway RSS covers the gateway process, not all engine workers.
These samples cover ordinary and overload profiles. They do not measure peak memory during the later protection probes.

## Protection evidence

These probes ran after all timed profiles. They do not enter performance statistics.

| Probe | Without intake | With intake |
|---|---|---|
| Encoded body above byte cap | HTTP 200; completed generation. | HTTP 413; rejected before generation. |
| Incomplete upload | No response by 6004.662 ms; HTTP 200 after upload completion. | HTTP 408 after 5000.729 ms. |
| Sixteen incomplete uploads, then one valid request | HTTP 200. No active intake permit control. | HTTP 429; Retry-After 1. |

The oversized probe uses escaped spaces and a short instruction.
The probe sent 262181 encoded bytes. Its decoded prompt contains 43698 characters.
Its decoded prompt stays within the schema and model context limits.
This separates the encoded-byte limit from later character and engine-token limits.
The incomplete upload omits Content-Length. The oversized probe uses the HTTP library's automatic length header.
The enabled gateway counts received bytes. It does not trust that header as a size measurement.
Both treatments retained health access while incomplete uploads remained open.
Both treatments ended with zero active engine requests, waiters, and pending aborts.
The disabled intake counter stays unused. A zero counter does not mean zero incomplete client connections.

## Artifacts and limits

Read the [other condition](Idea1_report.md) for its full statistics.
Read the [raw suite](../../results/idea-1-ab-2026-10-19/without/suite.json) for all repeat metrics and run identities.
Each run stores manifest.json, requests.jsonl, joined-requests.jsonl, samples.jsonl, and summary.json.
The artifact root is results/idea-1-ab-2026-10-19/.
It contains the isolated gateway factory, checked experiment driver, source hashes, order, preconditioning records, and comparison evidence.
Raw artifacts follow the repository's existing ignore rules. These reports preserve the essential measured values.
The experiment uses a separate ablation protocol with extra preconditioning and balanced blocks.
Do not compare it directly with the earlier unpaired suite or original Phase 2 workload.
The current source with intake removed retains later validation and cancellation fixes.
The reports therefore estimate the current middleware effect, not every historical code difference.
Cache state remains warm. Separate experiments must isolate cold-cache and prefill effects.
This run does not establish long-duration stability, numerical quality, uncertain-abort recovery, or slow-consumer protection.
Only vLLM ran. SGLang requires its own paired measurement.
