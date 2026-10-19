# Idea 1 report: Intake enabled

Measurement date: 2026-10-19.

GPU means graphics processing unit. HTTP means Hypertext Transfer Protocol.
JSON means JavaScript Object Notation. RSS means resident set size.
MiB means 1,048,576 bytes. The p10, p50, and p90 values represent the 10th, 50th, and 90th percentiles.
Timing tables use milliseconds. Percentiles use the nearest-rank method.

Flow: Warm ten cases → Alternate gateway treatments → Measure four paired repeats → Join service records → Compare protection → Confirm cleanup

## Result

This condition measured 200 requests. Outcomes were `{"completed": 130, "queue_full": 21, "queue_timeout": 49}`.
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
| sequential | 40 / 40 | 82.321 / 88.584 / 115.460 | 314.931 / 1171.460 / 7506.003 | 3236 |
| concurrent | 40 / 40 | 107.599 / 111.949 / 137.477 | 328.348 / 1589.644 / 7920.524 | 3364 |
| overload | 50 / 120 | 92.253 / 610.562 / 1991.623 | 421.237 / 1668.743 / 3846.889 | 1948 |

| Profile | Request/s median [min, max] | Output token/s median [min, max] | Outcomes |
|---|---|---|---|
| sequential | 0.414 [0.410, 0.423] | 33.532 [33.169, 34.205] | `{"completed": 40}` |
| concurrent | 0.716 [0.696, 0.741] | 60.206 [58.504, 62.345] | `{"completed": 40}` |
| overload | 1.468 [1.401, 1.513] | 56.766 [54.943, 59.544] | `{"completed": 50, "queue_full": 21, "queue_timeout": 49}` |

Throughput counts completed work over each run window, including final request drain.
Rate summaries use the median and range of four repeat rates. They do not average incompatible profile rates.

## Stage timing and measurement coverage

| Profile | Queue p10 / p50 / p90 ms | Upstream p10 / p50 / p90 ms | Upload p10 / p50 / p90 ms | Known upload samples |
|---|---|---|---|---:|
| sequential | 0.000 / 0.000 / 0.000 | 309.404 / 1165.451 / 7500.080 | 0.051 / 0.060 / 0.115 | 40 |
| concurrent | 0.000 / 0.000 / 0.000 | 321.337 / 1583.135 / 7914.735 | 0.052 / 0.067 / 0.174 | 40 |
| overload | 0.000 / 502.214 / 1882.751 | 304.941 / 1165.410 / 2013.248 | 0.062 / 0.088 / 0.175 | 50 |

Known service body sizes: 200/200. Known service upload times: 200/200.
A missing intake measurement does not mean a zero-byte body or a zero-duration upload.
Upload time covers application entry through body receipt. It does not measure all gateway overhead.

## Per-prompt timing

Each row contains four successful requests from one normal profile.
These small-sample percentiles describe observations. They do not establish tail reliability.

| Profile | Case | Input tokens min / max | Output tokens per request min / max | First-output p10 / p50 / p90 ms | Total p10 / p50 / p90 ms |
|---|---|---|---|---|---|
| sequential | arithmetic | 15.000 / 15.000 | 8.000 / 8.000 | 84.050 / 84.229 / 131.995 | 258.415 / 261.155 / 314.931 |
| sequential | fact-extraction | 26.000 / 26.000 | 12.000 / 12.000 | 84.383 / 84.436 / 93.025 | 401.250 / 408.692 / 416.246 |
| sequential | structured-extraction | 27.000 / 27.000 | 37.000 / 37.000 | 84.047 / 85.281 / 89.852 | 1137.144 / 1140.660 / 1171.460 |
| sequential | unicode | 29.000 / 29.000 | 16.000 / 16.000 | 82.136 / 83.724 / 89.689 | 521.584 / 527.556 / 546.354 |
| sequential | long-prefill-short-answer | 3186.000 / 3186.000 | 32.000 / 32.000 | 115.460 / 117.837 / 139.807 | 975.313 / 987.430 / 1014.296 |
| sequential | long-prefill-long-decode | 3190.000 / 3190.000 | 256.000 / 256.000 | 98.657 / 100.542 / 107.342 | 7159.729 / 7444.742 / 7661.477 |
| sequential | short-prefill-long-decode | 69.000 / 69.000 | 256.000 / 256.000 | 80.579 / 81.968 / 91.360 | 7506.003 / 7515.569 / 7731.726 |
| sequential | shared-prefix-a | 1314.000 / 1314.000 | 64.000 / 64.000 | 87.229 / 90.388 / 92.126 | 1861.112 / 1866.575 / 1927.672 |
| sequential | shared-prefix-b | 1314.000 / 1314.000 | 64.000 / 64.000 | 85.863 / 87.010 / 91.066 | 1855.056 / 1874.255 / 1922.951 |
| sequential | unique-prefix-control | 1314.000 / 1314.000 | 64.000 / 64.000 | 88.400 / 89.736 / 93.112 | 1890.155 / 1896.609 / 1913.129 |
| concurrent | arithmetic | 15.000 / 15.000 | 8.000 / 8.000 | 106.007 / 108.903 / 111.613 | 315.255 / 318.120 / 328.348 |
| concurrent | fact-extraction | 26.000 / 26.000 | 12.000 / 12.000 | 137.477 / 139.603 / 142.285 | 482.913 / 485.611 / 503.755 |
| concurrent | structured-extraction | 27.000 / 27.000 | 37.000 / 37.000 | 108.486 / 109.383 / 112.380 | 1199.754 / 1212.057 / 1231.195 |
| concurrent | unicode | 29.000 / 29.000 | 48.000 / 48.000 | 109.170 / 111.665 / 113.365 | 1555.026 / 1563.444 / 1589.644 |
| concurrent | long-prefill-short-answer | 3186.000 / 3186.000 | 32.000 / 32.000 | 132.760 / 133.912 / 156.023 | 1093.615 / 1108.603 / 1140.015 |
| concurrent | long-prefill-long-decode | 3190.000 / 3190.000 | 256.000 / 256.000 | 109.412 / 119.160 / 124.532 | 7637.361 / 7920.524 / 8349.401 |
| concurrent | short-prefill-long-decode | 69.000 / 69.000 | 256.000 / 256.000 | 106.132 / 111.239 / 119.573 | 7642.146 / 7912.471 / 8286.779 |
| concurrent | shared-prefix-a | 1314.000 / 1314.000 | 64.000 / 64.000 | 106.711 / 109.813 / 116.015 | 1962.073 / 2050.905 / 2070.720 |
| concurrent | shared-prefix-b | 1314.000 / 1314.000 | 64.000 / 64.000 | 111.685 / 112.043 / 115.342 | 1943.062 / 2039.391 / 2081.653 |
| concurrent | unique-prefix-control | 1314.000 / 1314.000 | 64.000 / 64.000 | 107.599 / 109.275 / 111.831 | 1834.586 / 1905.344 / 1914.749 |

## Hardware observations

The sampler recorded 348 samples at a configured 0.5-second interval.

| Measurement | Known samples | Mean | Minimum | Maximum |
|---|---:|---:|---:|---:|
| Device memory MiB | 348 | 5871.000 | 5871.000 | 5871.000 |
| Device utilization percent | 348 | 36.822 | 26.000 | 56.000 |
| Temperature degrees Celsius | 348 | 54.911 | 53.000 | 57.000 |
| Power watts | 348 | 22.296 | 13.910 | 34.280 |
| Gateway current RSS MiB | 348 | 57.665 | 57.141 | 58.367 |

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

## Matched comparison

Normal median throughput was 1.010 percent lower for sequential load and 1.264 percent lower for concurrent load.
Both paired throughput ranges crossed zero. These observations do not establish a throughput regression.
Normal output totals matched across conditions: 3236 tokens for sequential load and 3364 tokens for concurrent load.
Overload completed 50 requests with intake and 51 requests without intake. Actual output totals differed.
Pooled percentiles and medians of repeat percentiles summarize different samples. Their percentage changes can differ.

Relative change equals (with intake / without intake - 1) multiplied by 100.
Negative latency changes indicate shorter observed time. Positive throughput changes indicate more completed work per second.
The table compares medians of four repeat metrics. It also retains the range of within-pair percentage changes.

| Profile | Metric | Without median | With median | Median-to-median change percent | Paired change range percent |
|---|---|---:|---:|---:|---|
| sequential | throughput.requests_per_s | 0.419 | 0.414 | -1.010 | -2.547 to 0.310 |
| sequential | throughput.output_tokens_per_s | 33.874 | 33.532 | -1.010 | -2.547 to 0.310 |
| sequential | metrics.first_output_ms.p50 | 85.081 | 88.350 | 3.842 | -1.779 to 8.225 |
| sequential | metrics.total_ms.p50 | 1129.220 | 1144.970 | 1.395 | -13.460 to 5.064 |
| concurrent | throughput.requests_per_s | 0.725 | 0.716 | -1.264 | -3.206 to 2.704 |
| concurrent | throughput.output_tokens_per_s | 60.977 | 60.206 | -1.264 | -3.206 to 2.704 |
| concurrent | metrics.first_output_ms.p50 | 110.926 | 112.183 | 1.134 | -1.180 to 3.013 |
| concurrent | metrics.total_ms.p50 | 1555.649 | 1567.887 | 0.787 | 0.119 to 7.661 |
| overload | throughput.requests_per_s | 1.551 | 1.468 | -5.373 | -14.017 to 3.214 |
| overload | throughput.output_tokens_per_s | 57.181 | 56.766 | -0.727 | -3.351 to 3.527 |
| overload | metrics.first_output_ms.p50 | 604.429 | 603.171 | -0.208 | -19.090 to 38.344 |
| overload | metrics.total_ms.p50 | 1647.731 | 1660.588 | 0.780 | -3.561 to 14.174 |

The paired JSON evidence retains all four before, after, absolute-difference, and relative-change values.
Four pairs provide exploratory observations. They do not establish statistical significance or causation.
Compare output-token counts and failures before interpreting any throughput or latency change.
Intake limits protect service resources. A throughput gain is not required to demonstrate their protection benefit.

## Artifacts and limits

Read the [other condition](baseline_report.md) for its full statistics.
Read the [raw suite](../../results/idea-1-ab-2026-10-19/with/suite.json) for all repeat metrics and run identities.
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
