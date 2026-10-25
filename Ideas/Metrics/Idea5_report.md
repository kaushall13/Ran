# Stress campaign report

GPU means graphics processing unit. HTTP means Hypertext Transfer Protocol.
MiB means 1,048,576 bytes. p50 is the 50th percentile. Latency values use milliseconds.

## Execution continuity

UTC means Coordinated Universal Time.
Session 01 completed all phases and passed its cooldown check.
Its log has one 459.78-second UTC gap during calibration warm-up.
The gap occurred at active offset 230.18 seconds. The measured window starts at 600 seconds.
The records do not show the gap cause.
Session 02 completed all phases and passed its cooldown check.
Its safety log has 3,762 samples and 115 UTC gaps longer than two seconds.
Its largest UTC timestamp gap was 3.65 seconds. The matching monotonic interval was 1.00 second.
The largest monotonic interval was 1.281 seconds.
Session 03 completed all phases and passed its cooldown check.
Its safety log has 3,777 samples. It has no UTC gap longer than two seconds.
Its largest monotonic interval was 1.316 seconds.
The monitor records monotonic time before sensor reads. It records UTC after sensor reads.
The cause of the UTC gaps is unknown. The timestamps alone do not prove a host pause.
The driver did not provide GPU process memory values in these sessions.
All three sessions are valid. The campaign has three completed sessions.

Campaign: 9c184dc0a30340d782d41801ec6edc48
Runtime: vllm
Expected sessions: 3
Session metadata present: 3
Valid sessions (completed): 3

## session-01 / attempt-716fb2dcd4104a89877600f9d00e460d

Status: completed
Engine instance identity: edcce358fd5345b896b66c6321f1f3af

| Phase | Status | Requests | Completed | HTTP 429 queue rejections | Completed requests/s | Total latency p50 ms |
|---|---|---:|---:|---:|---:|---:|
| baseline_engine_c1 | completed | 143 | 143 | 0 | 1.187 | 839.827 |
| baseline_engine_c2 | completed | 258 | 258 | 0 | 2.134 | 934.292 |
| baseline_gateway_c1 | completed | 141 | 141 | 0 | 1.169 | 849.752 |
| baseline_gateway_c2 | completed | 254 | 254 | 0 | 2.108 | 942.344 |
| baseline_gateway_c4 | completed | 258 | 258 | 0 | 2.122 | 1876.938 |
| idea_suite/sequential repeat 1 | available | 10 | 10 | 0 | 0.457 | 1104.102 |
| idea_suite/concurrent repeat 1 | available | 10 | 10 | 0 | 0.785 | 1395.526 |
| idea_suite/overload repeat 1 | available | 30 | 15 | 4 | 1.965 | 1444.132 |

Expected overload rejections observed for idea_suite/overload repeat 1: 4 (HTTP 429 with queue_full or intake_full).
| capacity_calibration | completed | 2536 | 2536 | 0 | 2.112 | 939.594 |
| conditioning | completed | 638 | 638 | 0 | 2.126 | 933.288 |
| steady | completed | 1890 | 1890 | 0 | 1.050 | 855.455 |
| low_1 | completed | 63 | 63 | 0 | 1.052 | 856.233 |
| burst_1 | completed | 95 | 36 | 31 | 2.084 | 2768.970 |
| low_2 | completed | 63 | 63 | 0 | 1.052 | 852.746 |
| burst_2 | completed | 95 | 36 | 31 | 2.054 | 2818.492 |
| low_3 | completed | 63 | 63 | 0 | 1.052 | 853.516 |
| burst_3 | completed | 95 | 36 | 31 | 2.060 | 2862.877 |
| unique_variants | completed | 315 | 315 | 0 | 1.047 | 848.403 |

Steady-window memory:

| Measurement | Samples | First MiB | Last MiB | Growth MiB | Range MiB |
|---|---:|---:|---:|---:|---|
| gpu_used_mib | 1799 | 5863.000 | 5863.000 | 0.000 | 5863.000 to 5863.000 |
| host_used_mib | 180 | 5037.066 | 5051.066 | 14.000 | 5027.223 to 5051.066 |
| host_swap_used_mib | 180 | 0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| process_rss_mib | 360 | 5365.672 | 5365.832 | 0.160 | 5365.672 to 5365.832 |
| process_pss_mib | 360 | 4899.192 | 4898.686 | -0.507 | 4897.615 to 4899.353 |

Steady-window GPU temperature, in degrees Celsius: n=1799, first=56.000, last=56.000, min=55.000, median=56.000, max=58.000, delta=0.000.


Recovery evidence:

HTTP timeout responses: 95.
Explicit abort confirmations: 0.
Timeouts with abort confirmation: 0.
HTTP timeout responses do not prove that the engine aborted work.

| Cycle | Burst HTTP timeouts | Recovery HTTP timeouts | First recovery safety sample after burst end s |
|---:|---:|---:|---:|
| 1 | 28 | null | 0.757 |
| 2 | 28 | null | 0.501 |
| 3 | 28 | null | 0.551 |

| Recovery phase | Safety samples | GPU temperature min/median/max degrees Celsius | Thermal throttle true/known | Health okay/observed | Ready true/observed | Recovery worker running/observed | Registration failures zero/observed | Power states | Host available min MiB | Swap used max MiB |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| recovery-1 | 90 | 52.000 / 52.000 / 55.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8935.434 | 0.000 |
| recovery-2 | 90 | 52.000 / 53.000 / 55.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8938.238 | 0.000 |
| recovery-3 | 90 | 52.000 / 53.000 / 55.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8936.602 | 0.000 |

## session-02 / attempt-eaa83380d5e84e50913ec313efa6a045

Status: completed
Engine instance identity: 2171d15d176643d88028aea28441ba5f

| Phase | Status | Requests | Completed | HTTP 429 queue rejections | Completed requests/s | Total latency p50 ms |
|---|---|---:|---:|---:|---:|---:|
| baseline_engine_c1 | completed | 135 | 135 | 0 | 1.124 | 878.737 |
| baseline_engine_c2 | completed | 252 | 252 | 0 | 2.098 | 953.360 |
| baseline_gateway_c1 | completed | 137 | 137 | 0 | 1.135 | 856.184 |
| baseline_gateway_c2 | completed | 248 | 248 | 0 | 2.055 | 967.376 |
| baseline_gateway_c4 | completed | 262 | 262 | 0 | 2.150 | 1850.413 |
| idea_suite/sequential repeat 1 | available | 10 | 10 | 0 | 0.460 | 1233.488 |
| idea_suite/concurrent repeat 1 | available | 10 | 10 | 0 | 0.799 | 1309.208 |
| idea_suite/overload repeat 1 | available | 30 | 13 | 5 | 1.779 | 1529.935 |

Expected overload rejections observed for idea_suite/overload repeat 1: 5 (HTTP 429 with queue_full or intake_full).
| conditioning | completed | 626 | 626 | 0 | 2.084 | 957.774 |
| steady | completed | 1890 | 1890 | 0 | 1.050 | 858.090 |
| low_1 | completed | 63 | 63 | 0 | 1.052 | 872.713 |
| burst_1 | completed | 95 | 34 | 32 | 1.983 | 2861.361 |
| low_2 | completed | 63 | 63 | 0 | 1.053 | 818.259 |
| burst_2 | completed | 95 | 36 | 31 | 2.085 | 2755.965 |
| low_3 | completed | 63 | 63 | 0 | 1.052 | 826.782 |
| burst_3 | completed | 95 | 38 | 30 | 2.183 | 2695.771 |
| unique_variants | completed | 315 | 315 | 0 | 1.046 | 870.862 |

Steady-window memory:

| Measurement | Samples | First MiB | Last MiB | Growth MiB | Range MiB |
|---|---:|---:|---:|---:|---|
| gpu_used_mib | 1798 | 5863.000 | 5863.000 | 0.000 | 5863.000 to 5863.000 |
| host_used_mib | 180 | 4992.637 | 5001.477 | 8.840 | 4989.672 to 5016.711 |
| host_swap_used_mib | 180 | 0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| process_rss_mib | 360 | 5333.062 | 5333.168 | 0.105 | 5333.062 to 5333.168 |
| process_pss_mib | 360 | 4866.204 | 4866.292 | 0.088 | 4864.236 to 4866.310 |

Steady-window GPU temperature, in degrees Celsius: n=1798, first=53.000, last=53.000, min=52.000, median=53.000, max=54.000, delta=0.000.


Recovery evidence:

HTTP timeout responses: 96.
Explicit abort confirmations: 0.
Timeouts with abort confirmation: 0.
HTTP timeout responses do not prove that the engine aborted work.

| Cycle | Burst HTTP timeouts | Recovery HTTP timeouts | First recovery safety sample after burst end s |
|---:|---:|---:|---:|
| 1 | 29 | null | 0.862 |
| 2 | 28 | null | 0.857 |
| 3 | 27 | null | 0.684 |

| Recovery phase | Safety samples | GPU temperature min/median/max degrees Celsius | Thermal throttle true/known | Health okay/observed | Ready true/observed | Recovery worker running/observed | Registration failures zero/observed | Power states | Host available min MiB | Swap used max MiB |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| recovery-1 | 90 | 45.000 / 47.000 / 53.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8969.234 | 0.000 |
| recovery-2 | 90 | 46.000 / 47.000 / 52.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8972.148 | 0.000 |
| recovery-3 | 90 | 46.000 / 47.000 / 52.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8966.367 | 0.000 |

## session-03 / attempt-c14e427934634d6ca0a2b3493026820f

Status: completed
Engine instance identity: 9da03c66fd5d45eb833132564fb464b8

| Phase | Status | Requests | Completed | HTTP 429 queue rejections | Completed requests/s | Total latency p50 ms |
|---|---|---:|---:|---:|---:|---:|
| baseline_engine_c1 | completed | 119 | 119 | 0 | 0.990 | 1011.785 |
| baseline_engine_c2 | completed | 238 | 238 | 0 | 1.973 | 1013.293 |
| baseline_gateway_c1 | completed | 126 | 126 | 0 | 1.048 | 965.215 |
| baseline_gateway_c2 | completed | 234 | 234 | 0 | 1.948 | 1029.435 |
| baseline_gateway_c4 | completed | 238 | 238 | 0 | 1.962 | 2049.325 |
| idea_suite/sequential repeat 1 | available | 10 | 10 | 0 | 0.417 | 1244.336 |
| idea_suite/concurrent repeat 1 | available | 10 | 10 | 0 | 0.723 | 1565.270 |
| idea_suite/overload repeat 1 | available | 30 | 13 | 6 | 1.708 | 1532.034 |

Expected overload rejections observed for idea_suite/overload repeat 1: 6 (HTTP 429 with queue_full or intake_full).
| conditioning | completed | 548 | 548 | 0 | 1.821 | 1094.289 |
| steady | completed | 1890 | 1890 | 0 | 1.050 | 1058.209 |
| low_1 | completed | 63 | 63 | 0 | 1.048 | 1096.771 |
| burst_1 | completed | 95 | 31 | 30 | 1.736 | 2743.075 |
| low_2 | completed | 63 | 63 | 0 | 1.050 | 960.746 |
| burst_2 | completed | 95 | 34 | 31 | 1.914 | 2930.133 |
| low_3 | completed | 63 | 63 | 0 | 1.050 | 950.764 |
| burst_3 | completed | 95 | 33 | 31 | 1.848 | 2911.890 |
| unique_variants | completed | 315 | 310 | 0 | 1.025 | 1082.815 |

Steady-window memory:

| Measurement | Samples | First MiB | Last MiB | Growth MiB | Range MiB |
|---|---:|---:|---:|---:|---|
| gpu_used_mib | 1799 | 5863.000 | 5863.000 | 0.000 | 5863.000 to 5863.000 |
| host_used_mib | 180 | 4975.766 | 4975.656 | -0.109 | 4971.402 to 4995.258 |
| host_swap_used_mib | 180 | 0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| process_rss_mib | 360 | 5312.273 | 5312.398 | 0.125 | 5312.273 to 5312.398 |
| process_pss_mib | 360 | 4845.606 | 4845.731 | 0.125 | 4844.220 to 4845.748 |

Steady-window GPU temperature, in degrees Celsius: n=1799, first=54.000, last=55.000, min=54.000, median=55.000, max=56.000, delta=1.000.


Recovery evidence:

HTTP timeout responses: 111.
Explicit abort confirmations: 0.
Timeouts with abort confirmation: 0.
HTTP timeout responses do not prove that the engine aborted work.

| Cycle | Burst HTTP timeouts | Recovery HTTP timeouts | First recovery safety sample after burst end s |
|---:|---:|---:|---:|
| 1 | 34 | null | 0.632 |
| 2 | 30 | null | 0.741 |
| 3 | 31 | null | 0.845 |

| Recovery phase | Safety samples | GPU temperature min/median/max degrees Celsius | Thermal throttle true/known | Health okay/observed | Ready true/observed | Recovery worker running/observed | Registration failures zero/observed | Power states | Host available min MiB | Swap used max MiB |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| recovery-1 | 90 | 45.000 / 47.500 / 54.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8990.113 | 0.000 |
| recovery-2 | 90 | 46.000 / 48.000 / 53.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8988.695 | 0.000 |
| recovery-3 | 90 | 46.000 / 48.000 / 53.000 | 0/90 | 90/90 | 90/90 | 90/90 | 90/90 | online | 8987.895 | 0.000 |

## Three-session scalar medians and ranges

Each session contributes its median across available attempts. The report does not average percentile values.

| Phase | Metric | Known sessions | Session values | Median | Observed range |
|---|---|---:|---|---:|---|
| baseline_engine_c1 | latency_ms.first_output_ms.p50 | 3 | S1: 68.854, S2: 71.745, S3: 82.119 | 71.745 | 68.854 to 82.119 |
| baseline_engine_c1 | latency_ms.total_ms.p50 | 3 | S1: 839.827, S2: 878.737, S3: 1011.785 | 878.737 | 839.827 to 1011.785 |
| baseline_engine_c1 | requests.completed | 3 | S1: 143.000, S2: 135.000, S3: 119.000 | 135.000 | 119.000 to 143.000 |
| baseline_engine_c1 | requests.measured | 3 | S1: 143.000, S2: 135.000, S3: 119.000 | 135.000 | 119.000 to 143.000 |
| baseline_engine_c1 | throughput.completed_requests_per_s | 3 | S1: 1.187, S2: 1.124, S3: 0.990 | 1.124 | 0.990 to 1.187 |
| baseline_engine_c1 | throughput.output_tokens_per_s | 3 | S1: 37.978, S2: 35.969, S3: 31.679 | 35.969 | 31.679 to 37.978 |
| baseline_engine_c2 | latency_ms.first_output_ms.p50 | 3 | S1: 108.124, S2: 104.722, S3: 115.507 | 108.124 | 104.722 to 115.507 |
| baseline_engine_c2 | latency_ms.total_ms.p50 | 3 | S1: 934.292, S2: 953.360, S3: 1013.293 | 953.360 | 934.292 to 1013.293 |
| baseline_engine_c2 | requests.completed | 3 | S1: 258.000, S2: 252.000, S3: 238.000 | 252.000 | 238.000 to 258.000 |
| baseline_engine_c2 | requests.measured | 3 | S1: 258.000, S2: 252.000, S3: 238.000 | 252.000 | 238.000 to 258.000 |
| baseline_engine_c2 | throughput.completed_requests_per_s | 3 | S1: 2.134, S2: 2.098, S3: 1.973 | 2.098 | 1.973 to 2.134 |
| baseline_engine_c2 | throughput.output_tokens_per_s | 3 | S1: 68.289, S2: 67.136, S3: 63.121 | 67.136 | 63.121 to 68.289 |
| baseline_gateway_c1 | latency_ms.first_output_ms.p50 | 3 | S1: 75.345, S2: 76.273, S3: 84.581 | 76.273 | 75.345 to 84.581 |
| baseline_gateway_c1 | latency_ms.total_ms.p50 | 3 | S1: 849.752, S2: 856.184, S3: 965.215 | 856.184 | 849.752 to 965.215 |
| baseline_gateway_c1 | requests.completed | 3 | S1: 141.000, S2: 137.000, S3: 126.000 | 137.000 | 126.000 to 141.000 |
| baseline_gateway_c1 | requests.measured | 3 | S1: 141.000, S2: 137.000, S3: 126.000 | 137.000 | 126.000 to 141.000 |
| baseline_gateway_c1 | throughput.completed_requests_per_s | 3 | S1: 1.169, S2: 1.135, S3: 1.048 | 1.135 | 1.048 to 1.169 |
| baseline_gateway_c1 | throughput.output_tokens_per_s | 3 | S1: 37.402, S2: 36.333, S3: 33.522 | 36.333 | 33.522 to 37.402 |
| baseline_gateway_c2 | latency_ms.first_output_ms.p50 | 3 | S1: 106.420, S2: 113.759, S3: 123.662 | 113.759 | 106.420 to 123.662 |
| baseline_gateway_c2 | latency_ms.total_ms.p50 | 3 | S1: 942.344, S2: 967.376, S3: 1029.435 | 967.376 | 942.344 to 1029.435 |
| baseline_gateway_c2 | requests.completed | 3 | S1: 254.000, S2: 248.000, S3: 234.000 | 248.000 | 234.000 to 254.000 |
| baseline_gateway_c2 | requests.measured | 3 | S1: 254.000, S2: 248.000, S3: 234.000 | 248.000 | 234.000 to 254.000 |
| baseline_gateway_c2 | throughput.completed_requests_per_s | 3 | S1: 2.108, S2: 2.055, S3: 1.948 | 2.055 | 1.948 to 2.108 |
| baseline_gateway_c2 | throughput.output_tokens_per_s | 3 | S1: 67.470, S2: 65.753, S3: 62.329 | 65.753 | 62.329 to 67.470 |
| baseline_gateway_c4 | latency_ms.first_output_ms.p50 | 3 | S1: 1045.993, S2: 1033.880, S3: 1142.076 | 1045.993 | 1033.880 to 1142.076 |
| baseline_gateway_c4 | latency_ms.total_ms.p50 | 3 | S1: 1876.938, S2: 1850.413, S3: 2049.325 | 1876.938 | 1850.413 to 2049.325 |
| baseline_gateway_c4 | requests.completed | 3 | S1: 258.000, S2: 262.000, S3: 238.000 | 258.000 | 238.000 to 262.000 |
| baseline_gateway_c4 | requests.measured | 3 | S1: 258.000, S2: 262.000, S3: 238.000 | 258.000 | 238.000 to 262.000 |
| baseline_gateway_c4 | throughput.completed_requests_per_s | 3 | S1: 2.122, S2: 2.150, S3: 1.962 | 2.122 | 1.962 to 2.150 |
| baseline_gateway_c4 | throughput.output_tokens_per_s | 3 | S1: 67.918, S2: 68.786, S3: 62.776 | 67.918 | 62.776 to 68.786 |
| burst_1 | latency_ms.first_output_ms.p50 | 3 | S1: 1911.786, S2: 1972.830, S3: 1706.539 | 1911.786 | 1706.539 to 1972.830 |
| burst_1 | latency_ms.total_ms.p50 | 3 | S1: 2768.970, S2: 2861.361, S3: 2743.075 | 2768.970 | 2743.075 to 2861.361 |
| burst_1 | requests.completed | 3 | S1: 36.000, S2: 34.000, S3: 31.000 | 34.000 | 31.000 to 36.000 |
| burst_1 | requests.measured | 3 | S1: 95.000, S2: 95.000, S3: 95.000 | 95.000 | 95.000 to 95.000 |
| burst_1 | throughput.completed_requests_per_s | 3 | S1: 2.084, S2: 1.983, S3: 1.736 | 1.983 | 1.736 to 2.084 |
| burst_1 | throughput.output_tokens_per_s | 3 | S1: 66.688, S2: 63.446, S3: 55.538 | 63.446 | 55.538 to 66.688 |
| burst_2 | latency_ms.first_output_ms.p50 | 3 | S1: 1951.398, S2: 1925.521, S3: 2002.125 | 1951.398 | 1925.521 to 2002.125 |
| burst_2 | latency_ms.total_ms.p50 | 3 | S1: 2818.492, S2: 2755.965, S3: 2930.133 | 2818.492 | 2755.965 to 2930.133 |
| burst_2 | requests.completed | 3 | S1: 36.000, S2: 36.000, S3: 34.000 | 36.000 | 34.000 to 36.000 |
| burst_2 | requests.measured | 3 | S1: 95.000, S2: 95.000, S3: 95.000 | 95.000 | 95.000 to 95.000 |
| burst_2 | throughput.completed_requests_per_s | 3 | S1: 2.054, S2: 2.085, S3: 1.914 | 2.054 | 1.914 to 2.085 |
| burst_2 | throughput.output_tokens_per_s | 3 | S1: 65.737, S2: 66.724, S3: 61.260 | 65.737 | 61.260 to 66.724 |
| burst_3 | latency_ms.first_output_ms.p50 | 3 | S1: 1990.569, S2: 1865.365, S3: 1973.965 | 1973.965 | 1865.365 to 1990.569 |
| burst_3 | latency_ms.total_ms.p50 | 3 | S1: 2862.877, S2: 2695.771, S3: 2911.890 | 2862.877 | 2695.771 to 2911.890 |
| burst_3 | requests.completed | 3 | S1: 36.000, S2: 38.000, S3: 33.000 | 36.000 | 33.000 to 38.000 |
| burst_3 | requests.measured | 3 | S1: 95.000, S2: 95.000, S3: 95.000 | 95.000 | 95.000 to 95.000 |
| burst_3 | throughput.completed_requests_per_s | 3 | S1: 2.060, S2: 2.183, S3: 1.848 | 2.060 | 1.848 to 2.183 |
| burst_3 | throughput.output_tokens_per_s | 3 | S1: 65.912, S2: 69.859, S3: 59.148 | 65.912 | 59.148 to 69.859 |
| capacity_calibration | latency_ms.first_output_ms.p50 | 1 | S1: 110.742, S2: null, S3: null | 110.742 | 110.742 to 110.742 |
| capacity_calibration | latency_ms.total_ms.p50 | 1 | S1: 939.594, S2: null, S3: null | 939.594 | 939.594 to 939.594 |
| capacity_calibration | requests.completed | 1 | S1: 2536.000, S2: null, S3: null | 2536.000 | 2536.000 to 2536.000 |
| capacity_calibration | requests.measured | 1 | S1: 2536.000, S2: null, S3: null | 2536.000 | 2536.000 to 2536.000 |
| capacity_calibration | throughput.completed_requests_per_s | 1 | S1: 2.112, S2: null, S3: null | 2.112 | 2.112 to 2.112 |
| capacity_calibration | throughput.output_tokens_per_s | 1 | S1: 67.584, S2: null, S3: null | 67.584 | 67.584 to 67.584 |
| conditioning | latency_ms.first_output_ms.p50 | 3 | S1: 114.766, S2: 112.849, S3: 131.002 | 114.766 | 112.849 to 131.002 |
| conditioning | latency_ms.total_ms.p50 | 3 | S1: 933.288, S2: 957.774, S3: 1094.289 | 957.774 | 933.288 to 1094.289 |
| conditioning | requests.completed | 3 | S1: 638.000, S2: 626.000, S3: 548.000 | 626.000 | 548.000 to 638.000 |
| conditioning | requests.measured | 3 | S1: 638.000, S2: 626.000, S3: 548.000 | 626.000 | 548.000 to 638.000 |
| conditioning | throughput.completed_requests_per_s | 3 | S1: 2.126, S2: 2.084, S3: 1.821 | 2.084 | 1.821 to 2.126 |
| conditioning | throughput.output_tokens_per_s | 3 | S1: 68.022, S2: 66.677, S3: 58.267 | 66.677 | 58.267 to 68.022 |
| idea_suite/concurrent repeat 1 | latency_ms.first_output_ms.p50 | 3 | S1: 106.231, S2: 92.962, S3: 110.820 | 106.231 | 92.962 to 110.820 |
| idea_suite/concurrent repeat 1 | latency_ms.total_ms.p50 | 3 | S1: 1395.526, S2: 1309.208, S3: 1565.270 | 1395.526 | 1309.208 to 1565.270 |
| idea_suite/concurrent repeat 1 | requests.completed | 3 | S1: 10.000, S2: 10.000, S3: 10.000 | 10.000 | 10.000 to 10.000 |
| idea_suite/concurrent repeat 1 | requests.measured | 3 | S1: 10.000, S2: 10.000, S3: 10.000 | 10.000 | 10.000 to 10.000 |
| idea_suite/concurrent repeat 1 | throughput.completed_requests_per_s | 3 | S1: 0.785, S2: 0.799, S3: 0.723 | 0.785 | 0.723 to 0.799 |
| idea_suite/concurrent repeat 1 | throughput.output_tokens_per_s | 3 | S1: 66.050, S2: 67.211, S3: 60.779 | 66.050 | 60.779 to 67.211 |
| idea_suite/overload repeat 1 | latency_ms.first_output_ms.p50 | 3 | S1: 370.345, S2: 453.679, S3: 635.776 | 453.679 | 370.345 to 635.776 |
| idea_suite/overload repeat 1 | latency_ms.total_ms.p50 | 3 | S1: 1444.132, S2: 1529.935, S3: 1532.034 | 1529.935 | 1444.132 to 1532.034 |
| idea_suite/overload repeat 1 | requests.completed | 3 | S1: 15.000, S2: 13.000, S3: 13.000 | 13.000 | 13.000 to 15.000 |
| idea_suite/overload repeat 1 | requests.measured | 3 | S1: 30.000, S2: 30.000, S3: 30.000 | 30.000 | 30.000 to 30.000 |
| idea_suite/overload repeat 1 | throughput.completed_requests_per_s | 3 | S1: 1.965, S2: 1.779, S3: 1.708 | 1.779 | 1.708 to 1.965 |
| idea_suite/overload repeat 1 | throughput.output_tokens_per_s | 3 | S1: 63.023, S2: 65.273, S3: 55.319 | 63.023 | 55.319 to 65.273 |
| idea_suite/sequential repeat 1 | latency_ms.first_output_ms.p50 | 3 | S1: 98.125, S2: 116.462, S3: 105.374 | 105.374 | 98.125 to 116.462 |
| idea_suite/sequential repeat 1 | latency_ms.total_ms.p50 | 3 | S1: 1104.102, S2: 1233.488, S3: 1244.336 | 1233.488 | 1104.102 to 1244.336 |
| idea_suite/sequential repeat 1 | requests.completed | 3 | S1: 10.000, S2: 10.000, S3: 10.000 | 10.000 | 10.000 to 10.000 |
| idea_suite/sequential repeat 1 | requests.measured | 3 | S1: 10.000, S2: 10.000, S3: 10.000 | 10.000 | 10.000 to 10.000 |
| idea_suite/sequential repeat 1 | throughput.completed_requests_per_s | 3 | S1: 0.457, S2: 0.460, S3: 0.417 | 0.457 | 0.417 to 0.460 |
| idea_suite/sequential repeat 1 | throughput.output_tokens_per_s | 3 | S1: 37.005, S2: 37.206, S3: 33.706 | 37.005 | 33.706 to 37.206 |
| low_1 | latency_ms.first_output_ms.p50 | 3 | S1: 78.504, S2: 77.231, S3: 115.061 | 78.504 | 77.231 to 115.061 |
| low_1 | latency_ms.total_ms.p50 | 3 | S1: 856.233, S2: 872.713, S3: 1096.771 | 872.713 | 856.233 to 1096.771 |
| low_1 | requests.completed | 3 | S1: 63.000, S2: 63.000, S3: 63.000 | 63.000 | 63.000 to 63.000 |
| low_1 | requests.measured | 3 | S1: 63.000, S2: 63.000, S3: 63.000 | 63.000 | 63.000 to 63.000 |
| low_1 | throughput.completed_requests_per_s | 3 | S1: 1.052, S2: 1.052, S3: 1.048 | 1.052 | 1.048 to 1.052 |
| low_1 | throughput.output_tokens_per_s | 3 | S1: 33.658, S2: 33.651, S3: 33.550 | 33.651 | 33.550 to 33.658 |
| low_2 | latency_ms.first_output_ms.p50 | 3 | S1: 78.962, S2: 73.808, S3: 87.849 | 78.962 | 73.808 to 87.849 |
| low_2 | latency_ms.total_ms.p50 | 3 | S1: 852.746, S2: 818.259, S3: 960.746 | 852.746 | 818.259 to 960.746 |
| low_2 | requests.completed | 3 | S1: 63.000, S2: 63.000, S3: 63.000 | 63.000 | 63.000 to 63.000 |
| low_2 | requests.measured | 3 | S1: 63.000, S2: 63.000, S3: 63.000 | 63.000 | 63.000 to 63.000 |
| low_2 | throughput.completed_requests_per_s | 3 | S1: 1.052, S2: 1.053, S3: 1.050 | 1.052 | 1.050 to 1.053 |
| low_2 | throughput.output_tokens_per_s | 3 | S1: 33.656, S2: 33.680, S3: 33.599 | 33.656 | 33.599 to 33.680 |
| low_3 | latency_ms.first_output_ms.p50 | 3 | S1: 78.715, S2: 74.231, S3: 84.909 | 78.715 | 74.231 to 84.909 |
| low_3 | latency_ms.total_ms.p50 | 3 | S1: 853.516, S2: 826.782, S3: 950.764 | 853.516 | 826.782 to 950.764 |
| low_3 | requests.completed | 3 | S1: 63.000, S2: 63.000, S3: 63.000 | 63.000 | 63.000 to 63.000 |
| low_3 | requests.measured | 3 | S1: 63.000, S2: 63.000, S3: 63.000 | 63.000 | 63.000 to 63.000 |
| low_3 | throughput.completed_requests_per_s | 3 | S1: 1.052, S2: 1.052, S3: 1.050 | 1.052 | 1.050 to 1.052 |
| low_3 | throughput.output_tokens_per_s | 3 | S1: 33.649, S2: 33.669, S3: 33.602 | 33.649 | 33.602 to 33.669 |
| steady | latency_ms.first_output_ms.p50 | 3 | S1: 78.736, S2: 76.454, S3: 101.700 | 78.736 | 76.454 to 101.700 |
| steady | latency_ms.total_ms.p50 | 3 | S1: 855.455, S2: 858.090, S3: 1058.209 | 858.090 | 855.455 to 1058.209 |
| steady | requests.completed | 3 | S1: 1890.000, S2: 1890.000, S3: 1890.000 | 1890.000 | 1890.000 to 1890.000 |
| steady | requests.measured | 3 | S1: 1890.000, S2: 1890.000, S3: 1890.000 | 1890.000 | 1890.000 to 1890.000 |
| steady | throughput.completed_requests_per_s | 3 | S1: 1.050, S2: 1.050, S3: 1.050 | 1.050 | 1.050 to 1.050 |
| steady | throughput.output_tokens_per_s | 3 | S1: 33.601, S2: 33.601, S3: 33.598 | 33.601 | 33.598 to 33.601 |
| steady_memory | gpu_used_mib.growth_mib | 3 | S1: 0.000, S2: 0.000, S3: 0.000 | 0.000 | 0.000 to 0.000 |
| steady_memory | host_swap_used_mib.growth_mib | 3 | S1: 0.000, S2: 0.000, S3: 0.000 | 0.000 | 0.000 to 0.000 |
| steady_memory | host_used_mib.growth_mib | 3 | S1: 14.000, S2: 8.840, S3: -0.109 | 8.840 | -0.109 to 14.000 |
| steady_memory | process_pss_mib.growth_mib | 3 | S1: -0.507, S2: 0.088, S3: 0.125 | 0.088 | -0.507 to 0.125 |
| steady_memory | process_rss_mib.growth_mib | 3 | S1: 0.160, S2: 0.105, S3: 0.125 | 0.125 | 0.105 to 0.160 |
| unique_variants | latency_ms.first_output_ms.p50 | 3 | S1: 79.892, S2: 80.667, S3: 105.455 | 80.667 | 79.892 to 105.455 |
| unique_variants | latency_ms.total_ms.p50 | 3 | S1: 848.403, S2: 870.862, S3: 1082.815 | 870.862 | 848.403 to 1082.815 |
| unique_variants | requests.completed | 3 | S1: 315.000, S2: 315.000, S3: 310.000 | 315.000 | 310.000 to 315.000 |
| unique_variants | requests.measured | 3 | S1: 315.000, S2: 315.000, S3: 315.000 | 315.000 | 315.000 to 315.000 |
| unique_variants | throughput.completed_requests_per_s | 3 | S1: 1.047, S2: 1.046, S3: 1.025 | 1.046 | 1.025 to 1.047 |
| unique_variants | throughput.output_tokens_per_s | 3 | S1: 29.573, S2: 29.548, S3: 28.348 | 29.548 | 28.348 to 29.573 |

## Artifact issues

No artifact issues were found.
