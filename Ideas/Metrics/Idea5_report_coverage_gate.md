# Stress campaign report

GPU means graphics processing unit. HTTP means Hypertext Transfer Protocol.
MiB means 1,048,576 bytes. p50 is the 50th percentile. Latency values use milliseconds.

Campaign: 0d9f28bd83c94eb3b18454d31649a2e0
Runtime: vllm
Expected sessions: 3
Session metadata present: 1
Valid sessions (completed): 0

Missing session evidence: session-02, session-03.
Sessions without a completed attempt: session-01.
## session-01 / attempt-405a5ef8371e4a87bb3cf234029bbc29

Status: failed
Stop reason: safety_sample_coverage
Engine instance identity: 21123219d3424ecdbdfc950b778b9342

| Phase | Status | Requests | Completed | HTTP 429 queue rejections | Completed requests/s | Total latency p50 ms |
|---|---|---:|---:|---:|---:|---:|
| baseline_engine_c1 | completed | 150 | 150 | 0 | 1.243 | 799.043 |
| baseline_engine_c2 | completed | 272 | 272 | 0 | 2.259 | 880.819 |
| baseline_gateway_c1 | completed | 149 | 149 | 0 | 1.240 | 801.753 |
| baseline_gateway_c2 | completed | 264 | 264 | 0 | 2.200 | 894.202 |
| baseline_gateway_c4 | completed | 272 | 272 | 0 | 2.242 | 1778.925 |
| idea_suite/sequential repeat 1 | available | 10 | 10 | 0 | 0.481 | 1066.980 |
| idea_suite/concurrent repeat 1 | available | 10 | 10 | 0 | 0.816 | 1278.496 |
| idea_suite/overload repeat 1 | available | 30 | 13 | 5 | 1.874 | 1463.007 |

Expected overload rejections observed for idea_suite/overload repeat 1: 5 (HTTP 429 with queue_full or intake_full).
| capacity_calibration | completed | 2640 | 2640 | 0 | 2.199 | 896.729 |
| conditioning | completed | 646 | 646 | 0 | 2.149 | 928.203 |
| steady | completed | 1920 | 1920 | 0 | 1.067 | 854.063 |
| low_1 | completed | 64 | 64 | 0 | 1.068 | 853.525 |
| burst_1 | completed | 96 | 36 | 32 | 2.075 | 2816.945 |
| low_2 | completed | 64 | 64 | 0 | 1.068 | 852.052 |
| burst_2 | completed | 96 | 36 | 32 | 2.081 | 2787.848 |
| low_3 | completed | 64 | 64 | 0 | 1.068 | 858.169 |
| burst_3 | completed | 96 | 36 | 32 | 2.106 | 2771.052 |
| unique_variants | completed | 320 | 320 | 0 | 1.064 | 848.599 |

Steady-window memory:

| Measurement | Samples | First MiB | Last MiB | Growth MiB | Range MiB |
|---|---:|---:|---:|---:|---|
| gpu_used_mib | 1563 | 5863.000 | 5863.000 | 0.000 | 5863.000 to 5863.000 |
| host_used_mib | 173 | 4984.707 | 4983.711 | -0.996 | 4972.691 to 5000.750 |
| host_swap_used_mib | 173 | 0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| process_rss_mib | 312 | 5320.805 | 5320.836 | 0.031 | 5320.805 to 5320.836 |
| process_pss_mib | 312 | 4853.943 | 4853.960 | 0.017 | 4852.542 to 4854.002 |

Steady-window GPU temperature, in degrees Celsius: n=1563, first=56.000, last=56.000, min=54.000, median=55.000, max=56.000, delta=0.000.


Recovery evidence:

HTTP timeout responses: 96.
Explicit abort confirmations: 0.
Timeouts with abort confirmation: 0.
HTTP timeout responses do not prove that the engine aborted work.

| Cycle | Burst HTTP timeouts | Recovery HTTP timeouts | First recovery safety sample after burst end s |
|---:|---:|---:|---:|
| 1 | 28 | null | 0.393 |
| 2 | 28 | null | 0.351 |
| 3 | 28 | null | 0.608 |

| Recovery phase | Safety samples | GPU temperature min/median/max degrees Celsius | Thermal throttle true/known | Health okay/observed | Ready true/observed | Recovery worker running/observed | Registration failures zero/observed | Power states | Host available min MiB | Swap used max MiB |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| recovery-1 | 79 | 52.000 / 52.000 / 55.000 | 0/79 | 79/79 | 79/79 | 79/79 | 79/79 | online | 8984.531 | 0.000 |
| recovery-2 | 78 | 52.000 / 53.000 / 55.000 | 0/78 | 78/78 | 78/78 | 78/78 | 78/78 | online | 8985.156 | 0.000 |
| recovery-3 | 78 | 52.000 / 52.000 / 55.000 | 0/78 | 78/78 | 78/78 | 78/78 | 78/78 | online | 8988.121 | 0.000 |

## Three-session scalar medians and ranges

Each session contributes its median across available attempts. The report does not average percentile values.

| Phase | Metric | Known sessions | Session values | Median | Observed range |
|---|---|---:|---|---:|---|

## Artifact issues

No artifact issues were found.
