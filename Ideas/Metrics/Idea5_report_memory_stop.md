# Stress campaign report

GPU means graphics processing unit. HTTP means Hypertext Transfer Protocol.
MiB means 1,048,576 bytes. p50 is the 50th percentile. Latency values use milliseconds.

Campaign: 7f234b33bb6d445c95214d60d7bb3da5
Runtime: vllm
Expected sessions: 3
Session metadata present: 1
Valid sessions (completed): 0

Missing session evidence: session-02, session-03.
Sessions without a completed attempt: session-01.
## session-01 / attempt-11f58e564d464e19af499875654eb68a

Status: stopped
Stop reason: gpu_memory_limit
Engine instance identity: 2f72d66a3a9949a6963462f1f5b7230f

| Phase | Status | Requests | Completed | HTTP 429 queue rejections | Completed requests/s | Total latency p50 ms |
|---|---|---:|---:|---:|---:|---:|
| baseline_engine_c1 | completed | 144 | 144 | 0 | 1.197 | 834.127 |
| baseline_engine_c2 | completed | 262 | 262 | 0 | 2.176 | 914.111 |
| baseline_gateway_c1 | completed | 142 | 142 | 0 | 1.181 | 841.083 |
| baseline_gateway_c2 | completed | 260 | 260 | 0 | 2.161 | 918.265 |
| baseline_gateway_c4 | completed | 264 | 264 | 0 | 2.178 | 1829.862 |
| idea_suite/sequential repeat 1 | available | 10 | 10 | 0 | 0.470 | 1113.710 |
| idea_suite/concurrent repeat 1 | available | 10 | 10 | 0 | 0.785 | 1455.333 |
| idea_suite/overload repeat 1 | available | 30 | 14 | 4 | 1.728 | 1208.741 |

Expected overload rejections observed for idea_suite/overload repeat 1: 4 (HTTP 429 with queue_full or intake_full).
| capacity_calibration | completed | 2590 | 2590 | 0 | 2.158 | 922.516 |
| conditioning | completed | 644 | 644 | 0 | 2.143 | 929.187 |
| steady | stopped | 1346 | 1345 | 0 | 1.063 | 842.994 |

Steady-window memory:

| Measurement | Samples | First MiB | Last MiB | Growth MiB | Range MiB |
|---|---:|---:|---:|---:|---|
| gpu_used_mib | 1116 | 5863.000 | 7921.000 | 2058.000 | 5863.000 to 7921.000 |
| host_used_mib | 124 | 4950.137 | 4951.215 | 1.078 | 4947.234 to 4973.082 |
| host_swap_used_mib | 124 | 0.000 | 0.000 | 0.000 | 0.000 to 0.000 |
| process_rss_mib | 223 | 5299.879 | 5300.012 | 0.133 | 5299.879 to 5300.012 |
| process_pss_mib | 223 | 4826.756 | 4826.889 | 0.133 | 4825.354 to 4826.889 |

Steady-window GPU temperature, in degrees Celsius: n=1116, first=52.000, last=57.000, min=51.000, median=54.000, max=57.000, delta=5.000.


Recovery evidence:

HTTP timeout responses: 12.
Explicit abort confirmations: 1.
Timeouts with abort confirmation: 0.
HTTP timeout responses do not prove that the engine aborted work.

| Cycle | Burst HTTP timeouts | Recovery HTTP timeouts | First recovery safety sample after burst end s |
|---:|---:|---:|---:|
| 1 | null | null | null |
| 2 | null | null | null |
| 3 | null | null | null |

| Recovery phase | Safety samples | GPU temperature min/median/max degrees Celsius | Thermal throttle true/known | Health okay/observed | Ready true/observed | Recovery worker running/observed | Registration failures zero/observed | Power states | Host available min MiB | Swap used max MiB |
|---|---:|---|---:|---:|---:|---:|---:|---|---:|---:|
| recovery-1 | null | null / null / null | null/null | null/null | null/null | null/null | null/null | null | null | null |
| recovery-2 | null | null / null / null | null/null | null/null | null/null | null/null | null/null | null | null | null |
| recovery-3 | null | null / null / null | null/null | null/null | null/null | null/null | null/null | null | null | null |

## Three-session scalar medians and ranges

Each session contributes its median across available attempts. The report does not average percentile values.

| Phase | Metric | Known sessions | Session values | Median | Observed range |
|---|---|---:|---|---:|---|

## Artifact issues

No artifact issues were found.
