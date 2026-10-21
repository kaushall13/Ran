# Idea 4 report: Slow-consumer protection

Run date: 2026-10-20.

GPU means graphics processing unit.
A/B means source condition A compared with source condition B.
The p10, p50, and p90 values are the 10th, 50th, and 90th percentiles.

Flow: Select source → Restart engine and service → Warm up → Run fixed profiles → Save records → Compare observed ranges

## Behavior checks

The controlled suite passed 286 tests and skipped 13 opt-in tests.
The real socket test passed with a controlled backend.
It observed Uvicorn backpressure, cleanup, and a successful replacement request.
The slow-consumer live suite passed three tests with vLLM 0.30.0.
The same suite passed three tests with SGLang 0.5.21.
Both live suites used a controlled blocked write and checked engine cleanup.
These tests verify behavior. They do not show a performance gain.

## Paired benchmark method

The test used Qwen3.5-0.8B, one RTX 4060 GPU, and vLLM 0.30.0.
The service and benchmark environments used the same model and package settings.
Each suite used the same ten prompts and three load profiles.
Each profile used two warmup requests and one measured repeat.
The engine and gateway restarted before each suite.
The engine cache remained warm across profiles within each suite.

Condition A used Idea 3 commit `5206bd3df736f45dc5c4dadede32d8a15cc6375e`.
Condition B used that commit plus the Idea 4 working-tree changes.
Condition B used `request.send_stall_s: 2.0`.
The benchmark client timing boundary stayed the same in both conditions.
Condition B source hashes are in `results/idea-benchmark/idea4/source-hashes-b.txt`.
The temporary A checkout used local environment and model symlinks.
Its manifest marks the checkout dirty because those symlinks are untracked.
The current checkout also has a pre-existing line-ending-only change in `benchmark/metrics.py`.
Its content diff is empty when line endings are ignored.

| Pass | Order | A suite | B suite |
|---|---|---|---|
| 1 | A, then B | `ccbb47d6abba46baabd482427ccf514c` | `08d35524447b447bb7b6af917cf9bdc5` |
| 2 | B, then A | `855a0b4b39c44f51a106fbbc1fcc2085` | `a243090f7bbc48f69b33a3aa01dd8d54` |
| 3 | A, then B | `291ca3fb6a744fb78a2753f72fafd342` | `710d39b5f697490eb88174f956a3786d` |

Raw suite files and per-run records are in `results/idea-benchmark/idea4/`.
The exact launch order is saved in `results/idea-benchmark/idea4/run_order.md`.
Hardware sampling collected 520 values across the six suites.
The maximum sampled device memory was 5871 MiB in each profile.
Profile maximum temperatures ranged from 54 to 57 degrees Celsius.
Profile maximum power ranged from 27.6 to 39.1 watts.

## Performance evidence

The following percentiles are the median of three suite results.
The p50 range shows the minimum and maximum p50 across those results.
Successful-request latency excludes failed requests.

| Profile | Condition | Completed per pass | Failed per pass | Total p10/p50/p90 ms | Total p50 range ms | First output p10/p50/p90 ms | Requests/s | Output tokens/s |
|---|---|---|---|---|---|---|---:|---:|
| Sequential | A | 10, 10, 10 | 0, 0, 0 | 251.4 / 1177.2 / 7317.8 | 1155.9 to 1202.9 | 82.4 / 93.0 / 210.1 | 0.418 | 33.82 |
| Sequential | B | 10, 10, 10 | 0, 0, 0 | 257.5 / 1171.5 / 7319.5 | 1162.6 to 1200.9 | 87.3 / 96.2 / 211.0 | 0.418 | 33.78 |
| Concurrent | A | 10, 10, 10 | 0, 0, 0 | 328.1 / 1541.4 / 7742.2 | 1528.0 to 1558.6 | 89.8 / 116.9 / 151.3 | 0.710 | 59.70 |
| Concurrent | B | 10, 10, 10 | 0, 0, 0 | 320.6 / 1552.8 / 7765.0 | 1536.0 to 1594.6 | 90.8 / 120.5 / 149.2 | 0.710 | 59.69 |
| Overload | A | 13, 12, 14 | 17, 18, 16 | 484.8 / 1724.3 / 3868.9 | 1670.5 to 1738.1 | 120.5 / 666.5 / 1985.7 | 1.513 | 55.50 |
| Overload | B | 13, 13, 13 | 17, 17, 17 | 464.7 / 1411.9 / 3940.9 | 1395.8 to 1690.5 | 110.1 / 523.2 / 2052.8 | 1.505 | 54.75 |

| Profile | Condition | Queue wait p50 ms | Tokenization p50 ms |
|---|---|---:|---:|
| Sequential | A | 0.00 | 3.96 |
| Sequential | B | 0.00 | 3.83 |
| Concurrent | A | 0.00 | 3.42 |
| Concurrent | B | 0.00 | 3.89 |
| Overload | A | 554.08 | 3.84 |
| Overload | B | 409.01 | 3.76 |

The normal workloads did not trigger a slow-consumer outcome.
Condition B measured all ten sequential and concurrent service responses.
It measured 13 service responses from 30 scheduled overload arrivals.
All measured responses started and completed without an incomplete response.
The median maximum write duration ranged from 0.277 to 0.332 milliseconds.
No failed writes occurred in the performance profiles.

The ordinary latency and throughput ranges overlap between conditions.
The results do not show a consistent change from the implementation.
The overload profiles completed different requests and had different queue delays.
Do not use their latency difference as evidence of an improvement.
The run count is small and does not establish cause or statistical significance.

## Limits

The send limit detects blocked service writes.
It does not measure when a person reads response data.
Socket and proxy buffers can accept short responses before a slow reader blocks writes.
The real socket test proves backpressure behavior with a controlled backend.
It does not prove that normal model responses will fill transport buffers.
SGLang received live behavior checks but no paired performance benchmark.
