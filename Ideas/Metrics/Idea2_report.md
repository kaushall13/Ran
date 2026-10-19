# Idea 2 benchmark report

Date: 2026-10-19.
This report replaces the earlier Idea 2 benchmark report.

## Purpose

This report compares the ten-case benchmark before and after token-aware admission.
The run used one model, one service process, one graphics processing unit (GPU), and one engine.

The p10, p50, and p90 values are the 10th, 50th, and 90th percentiles.
The tables use milliseconds (ms) for time.
MiB means 1,048,576 bytes.

## Conditions and method

Condition A used source revision 012e851, before Idea 2.
It measured the Idea 1 service without token counting or token admission.
Token-count measurements for A are unavailable.

Condition B used Idea 2 with an 8,192-token budget.
This budget equals two requests multiplied by the 4,096-token context limit.
It measured token counting with little token pressure.

Condition C used the same code with a 6,144-token budget.
This condition measured the configured token-admission policy.

Each complete pass ran all three conditions once.
Each condition ran the fixed ten cases in sequential, concurrent, and overload profiles.
Each profile ran once per pass.
The overload profile scheduled 30 requests.
Each condition therefore has three separate suite records and three observations per profile.

The run orders were A-B-C, then B-C-A, then C-A-B.
Each condition held each position once.
The benchmark used Qwen3.5-0.8B and vLLM 0.30.0.
The device was an RTX 4060 Laptop GPU with 8,188 MiB of memory.
The engine stayed running between conditions.
The gateway restarted when the condition changed.
The engine cache stayed warm and accumulated across conditions.
All nine pairwise condition comparisons passed the compatibility check.

The varied order reduces simple position bias.
It does not remove cache carryover, time drift, or thermal effects.
Three passes provide exploratory evidence.
They do not establish statistical significance or prove a cause.

## Results across three passes

Each table value is the median of three suite values.
Values in parentheses show the lowest and highest suite values.
Latency rows show the run-level p50.
Read the linked suite reports for p10 and p90 latency values and full per-run records.

| Profile | Condition | Requests per second | Total p50 ms | First output p50 ms | Completed overload requests |
|---|---|---:|---:|---:|---:|
| Sequential | A | 0.397 (0.388–0.410) | 1,238.8 (1,114.9–1,262.6) | 95.2 (90.9–108.5) | Not applicable |
| Sequential | B | 0.402 (0.381–0.406) | 1,181.9 (1,176.1–1,278.5) | 98.4 (92.5–103.9) | Not applicable |
| Sequential | C | 0.399 (0.364–0.403) | 1,152.6 (1,137.3–1,164.3) | 94.7 (92.8–99.0) | Not applicable |
| Concurrent | A | 0.689 (0.649–0.701) | 1,712.5 (1,701.6–1,728.9) | 122.2 (122.1–126.4) | Not applicable |
| Concurrent | B | 0.679 (0.657–0.699) | 1,622.4 (1,602.2–1,763.0) | 120.1 (116.6–132.3) | Not applicable |
| Concurrent | C | 0.664 (0.644–0.666) | 1,630.9 (1,622.8–1,775.0) | 139.0 (127.3–144.2) | Not applicable |
| Overload | A | 1.763 (1.497–1.800) | 1,749.0 (1,410.0–1,785.9) | 699.6 (522.9–736.0) | 13, 13, 13 of 30 |
| Overload | B | 1.726 (1.482–1.771) | 1,789.9 (1,288.1–2,026.5) | 739.4 (417.3–884.7) | 12, 13, 11 of 30 |
| Overload | C | 1.787 (0.745–1.787) | 1,745.9 (1,495.0–2,302.5) | 693.7 (610.4–1,156.0) | 13, 13, 11 of 30 |

The overload failures were queue-full and queue-timeout outcomes.
The raw records preserve each status and reason.
Do not compare overload latency without also reading its completion counts.

## Token-count cost and parity

Each value below is the median of the three run-level percentiles.
Normal profiles counted 10 of 10 attempts in every B and C pass.
Overload profiles counted 30 of 30 attempts in every B and C pass.
Every completed request with both counts had matching admission and engine prompt counts.
There were zero count mismatches.
Condition A did not collect token-count data.

| Profile | Condition | Count p10 / p50 / p90 ms |
|---|---|---:|
| Sequential | B | 2.07 / 3.03 / 6.80 |
| Sequential | C | 1.89 / 3.33 / 6.68 |
| Concurrent | B | 2.14 / 3.80 / 7.53 |
| Concurrent | C | 2.28 / 3.39 / 7.06 |
| Overload | B | 2.21 / 3.73 / 7.57 |
| Overload | C | 2.19 / 3.36 / 7.14 |

The sequential B count p90 ranged from 6.70 to 18.51 ms.
This range includes one slow count sample.
The full range for each profile is in the run reports.

## Hardware and limits

Sampled maximum device memory ranged from 5,881 to 5,889 MiB.
Sampled maximum temperature ranged from 54 to 57 degrees Celsius.
Sampled maximum power ranged from 23.29 to 49.46 watts.
Sampled maximum utilization ranged from 40 to 77 percent.
These values are observed sample maxima, not continuous device peaks.
Exact token-reservation peaks were not sampled for each gateway process.
Do not infer those peaks from request totals.

The engine cache stayed warm across all conditions.
Each profile also used its own warmup.
The run order rotated, but cache state did not reset.
The overload profile had wide variation, especially in C.
This experiment does not show a consistent performance gain.
It confirms native count coverage and parity for B and C.
It also measures token-count time on this hardware.

## Run records

Each suite record contains one repeat for each profile.
Each report links to its suite data, request records, manifests, and hardware samples.

| Pass | Order | A: source baseline | B: nonbinding budget | C: 6,144-token budget |
|---|---|---|---|---|
| 1 | A-B-C | [A report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/a877d8f1d18148fe8de151c061fcb3f4/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/a877d8f1d18148fe8de151c061fcb3f4/suite.json) | [B report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/3b11d3f7114b4eb989b4874edf55f6bd/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/3b11d3f7114b4eb989b4874edf55f6bd/suite.json) | [C report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/86c4dd5cced74e67bf744c929ca6337f/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/86c4dd5cced74e67bf744c929ca6337f/suite.json) |
| 2 | B-C-A | [A report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/d0cb111fa140423a9baf107a61df9e63/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/d0cb111fa140423a9baf107a61df9e63/suite.json) | [B report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/0a314efa28104cfcacfc42075993b13a/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/0a314efa28104cfcacfc42075993b13a/suite.json) | [C report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/1fdd2aeb1aa540f2bf899d670d80e045/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/1fdd2aeb1aa540f2bf899d670d80e045/suite.json) |
| 3 | C-A-B | [A report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/028abeede86445da8c3393b426d9ef7c/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/028abeede86445da8c3393b426d9ef7c/suite.json) | [B report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/2f8e47d55af34f839bb2525622eaa045/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/2f8e47d55af34f839bb2525622eaa045/suite.json) | [C report](../../results/idea-benchmark/idea2-varied/20261019-01/runs/9a6f2014237b4e3e9c2cd82cf49bde6f/report.md) · [suite](../../results/idea-benchmark/idea2-varied/20261019-01/runs/9a6f2014237b4e3e9c2cd82cf49bde6f/suite.json) |
