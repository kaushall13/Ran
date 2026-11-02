# Ideas 2 and 3 report: Checked settings and controlled comparisons

Report date: 2026-11-02.

GPU means graphics processing unit.
JSON means JavaScript Object Notation.
HTTP means Hypertext Transfer Protocol.

## What was implemented

The launcher now checks engine setting types and the pinned runtime version.
Its `--check` option prints the selected settings and generated command without starting the model.
The comparison tool prepares leg-owned service and engine configurations beneath `Ideas/phase2/`.
It collects the existing benchmark suite from an operator-started service.
It checks service readiness, idle state, engine identity, power, and temperature.
It compares saved pairs through the existing suite compatibility code.
The A/A mode uses one pair and requires identical configurations.
Treatment mode accepts only a declared `enforce_eager` change and plans three pairs.
Model answer quality remains an observation; it does not block collection.

## Verification

- Before the final validation hardening, the focused settings, collector, benchmark, and quality regression suite passed: **105 passed**.
- After hardening, the settings and collector test files passed: **19 passed**.
- A post-hardening rerun of the time-based benchmark suite did not finish within 30 seconds and was interrupted; its result is unknown.
- `scripts/serve.py --check` reported vLLM 0.30.0 and the expected Qwen3.5-0.8B command.
- The prepare command created a valid A/A campaign and saved both leg configurations.
- A five-file local Markdown link and code-fence check passed.
- Prepared campaign: [controlled-comparison-dd73ad75fd33401a8d96d9700b9c26a3](../phase2/artifacts/controlled-comparison-dd73ad75fd33401a8d96d9700b9c26a3/manifest.json).

## A/A control results

Both legs used the same vLLM 0.30.0, Qwen3.5-0.8B, bfloat16, and eager settings.
Each leg used a fresh engine instance that remained stable during collection.
All ten normal cases completed in both sequential and concurrent profiles.
The overload profile retained queue-full and timeout outcomes instead of treating them as completed work.

| Profile | Total p50 A → B (ms) | First output p50 A → B (ms) | Requests/s A → B | Output tokens/s A → B |
|---|---:|---:|---:|---:|
| Sequential | 1347.43 → 1213.92 (-9.91%) | 143.47 → 97.26 (-32.21%) | 0.396 → 0.395 (-0.26%) | 32.05 → 31.97 (-0.26%) |
| Concurrent | 1749.15 → 1409.37 (-19.43%) | 124.20 → 130.68 (+5.21%) | 0.653 → 0.720 (+10.33%) | 54.90 → 60.57 (+10.33%) |
| Overload | 1759.09 → 1511.25 (-14.09%) | 714.09 → 443.83 (-37.85%) | 0.863 → 1.596 (+85.00%) | 47.23 → 58.56 (+23.99%) |

The sequential legs each completed 10 requests and 809 output tokens.
The concurrent legs each completed 10 requests and 841 output tokens.
Overload completed 12 of 30 requests in A (6 queue-full, 12 timeout) and 13 of 30 in B (4 queue-full, 13 timeout).
The corresponding output totals differed, 657 tokens in A and 477 in B.
Overload rate changes therefore include differences in completed work and queue outcomes.

The comparison is structurally valid with no setting changes.
Power stayed online; sampled temperatures ranged from 52 to 55 degrees Celsius, with no thermal throttle reported.
This single A/A pair measures the collection process and run-to-run variation.
It does not demonstrate a performance improvement or regression.
The full raw evidence is in the [campaign manifest](../phase2/artifacts/controlled-comparison-dd73ad75fd33401a8d96d9700b9c26a3/manifest.json) and [comparison output](../phase2/artifacts/controlled-comparison-dd73ad75fd33401a8d96d9700b9c26a3/comparison.json).

## Limits

The launcher check verifies the local argument mapping and installed runtime version.
The engine still validates its arguments when it starts.
The collector does not own service startup or shutdown.
The campaign used the saved leg commands and restarted both services between legs.
Clock and memory samples can miss short events.
Operating-system file-cache state remains uncontrolled.
The collector supports vLLM for its initial A/A control.
It does not add SGLang experiment settings.

Model quality is recorded separately.
The saved Idea 1 baseline remains 27/36 and does not block these learning experiments.
