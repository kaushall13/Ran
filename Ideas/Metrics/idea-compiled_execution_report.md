# Idea 4 report: Compiled execution and CUDA graph replay

Implementation date: 2026-11-02.
Status: Completed. Compilation, graph capture, replay, and all six performance legs were verified.

GPU means graphics processing unit. CUDA is NVIDIA's GPU programming platform.
vLLM is the selected inference engine.
The key-value (KV) cache stores attention keys and values.

## Result

With vLLM 0.30.0 and Qwen3.5-0.8B on the RTX 4060 Laptop GPU, disabling `enforce_eager` enabled vLLM compilation and `FULL_AND_PIECEWISE` CUDA graphs. The compiled request trace recorded 255 `cudaGraphLaunch` calls during a 256-token long-decode request; the eager trace recorded none. The same compiled setting improved concurrent output-token throughput in each of three pairs, with a median increase of 182.2% and an observed range of 178.8% to 184.3%.

This is an exploratory measurement of the combined compile-and-graph setting. It does not split their individual effects or establish a result for other models, GPUs, or workloads.

## Experiment

| Item | Value |
|---|---|
| Model | Local Qwen3.5-0.8B, bfloat16 |
| Engine | vLLM 0.30.0 |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8,188 MiB |
| A | `enforce_eager: true`; observed compilation and graph modes `NONE` |
| B | `enforce_eager: false`; observed compile mode `VLLM_COMPILE`, backend `inductor`, graph mode `FULL_AND_PIECEWISE`, capture sizes 1, 2, and 4 |
| Other settings | Same model, dtype, context, capacities, service policy, workload, and benchmark code |
| Order | A1, B1, B2, A2, A3, B3; each leg used a fresh engine and gateway |
| Cache | Separate phase2 cache roots; B compiler artifacts were warmed before performance legs |

The comparison passed raw-evidence validation. Every leg completed all ten cases once in both normal profiles, with known prompt and completion counts and no admission-token parity mismatches. The suite was kept unchanged and ran with its normal warmups and profile order.

## Paired observations

The primary metric was concurrent-profile output tokens per second. Each percentage is `(B - A) / A * 100`; the three-pair range is the minimum to maximum observed change.

| Pair | A output tokens/s | B output tokens/s | Change | Concurrent p50 total latency A → B | Long-decode p50 total latency A → B |
|---|---:|---:|---:|---:|---:|
| 1 | 57.89 | 163.41 | +182.2% | 1,587.8 → 592.8 ms | 8,090.4 → 2,793.5 ms |
| 2 | 57.51 | 160.37 | +178.8% | 1,545.0 → 593.9 ms | 8,182.2 → 2,836.7 ms |
| 3 | 59.58 | 169.40 | +184.3% | 1,533.7 → 570.5 ms | 7,789.9 → 2,725.6 ms |
| Median change | — | — | **+182.2%** (range +178.8% to +184.3%) | **−62.7%** (range −62.8% to −61.6%) | **−65.3%** (range −65.5% to −65.0%) |

Concurrent first-output p50 latency fell by a median 28.4% (range 19.9% to 35.2%). Sequential total-latency p50 fell by a median 60.9% (range 59.0% to 62.9%).

The ten concurrent requests used 10,484 prompt tokens in every leg. They generated 841 completion tokens in each eager leg and 815 in each compiled leg, about 3.1% fewer tokens for B. The long-decode request produced exactly 256 completion tokens in every leg. The throughput difference is much larger than the change in total generated work, while the per-case long-decode comparison also shows lower latency at equal token count.

The five-second overload profile completed 12–13 requests under A and 17–18 under B. It remains secondary evidence because overload arrivals include queue-full and queue-timeout outcomes.

## Startup and memory

| Probe | Launch to readiness | Readiness uncertainty | Cache state | Peak sampled temperature | Peak GPU memory |
|---|---:|---:|---|---:|---:|
| Eager A | 148.3 s | 1 s | New eager cache roots | 66°C | 5,748 MiB |
| Compiled B, fresh cache | 164.8 s | 1 s | New compiler cache roots; compilation took 12.51 s | 66°C | 5,748 MiB |
| Compiled B, reused cache | 58.3 s | 1 s | AOT compiler artifacts loaded; compilation took 0.47 s | 67°C | 5,746 MiB |

Each new compiled process still captured its CUDA graphs. The engine logged 169,691 KV-cache tokens for B versus 171,446 for eager A, a reduction of about 1.0%. The sampled maximum GPU memory across measured legs was 5,908 MiB of 8,188 MiB, and maximum temperature was 63°C. AC stayed online and no active thermal throttle was recorded.

## Execution and smoke evidence

The eager startup log resolved compilation and graph modes to `NONE`. The candidate resolved to `VLLM_COMPILE` with the Inductor backend and `FULL_AND_PIECEWISE` graph mode. Startup logs record successful graph capture. The paired long-decode traces were collected through one NVTX request range each: eager had no graph-launch call, while B had 255. This verifies replay for the profiled decode request; it does not prove graph use for every input shape or batch size.

Both fixed startup smoke requests returned HTTP 200 with 6 prompt tokens and 8 completion tokens. Their saved text begins with the same short `Hello! How` response. Output quality was observational and was not used as a gate.

## Files and evidence

The implementation and plan are listed in [the Idea 4 plan](../phase2/idea-4-compiled-execution-and-cuda-graph-replay.md). Raw profiler traces, startup logs, cache artifacts, smoke output, and the checked comparison are under `Ideas/phase2/artifacts/`.

| Evidence | Location |
|---|---|
| Support checks, tool versions, replay result, and campaign summary | `Ideas/phase2/artifacts/idea-4-evidence-a85aa6846642439ba69f8dffd85ce274/support.json` |
| Saved startup smoke text and usage | `Ideas/phase2/artifacts/idea-4-evidence-a85aa6846642439ba69f8dffd85ce274/smoke-answers.json` |
| Clean eager request trace and CUDA API summary | `Ideas/phase2/artifacts/idea-4-evidence-a85aa6846642439ba69f8dffd85ce274/profiles/A-clean/profile-cdb407ec280d4b568c338139acbbafd6/` |
| Clean compiled request trace and CUDA API summary | `Ideas/phase2/artifacts/idea-4-evidence-a85aa6846642439ba69f8dffd85ce274/profiles/B-clean/profile-66a92bef194e425080df97c9bd3c3c5e/` |
| Six-leg manifest, raw suites, and recomputed comparison | `Ideas/phase2/artifacts/controlled-comparison-9772ccc4a35f47d0a0d26476d330c884/` |

The first Nsight 2025.1.3 attempt was retained as a tool-compatibility failure because that version rejected the process-tree trace option. Nsight 2026.5.1 completed both final captures. A no-space temporary path was used to avoid loader warnings from the Windows install path. The compiled profiler log records an engine-dead message during teardown after the target request, trace, and statistic exports had completed; the saved profile status is complete.

## Verification

- `.venv/bin/pytest -q -p no:cacheprovider tests/test_controlled_comparison.py tests/test_compiled_execution.py` — 17 passed after adding the decode-heavy metric regression check.
- `.venv/bin/pytest -q -p no:cacheprovider tests/test_config.py tests/test_profile_request.py` — 20 passed.
- Focused collector/startup/stress tests passed 29 tests before the final metric-path adjustment. A later combined rerun did not finish, so it is not counted as a pass.
- Live comparison status: `valid: true`, with six distinct engine identities and all normal workload evidence verified from the saved raw runs.

## Limits

Three pairs are exploratory evidence. Compiled execution and graph replay changed together, so their separate contribution is unknown. Performance legs used warmed B compiler artifacts; the fresh-cache and reused-cache startup results are reported separately. One request shape was traced for replay proof. The result does not justify changing the default service configuration.
