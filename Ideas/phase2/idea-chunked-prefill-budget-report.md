# Idea 7. Chunked-prefill budget tuning

Status: Code implemented. Live measurement blocked by the GPU safety gate.
Implementation date: 2026-11-04.

GPU means graphics processing unit. p50 and p90 are the 50th and 90th percentiles.

## Result

The implementation adds checked vLLM chunked-prefill settings, live command-line readback, a mixed-arrival collector, and version 3 controlled comparisons.

The pinned vLLM resolver confirmed the requested scheduler settings for all four budgets. Startup probes did not launch an engine. They stopped before launch because GPU telemetry reported an active thermal-throttle indicator.

No prompt or decode workload ran. No performance result was collected. Unavailable values do not mean zero.

## Support checks

The study used the fixed Idea 6 controls: eight sequences, a 4,096-token context, and 32,768 reserved tokens. Each budget enabled chunked prefill.

| Point | Requested scheduler settings | Resolver | Startup probe |
|---|---|---|---|
| B512 | 8 sequences, 512 tokens, enabled | Resolved exactly | Stopped before launch: active thermal throttle |
| B1024 | 8 sequences, 1,024 tokens, enabled | Resolved exactly | Stopped before launch: active thermal throttle |
| B2048 | 8 sequences, 2,048 tokens, enabled | Resolved exactly | Stopped before launch: active thermal throttle |
| B4096 | 8 sequences, 4,096 tokens, enabled | Resolved exactly | Stopped before launch: active thermal throttle |

The host sample recorded online power and an NVIDIA GeForce RTX 4060 Laptop GPU. It recorded 45°C, 0 of 8,188 MiB used, and an active thermal-throttle indicator. The plan requires an inactive throttle indicator even below its temperature limit.

Each probe saved its requested configuration, startup failure, and cleanup record. No owned process started. GPU sampling did not start because the preflight gate failed.

See the [study index](../phase2/artifacts/idea-7-prefill-20261104/study.json) and the per-point scheduler and startup evidence under [the Idea 7 artifacts](../phase2/artifacts/idea-7-prefill-20261104/).

## Measurements

| Planned observation | Result |
|---|---|
| Native prompt counts and context fit | Not collected |
| Decode and long-prompt overlap | Not collected |
| Long-prompt first-output p50 and p90 | Not collected |
| Decode maximum chunk-gap p50 and p90 | Not collected |
| Decode completion latency | Not collected |
| Active-wave and suite-wall output throughput | Not collected |
| Prefix-cache and preemption deltas | Not collected |
| Admission samples and measured GPU samples | Not collected |
| B2048 A/A, budget screening, and confirmation pairs | Not run |
| Historical regression suite at a retained budget | Not run |

Screening did not run. No alternative was selected, so no comparison recipe was created. The current artifacts do not establish that any budget is unsupported or faster.

## Verification

The focused implementation command passed 90 tests:

    .venv/bin/python -m pytest -p no:cacheprovider tests/test_config.py tests/test_vllm_readback.py tests/test_compiled_execution.py tests/test_prefill_suite.py tests/test_controlled_comparison.py tests/test_capacity_suite.py -q

The separate load-generator tests passed 14 tests.

The historical async suite check did not finish. The targeted successful-suite test remained in its event loop, so I interrupted it. The stress-suite check also stopped producing progress, so I interrupted it. Neither interrupted check counts as a pass.

## Follow-up

Rerun the four startup probes after GPU telemetry reports no active throttle. Then calibrate overlap, collect the B2048 A/A control, screen supported budgets, and complete paired confirmation. Keep the current safety limits and fixed settings.
