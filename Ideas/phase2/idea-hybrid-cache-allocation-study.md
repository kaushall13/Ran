# Idea 9. Hybrid cache allocation study

Status: Implemented and measured. All 30 collection tasks completed; the candidate sequence capacity is 32 at 384 churn requests. The user authorized recording software thermal slowdown and software power-cap operation with disclosure while retaining temperature and memory limits and rejecting hardware thermal slowdown. See the [final report](../Metric/idea-9-hybrid-cache-allocation-report.md) and [study manifest](artifacts/idea-9-cache-allocation-d6d0301b63ae/study.json).
Plan date: 2026-11-04.
Review date: 2026-11-04. The measurement design and collection bounds below include the review corrections. Live collection completed 2026-11-05.

GPU means graphics processing unit.
KV cache means key-value cache. It stores attention keys and values.
Linear state means recurrent state used by linear-attention layers.
MiB means mebibyte, or 1,048,576 bytes.
GiB means gibibyte, or 1,073,741,824 bytes.
PID means process identifier.
JSON means JavaScript Object Notation.
YAML means YAML Ain't Markup Language.
A/A compares identical settings under two labels.

Flow: Verify cache layout → Separate measurements from estimates → Sweep sequence and context capacity → Check reuse and pressure → Report limits

## Goal

Learn how vLLM allocates device memory across attention cache, linear state, graph buffers, and its reserved cache pool.
Measure active cache use and prefix reuse as separate signals.
Record preemption, waiting, and memory pressure at each capacity point.
Keep performance results observational. Do not promote a setting to the service defaults.
Keep answer quality observational. Require successful delivery and native token usage without an answer-accuracy gate.

## Scope and dependencies

Use Qwen3.5-0.8B, vLLM 0.30.0, one GPU, bfloat16, and compiled execution.
Keep the GPU memory fraction at 0.85 and chunked prefill at 2,048 tokens.
Keep prefix caching enabled with its verified native settings.
Do not change precision, cache policy, cache block size, scheduler policy, or request records.

Require Idea 8 support evidence, a passed pilot, and its hashed native-token workload before live Idea 9 collection.
The startup support probe alone does not create verified token vectors.
Record Idea 8's collection status and any sequencing scope decision in the Idea 9 manifest.
Support and pilot completion do not establish full Idea 8 completion.
Copy the required Idea 8 primer/probe families into this study's immutable inputs.
Recheck their token parity and alignment against each new owned engine.
Treat saved 544-token blocks and four cache groups as historical evidence until a new startup confirms them.

Use the standard 80°C temperature ceiling and strict GPU-memory check for this study.
Require readable online power and GPU memory below 92%.
The user authorized software thermal slowdown and software power-cap operation with disclosure; continue rejecting hardware thermal slowdown.
Do not start a service when any required hardware reading is unavailable.

## Current behavior and required result

| Source | Current behavior | Required result |
|---|---|---|
| `benchmark/capacity.py` | Estimates attention cache and linear state as separate lower bounds. | Reuse both estimates. Keep their methods and limits in the report. |
| `docs/model_memory.md` | Compares estimates with rounded startup allocation values. | Keep estimates separate from measured device and engine values. |
| Idea 6 startup evidence | Records 544-token blocks, four cache groups, and a group-aware token capacity. | Rediscover the layout for each supported Idea 9 startup. |
| `benchmark/runner.py` | Reads engine metrics with a timeout but no response-size bound. | Add a bounded raw reader for both existing snapshots and this study's continuous metrics. |
| `benchmark/prefix_suite.py` | Streams metrics with a size cap and freezes native token vectors during its pilot. | Reuse its bounded transport pattern and verified workload artifacts. |
| `benchmark/capacity_suite.py` | Checks power, GPU state, admission, and run cleanup. | Reuse its safety rules and sampling pattern. |
| `runtimes/settings.py` | Rejects cache-residency metric settings. | Validate the two vLLM-only metric settings below. |
| `runtimes/vllm/serve.py` | Does not add cache-residency flags to the server command. | Map the checked settings to the pinned vLLM flags. |
| `runtimes/vllm/readback.py` | Reads scheduler flags only. | Add a separate readback for cache-metric flags. Preserve its current return shape. |

## What each result means

Keep measured, estimated, and inferred values in separate fields.
Do not add these values as if they formed one exact memory ledger.

| Resource | Evidence | Report as |
|---|---|---|
| Reserved cache pool | Startup logs report available cache budget and allocated cache memory separately. | Reported engine allocation; retain each value's units and rounding. |
| Total device memory | GPU samples report used and total memory. | Device observation; it includes allocations outside the engine. |
| Active cache use | `vllm:kv_cache_usage_perc` reports the cache manager's usage fraction. | Aggregate usage gauge, not per-group block counts. |
| Reusable prefix data | Prefix hit/query counters and eviction-time block lifetime, idle-time, and reuse-gap histograms. | Reuse evidence and completed block lifecycles; exact resident-block count remains unavailable. |
| Attention cache lower bound | `estimate_attention_kv()` uses model dimensions, context, sequence count, and dtype. | Derived lower bound; it excludes block padding and runtime buffers. |
| Linear-state lower bound | `estimate_linear_state()` uses model state dimensions and sequence count. | Derived lower bound; it is not a measured allocator category. |
| Preemption and queue pressure | Native preemption counters, running/waiting gauges, admission samples, and request records. | Direct engine and gateway observations. |

The pinned vLLM block pool places released cached blocks in its free queue.
The usage gauge therefore does not count those idle cached blocks as active use.
The metrics used here expose block lifetimes and reuse gaps when tracked blocks are evicted.
The reuse history retains only the latest four recorded accesses per tracked block.
Allocation creates the lifetime record but does not add a recorded cache access.
Two subsequent cache hits are needed to produce a reuse-gap sample.
Finishing a request does not by itself emit its lifetime or reuse-gap histogram entries.
An idle engine can retain reusable prefixes while its active-usage gauge is zero.
Record exact reusable-block and per-group active-block counts as unavailable in this implementation.
Keep native event streaming and engine patches outside this study.

The native eviction callback also runs when a tracked block without a cached hash is recycled.
Histogram progress therefore proves tracked block recycling, not removal of a specific reusable prefix.
Idle-time samples measure time since the last recorded cache access, or allocation if no access was recorded.
They do not directly measure time since the owning request finished.
Use the isolated retention probe to measure surviving prefix hits separately.

Preserve available budget, allocated pool, graph memory, and device-used memory as separate observations.
GPU samples do not expose the tensor allocator's allocated and reserved byte counters.
Use the resolved attention and recurrent-state dtypes when calling the existing estimate functions.
Label estimates at configured capacity separately from estimates for a workload's requested sequence and token counts.
Neither estimate establishes instantaneous per-group allocation during a sampled engine step.

The model-memory estimate reports 6 full-attention layers and 18 linear-attention layers.
Historical startup logs report four 544-token cache groups and about 3.57 GiB of cache memory.
These values explain the experiment. They do not replace new startup evidence.

## Experiment design

Keep `max_model_len` at 4,096 throughout the study.
Vary requested prompt length to study active context growth independently of the engine's configured context limit.
Vary sequence capacity and offered concurrency together in the capacity sweep.
Report this sweep as resource scaling under increased concurrent load.

A fixed GPU memory fraction does not guarantee an identical allocated cache pool.
Sequence capacity can change startup activation profiling and derived graph capture sizes.
Record those changes instead of attributing every memory difference to recurrent state.

| Sweep | Settings and requested work | Purpose |
|---|---|---|
| Sequence capacity | Engine sequences and client concurrency: 8, 16, and 32. Prompt length: exactly 2,048 tokens. | Observe cache use under concurrent load and record startup pool and graph differences. |
| Actual context length | Engine sequences and client concurrency: 8. Prompt length: exactly 1,024, 2,048, and 3,072 tokens. | Observe attention-cache growth while sequence capacity and the configured context limit stay fixed. |

The shared 8-sequence, 2,048-token workload makes five distinct measurement points across three engine configurations.
Use that shared point as the baseline.
Probe each engine configuration before sending workload requests.
If native support or allocation fails under fixed settings, preserve the technical evidence and skip that configuration.
If power or telemetry blocks startup, keep the point pending and stop live collection.
Startup timeout alone does not establish an unsupported configuration.
Run the context sweep at eight sequences even if a larger configuration is unsupported.

Build exact-length prompts with the local tokenizer and verify every complete prompt through the native tokenizer endpoint.
Make unrelated prompts diverge before the verified first prefix-hash interval.
Use the identical prompt set and request order for the 2,048-token sequence comparisons.
Request 128 output tokens for unique-prompt load and record actual completion counts.
Equal output limits do not guarantee equal generated work.

Run a separate pilot with request counts from the fixed ladder 96, 192, and 384.
Pilot each supported measurement point with a fresh engine for each ladder attempt.
Require positive lifetime-count and reuse-gap-count deltas after the prime/reuse and churn phases.
Use those deltas to establish lifecycle observability rather than comparing cumulative prompt tokens with reported token capacity.
Hybrid groups, checkpoint retention, and padding prevent that token-total comparison from proving cache removal.
Freeze the largest attempted pilot request count for all accepted measurement points.
Cap the chosen count at 384 requests per churn phase.
Keep pilot traffic and prompt families outside measured runs.
If a point exhausts the ladder without lifecycle progress, record its residency limitation.
Require passed lifecycle pilots for both baseline and candidate before repeated lifecycle confirmation.

Use a fresh owned engine and gateway for every measured leg.
Reuse a study-owned compiler-cache directory after the required shapes have warmed.
Send two disjoint warmup requests before recording the first measurement baseline.

| Phase | Work | Required evidence |
|---|---|---|
| Idle baseline | Drain warmup and read settled counters and hardware. | Zero active gateway work and stable identities. |
| Prime and reuse | Send each copied primer A, target B, and target B again sequentially, with 32-token output limits. | Native token parity and two cache-hit accesses to the intended shared blocks before churn. |
| Churn and occupancy | Send the frozen unique-prompt workload at the point's concurrency. | Time series of cache usage, running/waiting requests, GPU memory, and preemptions. |
| Drain and flush | Drain all requests and poll settled native counters. | Block-lifecycle histogram deltas and final idle admission state. |
| Retention probe | Repeat the saved target probes without another primer. | Observed surviving hit tokens, including valid zero hits after eviction. |

Priming before churn allows later eviction events to include the earlier reuse history.
Keep the two warm accesses as separate raw runs with separate settled counter deltas.
Use disjoint prefixes for warmup, churn, and each intended reuse family.
Keep cache-hit counters from primers, churn, and retention probes in separate phase records.
Record running-request gauges alongside cache usage.
Client concurrency is an offered ceiling; report observed occupancy rather than assuming every slot stayed active.
Do not use reuse-probe latency to claim an allocation benefit.

Set admission slots equal to `max_num_seqs` for each point.
Set `max_intake` to twice `max_num_seqs` and `max_queued` to `max_num_seqs`.
Set token reservations to `max_num_seqs * 4096`.
Check that admission limits do not reduce the requested concurrency.
The existing intake limit of sixteen cannot support a thirty-two-slot configuration.

| Bound | Fixed value |
|---|---:|
| Gateway queue allowance | 30 seconds |
| Gateway total request budget | 60 seconds |
| Client request timeout | 90 seconds |
| Ready-leg collection bound | 600 seconds |
| Startup bound | 900 seconds |
| Gateway request cleanup | Existing 5-second configured allowance |
| Owned process cleanup | Existing 10-second TERM grace per process group, followed by KILL and bounded reaping |
| GPU samples | 0.5-second target interval |
| Admission samples | 1-second target interval |
| Power samples | 10-second target interval |
| Engine metric scrapes | 0.5-second target interval; one read at a time |
| Individual local HTTP observation | 2-second total bound |

Keep the existing hardware helper bounds: three seconds per GPU query and five seconds per power query.
Record actual hardware sample cadence; target intervals do not guarantee that sensors return at that rate.

Enable vLLM cache-residency metrics at a fixed sampling rate of 1.0 for every point.
Tracking every allocated block removes random sampling misses from this diagnostic study.
State that full tracking can add host overhead to timing observations.
Keep log statistics enabled.
Record the sampling rate and all raw histogram bucket series.
Distinguish absent series from a present histogram whose count is zero.
Zero histogram progress means no recorded eviction events in that phase, not zero reusable cache data.

Read metric bodies with identity encoding, a one-MiB cap, and a two-second total deadline.
Add one raw-text reader in `benchmark/runner.py`, following the bounded transport pattern in `read_prefix_counters()`.
Use it from both `engine_metrics()` and the new study reader.
Preserve the existing `engine_metrics()` list-or-null return contract.
Use a study-specific parser for the additional series.
Save the raw response and monotonic timestamp with each accepted snapshot.
Select the exact engine and model labels.
Keep counters, gauges, histogram buckets, and creation timestamps distinct.
Accept the histogram `le="+Inf"` label while requiring finite numeric sample values.
Check fixed bucket boundaries, nonnegative bucket deltas, and agreement between `+Inf` and `_count`.

| Native series | Use |
|---|---|
| `vllm:kv_cache_usage_perc` | Aggregate active usage gauge. |
| `vllm:num_requests_running` and `vllm:num_requests_waiting` | Observed engine occupancy and waiting. |
| `vllm:prefix_cache_queries_total` and `vllm:prefix_cache_hits_total` | Local queried and reused token deltas per phase. |
| `vllm:num_preemptions_total` | Engine request preemption delta. |
| `vllm:request_success_total` | Terminal-request progress, summed across the recorded `finished_reason` labels for the owned engine. |
| `vllm:kv_block_lifetime_seconds_*` | Bucket, count, and sum deltas for completed tracked block lifecycles. |
| `vllm:kv_block_idle_before_evict_seconds_*` | Bucket, count, and sum deltas for time since last recorded access. |
| `vllm:kv_block_reuse_gap_seconds_*` | Bucket, count, and sum deltas for retained access gaps. |

Poll final counters at 0.25-second intervals for at most ten seconds after request drain.
Require native request-counter progress and stable final values before accepting phase deltas.
Match terminal-request deltas to the complete isolated phase, including its primers and probes.
Use native token usage to check requests independently of cache-query totals under preemption.
Repeated unchanged scrapes alone do not prove that new request statistics have arrived.
Check metric refresh behavior during the pilot and retain observed scrape gaps.
Label cache-usage maxima as sampled maxima.
If no active metric samples are captured, report occupancy evidence as incomplete.

Run one baseline A/A pair at eight sequences and 2,048 prompt tokens.
Screen the four other measurement points once each.
Select the highest supported capacity above eight sequences for repeatability checks: thirty-two first, then sixteen.
Use the fallback only for a recorded technical support limitation.
An externally blocked thirty-two-sequence attempt does not make sixteen the selected candidate.
Collect three baseline/candidate pairs in A/B, B/A, and A/B order using identical 2,048-token prompts.
If neither larger capacity is supported, report that limit and complete the baseline context observations.
Keep the context sweep exploratory and report each point's actual requested and generated work.
Do not make a speedup claim from these cache-allocation runs.

## Runtime settings and function responsibilities

| Function | Input | Action | Result or failure |
|---|---|---|---|
| `check_engine_settings` | Engine mapping. | Validate `kv_cache_metrics` and `kv_cache_metrics_sample`; reject them for SGLang. | Checked vLLM settings or `ValueError`. |
| `build_server_command` | Checked vLLM settings. | Add `--kv-cache-metrics` and `--kv-cache-metrics-sample` only when configured. | Exact launch command; omitted settings preserve the current command. |
| `read_vllm_cache_metrics_settings` | Owned engine PID and bounded process-command path. | Read both flags and reject missing, duplicate, or invalid values. | Effective cache-metric settings or a clear error. |
| `read_engine_metrics_text` | Benchmark client. | Read identity-encoded metrics within the byte and total-time bounds. | Raw text or null; existing callers retain their missing-metric behavior. |
| `engine_metrics` | Benchmark client. | Call the shared raw reader and retain the current metric-list parser. | Existing finite metric list or null. |
| `load_allocation_study` | YAML path or frozen mapping. | Check exact fields, sweep values, fixed controls, and source paths. | Self-contained workload settings and input hashes. |
| `inspect_cache_layout` | Engine config and owned startup logs. | Read cache groups, block sizes, token capacity, cache-pool bytes, graph bytes, and native source identity. | Proven layout or a saved support limitation. |
| `snapshot_allocation_metrics` | Engine client and expected identity. | Stream bounded raw metrics; check labels, values, histogram structure, and timestamps. | Checked time-series snapshot or an explicit observation failure. |
| `prepare_allocation_study` | Checked inputs and unique artifact root. | Freeze inputs; own support and pilot runs; save the ordered legs and selected request count. | Prepared study or preserved support limitation. |
| `run_allocation_point` | Frozen point, service config, and unique output path. | Start one owned service; run fixed phases; sample hardware and admission; stop owned processes. | Complete run artifacts or preserved partial evidence. |
| `check_allocation_run` | Saved manifest, logs, metrics, samples, and request records. | Check identities, inputs, counters, coverage, cleanup, and classifications. | Valid run summary or explicit failure reasons. |
| `summarize_allocation_study` | Valid run summaries and estimate inputs. | Calculate per-point allocation and pressure summaries without mixing estimates with measurements. | Comparison artifact with direct, derived, proxy, and unavailable fields. |

Use a separate readback function so `read_vllm_scheduler_settings()` keeps its current output.
Support these cache-metric fields through the checked server launcher only.
If direct `load_model()` receives them, reject them instead of silently ignoring them.
Add the same explicit rejection to the direct SGLang loader.
Expose `prepare`, `collect-next`, and `compare` commands through the new study module.
Reuse the existing startup, process ownership, request collection, admission sampling, estimate, and file-lock helpers.
Keep current comparison recipe versions and historical collector contracts unchanged.

## Files

| File | Change |
|---|---|
| `benchmark/cache_allocation_suite.py` | Add the bounded study collector, offline validator, and report builder. |
| `benchmark/runner.py` | Add the shared bounded raw-metric reader and use it for existing metric snapshots. |
| `Ideas/phase2/configs/idea-9-hybrid-cache-allocation.yaml` | Add the five measurement points, pilot ladder, copied Idea 8 source, and fixed collection bounds. |
| `runtimes/settings.py` | Validate the optional vLLM metric settings and SGLang rejection. |
| `runtimes/vllm/serve.py` | Map the metric settings to the pinned server arguments. |
| `runtimes/sglang/serve.py` | Reject cache-metric settings in the direct loader as well as the checked server path. |
| `runtimes/vllm/readback.py` | Add checked cache-metric process readback. |
| `tests/test_cache_allocation_suite.py` | Test configuration, metric parsing, estimates, failure paths, and artifact checks. |
| `tests/test_benchmark.py` | Check bounded metric reads and the existing metric-list return contract. |
| `tests/test_config.py` | Test flag mapping, invalid sample rates, omitted defaults, and SGLang rejection. |
| `tests/test_vllm_readback.py` | Test exact cache-metric flag readback and malformed command lines. |
| `Ideas/phase2/README.md` | Index the plan and later implementation status. |
| `Ideas/Metric/idea-9-hybrid-cache-allocation-report.md` | Add after implementation and measurement. |
| `Ideas/change_docs/idea-9-hybrid-cache-allocation.md` | Add after implementation; record exact files and verification. |
| `Ideas/change_docs/README.md` | Index the completed change note. |

Save manifests, startup logs, samples, requests, and comparisons under `Ideas/phase2/artifacts/idea-9-cache-allocation-<id>/`.
Keep reports in `Ideas/Metric/` and implementation notes in `Ideas/change_docs/`.

## Tests and live checks

Run tests before live collection.

| Check | Required result |
|---|---|
| Settings tests | Reject invalid booleans, sample rates, and non-vLLM use. Preserve commands when fields are omitted. |
| Readback tests | Accept one exact flag pair. Reject missing, duplicate, malformed, or oversized process arguments. |
| Admission tests | Build valid 8-, 16-, and 32-slot settings with matching intake and reservation limits. |
| Metric parser tests | Check exact series, histogram buckets, labels, resets, duplicate samples, missing series, and known zero counts. |
| Observation tests | Reject oversized, compressed, stalled, or delayed metric responses. Preserve phase identity and observed cadence. |
| Lifecycle tests | Require two hits before churn. Model allocation, touch, and recycling separately; check aggregate histogram limits. |
| Workload tests | Check exact native lengths, pairwise prefix separation, identical sequence-comparison cases, and bounded pilot selection. |
| Study tests | Require the Idea 8 passed pilot and workload hash. Select sixteen only when thirty-two is unsupported. |
| Failure classification tests | Keep hardware outages pending. Require technical evidence before classifying a capacity as unsupported. |
| Compatibility tests | Preserve historical metric-list output and missing-value behavior. Reject new fields in both direct engine loaders. |
| Allocation summary tests | Keep estimates, proxies, measured bytes, and unknowns in separate fields. |
| Artifact checks | Require input hashes, owned identities, full request/sample coverage, known cleanup, and safe boundaries. |

For live support, require online power, known GPU memory and temperature, inactive thermal throttling, and clean process ownership.
Verify that every point reports the expected cache-metric flags and sample rate.
Verify that startup evidence names every cache group and reports group-aware capacity.
Record resolved scheduler limits, attention/state dtypes, graph capture sizes, activation profiling, and native source hashes.

For live collection, use one engine at a time.
Capture engine metrics before and after each phase.
Capture GPU and admission samples at the existing bounded intervals.
Require complete requests and native token parity.
Record actual completion tokens and every preemption.
Treat cache eviction and request preemption as separate observations.
Known zero preemptions remain a valid result; inducing preemption is not an acceptance requirement.
Stop a run when power, GPU telemetry, thermal state, memory, identity, or cleanup evidence becomes unsafe or unknown.

## Failure and compatibility rules

Preserve failed startups and partial runs under unique attempt directories.
Use only the predeclared pilot ladder and supported-capacity fallback.
Do not change memory fraction, graph mode, sampling rate, or request budgets to rescue a failed point.
Do not treat a device memory sample as the engine cache-pool size.
Do not convert aggregate usage into per-group block counts.
Do not report the linear-state lower bound as an observed allocation.
Do not report exact reusable-block counts unless native evidence supports that count.
Keep omitted cache-metric settings backward compatible with current launches.
Keep cache allocation work outside the service request path.

## Completion criteria

Complete offline tests and record their exact command and result.
Save the support result for every unique setting.
Collect the baseline control and every supported screening point.
Collect three confirmation pairs when a larger capacity and the lifecycle pilot are supported.
Otherwise, close the study with an explicit support or observability limitation.
Leave incomplete live measurements pending when power, telemetry, or another external condition prevents collection.
Preserve each direct metric, lower-bound estimate, proxy, and unavailable value in separate fields.
Pass input, identity, safety, raw-coverage, counter, and cleanup checks for every accepted run.
Document unsupported settings and the exact reusable-block observability limit.
Write the final report and implementation change note.
Do not recommend a production setting from this study.

## Review corrections

| Original weakness | Correction |
|---|---|
| Configured context and actual prompt length changed together. | Fix the engine context limit and sweep exact native prompt lengths. |
| Reuse probes ran after churn without a later eviction phase. | Prime, record two cache hits, and then churn to emit lifecycle histograms. |
| The thirty-two-slot point inherited an intake limit of sixteen. | Specify intake, queue, slot, and token limits together. |
| The existing generic metric reader was described as size bounded. | Add one bounded raw reader for historical snapshots and the new study parser. |
| Cumulative prompt tokens were assumed to prove cache eviction. | Require native histogram progress during a bounded pilot. |
| Startup support was assumed to provide frozen token vectors. | Require the passed Idea 8 pilot and hashed workload. |
| An unsupported thirty-two-sequence point could block all confirmation. | Predeclare the sixteen-sequence fallback and limited completion rules. |
| Fixed memory fraction implied a fixed cache pool. | Record activation, graph, and pool allocation differences at each startup. |
| Histogram progress was treated as proof of a specific prefix eviction. | Report aggregate block recycling and measure prefix survival with separate hit counters. |
| Process cleanup was assigned the gateway's five-second allowance. | Keep the existing ten-second process-group grace and bounded reaping. |
| A startup failure could be mistaken for unsupported engine capacity. | Distinguish technical support failures from pending external hardware conditions. |

## Source notes

The installed vLLM 0.30.0 source is the authority for current behavior.
The [hybrid cache design](https://docs.vllm.ai/en/v0.30.0/design/hybrid_kv_cache_manager/) describes cache groups and hybrid allocation.
The [metrics reference](https://docs.vllm.ai/en/v0.30.0/usage/metrics/) lists cache usage and sampled block-residency metrics.
The [serve CLI reference](https://docs.vllm.ai/en/v0.30.0/cli/serve/) documents `--kv-cache-metrics` and its sampling rate.
Hash the installed source files used to confirm metric semantics.
Check `v1/core/kv_cache_metrics.py`, `v1/core/block_pool.py`, and `v1/metrics/loggers.py` for lifecycle and metric behavior.
Check `benchmark/prefix_suite.py` for pilot-produced workload hashes and bounded metric transport.
Check `inference/concurrency.py` for the required relationship between intake and active slots.
