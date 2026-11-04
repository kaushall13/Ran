# Idea 8. Controlled prefix-cache reuse

Status: Scope decision recorded; live support and cache measurements not collected because current power and GPU telemetry are unavailable.
Historical blocked study: [idea-8-prefix-20261104-878a4130c4ae](../phase2/artifacts/idea-8-prefix-20261104-878a4130c4ae/study.json).

GPU means graphics processing unit.
The key-value (KV) cache stores attention keys and values.
The p50 and p90 values are the 50th and 90th percentiles.

## Implementation

The collector uses native vLLM token IDs and local prefix-cache counters.
It keeps primers, probes, warmups, and raw request runs in separate records.
It starts one owned engine and gateway for each condition leg.
It rejects unsafe hardware, invalid samples, identity changes, and incomplete process cleanup.
It saves failed attempts and stops if the Idea 7 gate remains pending without an explicit scope decision.

## Collection status

Idea 7 gate status: `scope_decision` in the current Idea 8 configuration.
Evidence: the user authorized independent Idea 8 work while Idea 7 confirmation pairs 2 and 3 and its regression remain pending.
This decision clears only the sequencing dependency.
It does not clear hardware preflight checks.

The current read-only preflight could not establish online power, GPU temperature, memory, or thermal status.
Windows interop returned a socket error, and WSL NVML reported GPU access blocked by the operating system.
No Idea 8 service or workload started after this preflight.
See the saved [preflight evidence](../phase2/artifacts/idea-7-prefill-20261104/support/thermal-scope-20261104/current-preflight-20261104-1028/preflight.json).
The study uses an 85°C temperature ceiling and retains its memory and hardware-throttle stops.

## Telemetry interpretation correction

NVIDIA defines T.Limit as a margin below maximum operating temperature, not an absolute temperature.
The earlier interpretation of the 43°C T.Limit reading as a temperature cap was incorrect.
Paired idle checks found persistent disagreement: WSL reported thermal slowdown in every sample.
Windows reported the event in 3 of 12 samples, then in 0 of 18 later samples.
The revised collector uses Windows thermal status and WSL numeric measurements.
Two startup attempts detected active host events after service launch and cleaned up before readiness.
An idle capture confirmed three active software thermal events in 30 samples; memory temperature was unavailable.
These telemetry and startup checks are historical evidence from earlier runs.
They do not describe current host state.
No cache support probe, tokenization request, pilot, or measured workload has run for Idea 8.
See the [paired telemetry evidence](../phase2/artifacts/idea-7-prefill-20261104/support/B2048/recheck-20261104-0657/telemetry-cross-check.json), [follow-up evidence](../phase2/artifacts/idea-7-prefill-20261104/support/B2048/recheck-20261104-0725/telemetry-cross-check-2.json), and [latest startup evidence](../phase2/artifacts/idea-7-prefill-20261104/support/B2048/startup-wsl-numeric-host-thermal-20261104-0743/startup.json).
Study artifact: Ideas/phase2/artifacts/idea-8-prefix-20261104-878a4130c4ae/study.json.
Cache support probe status: not collected.
Pilot status: not collected.

Idea 7 confirmation and regression remain incomplete.
Idea 8 support, tokenization, and GPU work remain pending the current hardware preflight.

## Verification

The focused prefix suite passed 13 tests.
The combined prefix, capacity, prefill, startup, comparison, load-generator, and readback suite passed 100 tests.
The earlier preparation command saved a blocked manifest before service startup.
The current configuration now records the scope decision for a new study attempt.

Tests and performance results are separate evidence.
No missing measurement is recorded as zero.
