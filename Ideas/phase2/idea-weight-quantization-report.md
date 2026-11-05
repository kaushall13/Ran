# Idea 11. Supported weight-quantization experiment

Status: Implementation, checkpoint preparation, support probes, and paired collection completed.

Study: `20261105-local`.
Artifacts: `/home/hiccup/codes/Ran/Ideas/phase2/artifacts/idea-11-quantization-20261105-local`.
Checkpoint preparation: `prepared`.
Baseline support: `supported`.
Candidate support: `supported`.
Performance collection: `completed`.
Quality observation: `completed`.

## Scope

The experiment uses symmetric INT4 W4A16 RTN weights, group size 128, on 96 text projection matrices.
Calibration is not used. Activations remain BF16. The source checkpoint stays unchanged.
The generic controlled-comparison model identity rule remains strict.

## Support evidence

| Condition | State | Reason |
|---|---|---|
| Baseline | supported | Evidence saved; no blocking reason. |
| Candidate | supported | Evidence saved; no blocking reason. |
Pinned serving runtime: vLLM 0.30.0, PyTorch 2.13.0, Transformers 5.18.0, compressed-tensors 0.17.0.
Candidate backend evidence: compressed-tensors=True, WNA16=True, Marlin=True.
Preparation environment: /home/hiccup/codes/Ran/.venv-quantization/bin/python; compressed-tensors 0.20.1, llmcompressor 0.15.0, safetensors 0.8.0, torch 2.13.0, transformers 5.18.0.
Source checkpoint: `/home/hiccup/codes/Ran/models/qwen/qwen3.5-0.8b`.

## Results

Source snapshot: 1,769,983,935 bytes across files; candidate checkpoint: 1,312,356,284 bytes across files.
Safetensors tensor payloads: 1,746,882,752 source bytes and 1,289,279,168 candidate bytes.
The 96 selected matrices start at 616,562,688 bytes; their packed values, scales, and shape metadata use 158,959,104 bytes.
All 392 retained non-target tensors match source values. Preparation took 30.0 seconds; the source checkpoint was not modified.

The collector completed one A/A control and three varied-order A/B pairs.
Compiler caches were isolated by condition and reused across legs; the first leg includes cache warmup, and startup-to-ready times are reported separately.
All values are observations from these runs. They do not establish a production speedup.

| Cell | Pair | Equal generated work | Matched cases | Observed total-latency change | Matched-work total-latency change | Matched-work request-rate change | Matched-work output-token-rate change | Cache isolation |
|---|---|---:|---:|---:|---:|---:|---:|---|
| sequential-decode | control | True | 24 | -1.2% | -1.2% | +1.8% | +1.8% | confirmed_zero_hits |
| sequential-decode | pair-1 | True | 24 | -19.3% | -19.3% | +24.6% | +24.6% | confirmed_zero_hits |
| sequential-decode | pair-2 | True | 24 | -20.4% | -20.4% | +25.4% | +25.4% | confirmed_zero_hits |
| sequential-decode | pair-3 | True | 24 | -20.2% | -20.2% | +25.4% | +25.4% | confirmed_zero_hits |
| **sequential-decode median/range** | 3 A/B pairs | — | — | — | -20.2% (-20.4% to -19.3%) | +25.4% | +25.4% | confirmed_zero_hits |
| concurrent-decode | control | True | 32 | +0.2% | +0.2% | -0.2% | -0.2% | confirmed_zero_hits |
| concurrent-decode | pair-1 | True | 32 | -17.9% | -17.9% | +21.6% | +21.6% | confirmed_zero_hits |
| concurrent-decode | pair-2 | True | 32 | -27.0% | -27.0% | +31.1% | +31.1% | confirmed_zero_hits |
| concurrent-decode | pair-3 | True | 32 | -17.2% | -17.2% | +20.7% | +20.7% | confirmed_zero_hits |
| **concurrent-decode median/range** | 3 A/B pairs | — | — | — | -17.9% (-27.0% to -17.2%) | +21.6% | +21.6% | confirmed_zero_hits |
| concurrent-prefill | control | True | 16 | -3.5% | -3.5% | +4.3% | +4.3% | confirmed_zero_hits |
| concurrent-prefill | pair-1 | True | 16 | -1.4% | -1.4% | +2.4% | +2.4% | confirmed_zero_hits |
| concurrent-prefill | pair-2 | True | 16 | -2.4% | -2.4% | +2.7% | +2.7% | confirmed_zero_hits |
| concurrent-prefill | pair-3 | True | 16 | -2.8% | -2.8% | +4.4% | +4.4% | confirmed_zero_hits |
| **concurrent-prefill median/range** | 3 A/B pairs | — | — | — | -2.4% (-2.8% to -1.4%) | +2.7% | +2.7% | confirmed_zero_hits |

### Pair-start operating conditions

| Pair | First leg and temperatures | Second leg and temperatures | Start-temperature delta | Software slowdown / power cap at starts |
|---|---|---|---:|---|
| control | baseline leg 1: GPU 46.0°C / host 47.0°C | baseline leg 2: GPU 49.0°C / host 50.0°C | 3.0°C | (False, False) / (False, False) |
| pair-1 | baseline leg 3: GPU 57.0°C / host 57.0°C | candidate leg 4: GPU 60.0°C / host 60.0°C | 3.0°C | (False, False) / (False, False) |
| pair-2 | candidate leg 5: GPU 59.0°C / host 60.0°C | baseline leg 6: GPU 56.0°C / host 56.0°C | 3.0°C | (False, False) / (False, False) |
| pair-3 | baseline leg 7: GPU 57.0°C / host 58.0°C | candidate leg 8: GPU 58.0°C / host 58.0°C | 1.0°C | (True, True) / (True, True) |

### Cache and device memory

| Cell | Condition | Startup-to-ready seconds | KV tokens | GPU blocks | KV dtype | Recurrent state dtype | Model-load memory | Peak device memory | GPU/host temperature range | Software slowdown / power-cap samples | GPU/host clock-event masks |
|---|---|---:|---:|---|---|---|---:|---:|---|---:|---|
| sequential-decode | baseline | 87.9 median; 67.9–212.1 range | 167936 | 574 | auto | float32 | 1.72 GiB | 5798 MiB peak | 55–67°C / 56–68°C | 493/493 / 493/493 | 0x0000000000000024 × 493 / 0x0000000000000024 × 493 |
| sequential-decode | candidate | 91.9 median; 76.7–173.8 range | 188123 | 643 | auto | float32 | 1.3 GiB | 5729 MiB peak | 58–66°C / 58–66°C | 236/236 / 236/236 | 0x0000000000000024 × 236 / 0x0000000000000024 × 236 |
| concurrent-decode | baseline | 87.9 median; 67.9–212.1 range | 167936 | 574 | auto | float32 | 1.72 GiB | 5874 MiB peak | 64–67°C / 62–68°C | 101/101 / 101/101 | 0x0000000000000024 × 101 / 0x0000000000000024 × 101 |
| concurrent-decode | candidate | 91.9 median; 76.7–173.8 range | 188123 | 643 | auto | float32 | 1.3 GiB | 5785 MiB peak | 62–67°C / 63–67°C | 51/51 / 51/51 | 0x0000000000000024 × 51 / 0x0000000000000024 × 51 |
| concurrent-prefill | baseline | 87.9 median; 67.9–212.1 range | 167936 | 574 | auto | float32 | 1.72 GiB | 5952 MiB peak | 62–74°C / 63–75°C | 20/20 / 20/20 | 0x0000000000000024 × 20 / 0x0000000000000024 × 20 |
| concurrent-prefill | candidate | 91.9 median; 76.7–173.8 range | 188123 | 643 | auto | float32 | 1.3 GiB | 5883 MiB peak | 66–73°C / 64–74°C | 12/12 / 12/12 | 0x0000000000000024 × 12 / 0x0000000000000024 × 12 |

Matched-work changes use only requests with equal prompt and generated-token counts in both conditions.
Observed changes retain the complete request set and may reflect different output lengths.
A cache result of `unverified` means the native counter evidence was missing or inconsistent.

Fresh 36-answer collection completed in both conditions.
Fresh scores: baseline 27/36, candidate 21/36.
The historical Idea 1 baseline of 27/36 remains context; quality is observational here.
Strict comparison flags: `['baseline_quality_failed', 'candidate_quality_failed']`.
Answer transitions: 6.
Changed answers: 9.
The two absolute quality-failure flags remain observations.

## Conditions and limits

The approved policy allows software thermal slowdown and software power-cap operation with disclosure.
The study rejects hardware thermal slowdown and requires online power, temperature at most 80°C, and GPU memory below 92%.
A missing preparation dependency or telemetry source leaves support unverified or pending.
It does not establish that the format is unsupported by the pinned runtime.

## Raw evidence

- Study manifest: `/home/hiccup/codes/Ran/Ideas/phase2/artifacts/idea-11-quantization-20261105-local/study.json`
- Frozen inputs: `/home/hiccup/codes/Ran/Ideas/phase2/artifacts/idea-11-quantization-20261105-local/inputs`
- Preparation records: `/home/hiccup/codes/Ran/Ideas/phase2/artifacts/idea-11-quantization-20261105-local/preparation`
- Support and quality attempts: `/home/hiccup/codes/Ran/Ideas/phase2/artifacts/idea-11-quantization-20261105-local/support`
- Performance attempts: `/home/hiccup/codes/Ran/Ideas/phase2/artifacts/idea-11-quantization-20261105-local/performance`
- Rebuilt raw comparison: `/home/hiccup/codes/Ran/Ideas/phase2/artifacts/idea-11-quantization-20261105-local/performance/attempt-734f10be7b1e434d903c89b5ff0f5b67/comparison.json`
- Generic model-identity checks: unchanged.
