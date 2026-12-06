# Single-GPU Inference Lab

Ran studies how to serve one language model on one graphics processing unit (GPU).
We used Qwen3.5-0.8B on an NVIDIA GeForce RTX 4060 Laptop GPU.
We used vLLM for the main service and tested SGLang as an alternate engine in a separate environment.

**Project write-up** · [Single-GPU Inference Service](https://kaushalborkar.vercel.app/blog/single-gpu-inference-service/)

## What we built

The gateway checks requests, controls admission, and delivers the response.
The selected engine schedules tokens, groups active requests through continuous batching, and allocates cache blocks.

- **Request intake.** The gateway limits request body size, upload time, and the number of requests it accepts at intake. [Intake report](Ideas/Metrics/Idea1_report.md)
- **Token-aware admission.** One admission controller bounds active requests and the wait queue. The gateway uses the engine's tokenizer to count prompt tokens. It reserves capacity for prompt tokens and requested output tokens. [Admission report](Ideas/Metrics/Idea2_report.md)
- **Deadlines and cancellation.** The gateway distinguishes queue expiry from execution expiry. If cancellation is uncertain, it retries and holds capacity until the engine confirms cleanup. [Cancellation report](Ideas/Metrics/Idea3_report.md)
- **Streaming and backpressure.** The gateway supports streamed and collected responses. It limits blocked response writes and starts cleanup when a write stalls. [Slow-consumer report](Ideas/Metrics/Idea4_report.md)

## How we measured it

- **Load and latency.** We measured requests sent directly to the engine and through the gateway. We used open-loop load with scheduled arrivals and closed-loop load driven by completions. We also tested overload bursts and recovery. [Benchmark code](benchmark/) · [Stress report](Ideas/Metrics/Idea5_report.md)
- **Request and hardware records.** We recorded time to first output, gaps between streamed chunks, total latency, throughput, and request outcomes. We sampled GPU utilization, memory, temperature, and power during load. [Telemetry code](telemetry/)
- **Controlled comparisons.** Run manifests record the workload, engine settings, and versions. The comparisons also track warmup, cache state, and actual token counts. We used identical-setting control runs to observe variation. [Comparison report](Ideas/phase2/idea-2-3-controlled-comparison-report.md)
- **Request profiling.** Prefill processes the prompt. Decode generates output tokens. We used NVIDIA Nsight Systems to trace short requests, long prefill, long decode, and waits for admission. [Profiling report](Ideas/Metrics/Idea6_report.md)
- **Hardware calibration.** We measured device copy bandwidth and matrix multiplication rates. We used those rates to estimate lower bounds on execution time. [Calibration code](benchmark/hardware.py) · [Capacity model](benchmark/capacity.py)

## Engine and model studies

CUDA is NVIDIA's GPU programming platform.

| Study | What we observed | Report |
| --- | --- | --- |
| Numerical answer quality | The model answered 27 of 36 items correctly across three passes of a fixed 12-prompt set. | [Quality checks](Ideas/Metrics/numerical-answer-quality-report.md) |
| Compiled execution and CUDA graph replay | The trace confirmed graph replay. The combined setting increased concurrent throughput in all three pairs on the tested workload. | [Compiled execution](Ideas/Metrics/idea-compiled_execution_report.md) |
| Sequence capacity and token budgets | Eight active sequences improved throughput over two. A larger token reservation budget improved throughput further at eight sequences on the tested workload. | [Capacity tuning](Ideas/phase2/idea-6-capacity-tuning-report.md) |
| Chunked prefill | Four iteration budgets showed a trade-off between long prompts' first-output latency and gaps between streamed chunks. One of three planned confirmation pairs completed. | [Prefill budget](Ideas/phase2/idea-chunked-prefill-budget-report.md) |
| Prefix-cache reuse | A pilot verified reuse with matching prompt tokens and engine cache counters. The full comparison remains incomplete. | [Prefix-cache study](Ideas/phase2/idea-prefix-cache-reuse-report.md) |
| Hybrid cache allocation | We accounted for the full-attention key-value cache and the recurrent linear state separately. We measured cache block use and reuse within the reserved pool. | [Cache allocation](Ideas/phase2/idea-hybrid-cache-allocation-report.md) |
| Weight quantization | We applied 4-bit quantization to selected weight matrices. The candidate reduced checkpoint size and increased the engine's reported cache capacity. | [Weight quantization](Ideas/phase2/idea-weight-quantization-report.md) |
| Prompt-lookup speculative decoding | We measured draft-token acceptance and screened draft lengths. The candidate that drafts up to four tokens ranked first in screening. Output equivalence across runs remains unverified. | [Prompt lookup](Ideas/phase2/idea-prompt-lookup-report.md) |

The performance results apply to the tested model, engine versions, hardware, and workloads.
