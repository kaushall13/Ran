# Idea 6 report: Profile a complete request

Report date: 2026-10-25.

GPU means graphics processing unit.
CUDA means the NVIDIA GPU programming platform.
NVTX means NVIDIA Tools Extension.
GIL means global interpreter lock.
ID means identifier.
WSL means Windows Subsystem for Linux.

## Method

One vLLM engine served four fixed request profiles on the NVIDIA GeForce RTX 4060 Laptop GPU.
The environment used Python 3.12.3, vLLM 0.30.0, and NVIDIA Nsight Systems version 2026.3.2.476-263238834031v0.
Each trace marks one target from client send through its terminal response.
Nsight Systems recorded CUDA kernels, host calls, NVTX ranges, Python GIL activity, and process scheduling.
Each target matched by run ID and client request ID to one client row and one service row.
All 20 selected statistics reports completed across the four traces.

## Results

Times are milliseconds. Each row reports one profiled request.
The first-output value uses the client clock.

| Profile | Outcome | Client total | First output | Queue wait | Upstream | Service row | Trace |
|---|---|---:|---:|---:|---:|---|---|
| short | completed | 861.67 | 354.29 | 0.00 | 791.03 | yes | [trace](../../results/idea6/profile-29ff702c27b24aa6925b27e306e4e4c5/request-profile.1.nsys-rep) |
| long-prefill | completed | 2016.23 | 709.96 | 0.00 | 1898.80 | yes | [trace](../../results/idea6/profile-29ff702c27b24aa6925b27e306e4e4c5/request-profile.2.nsys-rep) |
| long-decode | completed | 11612.63 | 205.91 | 0.00 | 11576.12 | yes | [trace](../../results/idea6/profile-29ff702c27b24aa6925b27e306e4e4c5/request-profile.3.nsys-rep) |
| admission-wait | completed | 12162.02 | 11689.75 | 11569.66 | 582.09 | yes | [trace](../../results/idea6/profile-29ff702c27b24aa6925b27e306e4e4c5/request-profile.4.nsys-rep) |

The largest measured service stage was upstream in long-decode at 11576.12 ms.
The longest client total was 12162.02 ms in admission-wait.
The admission-wait profile recorded 11569.66 ms in the service queue.
The admission request waited behind two active long-decode blockers.
The long-decode CUDA kernel summary reports GPU work inside its request range.
Read the [long-decode kernel summary](../../results/idea6/profile-29ff702c27b24aa6925b27e306e4e4c5/stats/request-profile.3-cuda_gpu_kern_sum.txt).
The [generated run report](../../results/idea6/report.md) lists every profile and trace.

## Limits

Each profile has one observation.
Profiling adds measurement overhead.
These values do not establish an unprofiled performance comparison.
Client and service duration fields use separate process clocks.
The analysis did not subtract timestamps from different processes.
Use the traces to inspect host and GPU events before choosing an optimization.

Run ID: `29ff702c27b24aa6925b27e306e4e4c5`.
