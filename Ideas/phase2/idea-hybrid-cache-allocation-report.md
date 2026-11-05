# Idea 9. Hybrid cache allocation study

Status: completed
Study: `Ideas/phase2/artifacts/idea-9-cache-allocation-d6d0301b63ae/study.json`.

GPU means graphics processing unit.
KV means key-value.
MiB means mebibyte.

## Scope

The study records cache groups, startup pool size, occupancy, reuse, and sampled block lifecycle metrics.
It separates direct measurements from estimates and proxies.
It does not select a production setting or claim a speedup.

Thermal scope decision: The user authorized software thermal slowdown and software power-cap operation with disclosure, while retaining the 80°C temperature and 92% memory limits and rejecting hardware thermal slowdown.
Software thermal slowdown and software power caps remain recorded; hardware thermal slowdown still blocks a run.
The 80°C temperature and 92% GPU-memory limits remain in force.

## Observed GPU telemetry

Across 2224 saved samples from accepted study attempts, NVIDIA reported software thermal slowdown in 2211 and a software power cap in 2211; hardware thermal slowdown appeared in 0.
Sampled GPU temperature: 46–74°C.
Sampled host-reported GPU temperature: 47–75°C.
Peak sampled device memory: 5916/8188 MiB (72.3%), below the 92% study limit.
Throttle and temperature values are sampled observations; they do not measure how much of each request ran under each clock condition.

## Collection

Idea 8 gate: passed.
Gate evidence: passed.
Accepted attempts: 12.
Raw attempt validation: 12/12 passed.
Validated request runs: 383.
GPU samples checked within request runs: 2114.
Candidate sequence capacity: 32.
Selected churn request count: 384.

## Results

All three cache support probes passed with online-power and readable-GPU checks.
Their logs and layout artifacts were written successfully.

### seq-8-prompt-2048

Support: supported; lifecycle pilot: passed; accepted runs: 5.
Cache pool: 3.58 GiB; sampled usage maximum: 0.1169284467713787; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4412, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.
Cache pool: 3.58 GiB; sampled usage maximum: 0.10994764397905754; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4469, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.
Cache pool: 3.58 GiB; sampled usage maximum: 0.1169284467713787; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4469, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.
Cache pool: 3.58 GiB; sampled usage maximum: 0.1169284467713787; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4415, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.
Cache pool: 3.58 GiB; sampled usage maximum: 0.11169284467713791; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4415, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.

### seq-16-prompt-2048

Support: supported; lifecycle pilot: passed; accepted runs: 1.
Cache pool: 3.57 GiB; sampled usage maximum: 0.215034965034965; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4509, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.

### seq-32-prompt-2048

Support: supported; lifecycle pilot: passed; accepted runs: 4.
Cache pool: 3.53 GiB; sampled usage maximum: 0.415929203539823; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4504, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.
Cache pool: 3.53 GiB; sampled usage maximum: 0.415929203539823; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4585, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.
Cache pool: 3.53 GiB; sampled usage maximum: 0.40884955752212393; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4444, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.
Cache pool: 3.53 GiB; sampled usage maximum: 0.415929203539823; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4456, 'reuse_gap_count_delta': 60, 'proves_specific_prefix_eviction': False}.

### seq-8-prompt-1024

Support: supported; lifecycle pilot: passed; accepted runs: 1.
Cache pool: 3.58 GiB; sampled usage maximum: 0.09773123909249559; lifecycle: {'status': 'passed', 'lifetime_count_delta': 4211, 'reuse_gap_count_delta': 40, 'proves_specific_prefix_eviction': False}.

### seq-8-prompt-3072

Support: supported; lifecycle pilot: no_progress; accepted runs: 1.
Cache pool: 3.58 GiB; sampled usage maximum: 0.03141361256544506; lifecycle: {'status': 'unavailable', 'reason': 'target probes did not produce two native cache-hit accesses'}.

## Rejected attempts

- `confirmation-01-B-3ccfcb0a` is preserved at `Ideas/phase2/artifacts/idea-9-cache-allocation-d6d0301b63ae/attempts/confirmation-01-B-3ccfcb0a/attempt.json` and excluded from accepted measurements. Run stop reasons: no saved safety stop reason. Stored error: Interrupted during owned engine startup; orphaned process groups were stopped during recovery.

## Limits

Histogram progress shows aggregate tracked block recycling.
It does not identify a particular cached prefix eviction.
Exact reusable-block and per-group active-block counts remain unavailable.
A missing value is not zero.
Tests and live measurements are separate evidence.
