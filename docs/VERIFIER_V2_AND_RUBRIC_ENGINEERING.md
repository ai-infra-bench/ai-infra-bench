# Verify v2 Runtime & Continuous Rubric Engineering Guide

This guide documents the **Verify v2** shared verification runtime (`templates/verify-v2/`),
the four canonical language templates, optimization bottleneck classification for
physically grounded continuous scoring, and the **Gate CR (`CR-1..CR-6`)** automated
static CI checks enforced in `.github/scripts/check_verifier_anti_patterns.py` and
`.github/scripts/check_task_prescreen.py`.

---

## 1. Verify v2 Architecture

Under Harbor's shared-container model, candidate code runs inside the same container
filesystem where the verifier later executes. Verify v2 enforces defense-in-depth
through four stdlib-only modules in `templates/verify-v2/`:

```text
Root Parent Grader (UID 0, /tests mode 0700)
  ├── 1. phase_isolator.isolate_phase()
  │      • Convergent SIGKILL of agent UID (SIGSTOP/SIGTSTP explicitly banned)
  │      • Independent /proc zero-process assertion
  │      • Zero foreign GPU compute PID check (NVML v2 / nvidia-smi)
  ├── 2. verifier_lib.copy_tree_nofollow()
  │      • O_NOFOLLOW + O_NONBLOCK + fstat read-only snapshot (0555 dirs / 0444 files)
  ├── 3. profiler.ParentNvmlProfiler + measure_with_drift_gate()
  │      • Pre-import baseline VRAM captured BEFORE worker launch
  │      • Continuous parent-thread NVML v2 polling + foreign-PID guard
  │      • Dual-sided pre/post hardware drift gate (|post - pre| / min(pre, post))
  │      • Multi-round (>= 5) timing with warmup, median, stdev, and CV
  ├── 4. ipc_harness.CommitThenRevealSession + SealedMemfdBuffer
  │      • Unprivileged worker (setpriv UID 65534, env -i, python3 -I)
  │      • Closure-sealed bootstrap scrubbing __main__.__dict__ before candidate import
  │      • O_CLOEXEC length-prefixed pipe framing + F_SEAL_WRITE read-only memfd
  │      • Per-round SHA-256 commitment verified BEFORE revealing round i+1
  └── 5. float_reward (v2)
         • Hard-gate zeroing (writes atomic 0.0 + unlinks rubric.json on failure)
         • Multiplicative multi-axis coupling (no linear trade-off sums)
         • Bounded roofline curves + anti-double-concave guard + HardwareAnchor
         • Atomic mode-0644 reward.txt -> rubric.json -> reward.json (|sum - reward| <= 1e-6)
```

### Why `SIGSTOP` Is Unconditionally Banned (`CR-3`)

Suspending a process with `SIGSTOP` or `SIGTSTP` leaves resident RAM, GPU CUDA contexts,
open file locks, and POSIX shared-memory segments pinned while masking liveness bugs.
Verify v2's `phase_isolator.py` raises `BannedSignalError` if `SIGSTOP`/`SIGTSTP` is
requested, and static CI enforces `cr3_banned_sigstop` with **no escape hatch**.

### Why Commit-then-Reveal Matters

If a verifier sends all benchmark rounds upfront (or writes them to a single input file),
a candidate can batch, precompute, or defer work across rounds to game per-round timing.
`CommitThenRevealSession` reveals round `i+1` **only after** round `i` returns a verified
SHA-256 commitment digest bound to `(run_nonce, round_nonce)` and the exact observation
payload, while the trusted parent measures wall-clock latency across each round.

---

## 2. Optimization Bottleneck Classification & Roofline Design

Continuous roofline scoring must be anchored to the real physical bottleneck of the
workload rather than arbitrary uncalibrated multipliers. Classify every performance
task into its primary bottleneck before choosing metrics and `HardwareAnchor` bounds:

| Bottleneck Class | Typical Workloads | Primary Measured Metric | Hardware Anchor (`0.0` -> `1.0`) | Recommended Curve & Coupling |
|---|---|---|---|---|
| **Compute-bound** | Dense/quantized GEMM, FlashAttention, Tensor Core fused ops | Achieved TFLOPS (or `1 / median_ms` at fixed FLOPs) | Hardened baseline -> 70–85% peak Tensor Core TFLOPS | `roofline_linear` or `roofline_log_bounded(gamma=1.0)` coupled with VRAM cap |
| **HBM-bandwidth-bound** | Elementwise fusion, RMSNorm/RoPE, KV-cache gather/scatter, sparse reductions | Effective HBM GB/s (`bytes_moved / elapsed_s`) with L2 cache flush | Hardened baseline -> 75–85% peak device HBM GB/s | `roofline_linear` coupled via `coupled_min_floor_score` with scratch VRAM |
| **PCIe / Interconnect-bound** | CPU-GPU KV offload, AllReduce/AllGather, RDMA/UCX/NVLink transfers | Effective transfer GB/s + overlap efficiency | Hardened baseline -> 75–85% link unidirectional/bidirectional ceiling | `roofline_linear` coupled via `coupled_geometric_score` with tail latency |
| **Host Memory-BW / CPU-bound** | SHM futex collectives, delta codecs, vectorized tree batchers, C++/Rust schedulers | Effective host GB/s or ops/s + peak RSS | Hardened baseline -> analytical host BW / vector ceiling | `roofline_log_bounded(gamma >= 1.0)` coupled with peak RSS or p90 latency |
| **Launch / Control-Plane-bound** | CUDA graph capture, scheduler step latency, serving admission & handoff | Median step latency + p90/p99 tail latency | Hardened baseline -> analytical zero-overhead floor | `roofline_log_bounded(higher_is_better=False, gamma=1.0)` coupled with throughput/SLO |

### Anti-Double-Concavity & Multi-Axis Coupling Rules

1. **Never stack two concave transforms**: Applying `sqrt(...)` or `pow(..., 0.5)` on
   top of `log(...)` inflates weak near-baseline solutions and compresses headroom at
   the top of the scale. `roofline_log_bounded` enforces `gamma >= 1.0` and
   `assert_no_double_concavity` rejects stacked concave pipelines.
2. **Never use uncoupled linear sums across orthogonal axes**: Writing
   `score = 0.5 * speed_score + 0.5 * mem_score` lets a broken solution sacrifice one
   axis completely (`mem_score = 0.0`) and still collect `0.50` credit. Always combine
   orthogonal axes multiplicatively via `coupled_min_floor_score` or
   `coupled_geometric_score`, so collapsing any axis to `0.0` collapses the entire
   coupled score to `0.0`.
3. **Preserve mid-band oracle headroom (`[0.40, 0.75]`)**: Calibrate baseline (`0.0`)
   and hardware roofline (`1.0`) so the reference `oracle.patch` lands cleanly in
   `[0.40, 0.75]` with CI tolerance `< 0.20`, leaving real headroom for stronger
   optimizations.

---

## 3. Gate CR (`CR-1..CR-6`) Static CI Checklist

All six Gate CR rules run automatically in `.github/scripts/check_verifier_anti_patterns.py`
and `.github/scripts/check_task_prescreen.py` (warning-only on `--all` for legacy
corpus compatibility; hard errors on `--strict`, new-task PRs, and PR diff-ratchets):

| Rule | Check | Requirement |
|---|---|---|
| **CR-1** | `cr1_missing_trivial_control` | Continuous tasks (`reward_type` in `float`/`rubric`) must include at least one trivial-heuristic/stub/naive control with `expected_reward <= 0.25`. |
| **CR-2** | `cr2_soft_weight_safety_milestone`, `cr2_uncoupled_linear_axis_sum` | Safety, liveness, memory-leak, corruption, and anti-gaming checks must be `0.0` hard gates (never soft partial weights). Orthogonal performance/resource axes must be multiplicatively coupled, not linearly summed. |
| **CR-3** | `cr3_banned_sigstop`, `cr3_mocked_accelerator_ast_grading` | `SIGSTOP`/`SIGTSTP` is unconditionally banned in Python and shell verifiers (no escape hatch). Accelerator tasks must execute real hardware workloads, never mocked accelerator stubs paired with AST/source grading. |
| **CR-4** | `cr4_oracle_reward_band`, `cr4_wide_ci_tolerance` | Continuous tasks must declare `oracle_expected_reward` in `[0.40, 0.75]` and keep `oracle_reward_tolerance` and every case `reward_tolerance` strictly `< 0.20`. |
| **CR-5** | `cr5_missing_drift_check` | Timed performance and continuous timed verifiers must enforce a pre/post baseline hardware drift check (`measure_with_drift_gate` or symmetric pre/post probe). |
| **CR-6** | `cr6_neg_base_masking`, `cr6_nonzero_safety_or_antigaming_neg` | Behavioral `neg-*` controls expecting `0.0` must set `apply_after: "oracle"` (never `"base"`, where `base == 0.0` vacuously masks the defect). Safety, liveness, memory, and anti-gaming `neg-*` controls must expect `<= 0.01` (`0.0`). |

### Running Gate CR Locally

```bash
# Strict audit of a single task before opening a PR
python3 .github/scripts/check_verifier_anti_patterns.py --task <slug> --strict
python3 .github/scripts/check_task_prescreen.py --task <slug> --strict

# Full-corpus non-strict audit (matches main CI)
python3 .github/scripts/check_verifier_anti_patterns.py --all
python3 .github/scripts/check_task_prescreen.py --all
```

---

## 4. Canonical Gold Verifier Templates

Copy the matching template directory and vendor `templates/verify-v2/` + `verifier_lib.py`:

- **Python + PyTorch GPU**: [`templates/python-gpu-verify-v2/`](../templates/python-gpu-verify-v2/)
- **Triton / CUDA Kernels**: [`templates/triton-cuda-verify-v2/`](../templates/triton-cuda-verify-v2/)
- **C++ / CMake Native**: [`templates/cpp-cmake-verify-v2/`](../templates/cpp-cmake-verify-v2/)
- **Rust / Cargo Native**: [`templates/rust-cargo-verify-v2/`](../templates/rust-cargo-verify-v2/)
