# Verify v2 Runtime & Continuous Rubric Engineering Guide

This guide documents the **Verify v2** shared verification runtime (`templates/verify-v2/`),
the four canonical language templates, optimization bottleneck classification for
physically grounded continuous scoring, and the **Gate CR (`CR-1..CR-6`)** automated
static CI checks enforced in `.github/scripts/check_verifier_anti_patterns.py` and
`.github/scripts/check_task_prescreen.py`.

---

## 1. Verify v2 Architecture & Trust Model

Under Harbor's shared-container model, candidate code executes inside the same container
filesystem where the verifier runs. **Security invariant:** the unprivileged UID `65534`
worker process imports candidate code and is therefore **untrusted** — never store
expected references, secrets, or grading logic in the worker. The worker returns raw
computation outputs only; all reference verification, timing, NVML GPU profiling, kernel
peak RSS measurement, and continuous scoring execute strictly in the trusted root parent.

```text
Root Parent Grader (UID 0, /tests mode 0700)
  ├── 1. phase_isolator.isolate_phase()
  │      • Fail-closed resolve_agent_uid + convergent SIGKILL / atomic kill(-1)
  │      • Treats mid-scan vanished PIDs as dirty (defeating fork-hopping)
  │      • Unconditional SIGSTOP/SIGTSTP ban (BannedSignalError)
  │      • Zero foreign GPU compute PID check (fail-closed NVML v2 / nvidia-smi)
  ├── 2. verifier_lib.copy_tree_nofollow() + ipc_harness.stage_readonly_worker_dir()
  │      • /tests stays 0700 root-only; only worker.py + ipc_harness.py staged
  │        into a dedicated root-owned 0555 dir (0444 files) under 0755 parent
  │      • Candidate snapshot copied with O_NOFOLLOW + O_NONBLOCK + fstat (0555/0444)
  ├── 3. profiler.ParentNvmlProfiler + measure_with_drift_gate()
  │      • Persistent NVML v2 session captures pre-import baseline VRAM BEFORE launch
  │      • Continuous parent-thread polling + fail-closed foreign-PID guard
  │      • Dual-sided pre/post hardware drift gate with on_before_attempt sweep
  │        and fresh per-attempt random seeds
  │      • Multi-round (>= 5) parent timing with warmup, median, stdev, and CV
  ├── 4. ipc_harness.CommitThenRevealSession + SealedMemfdBuffer
  │      • Unprivileged worker (setpriv UID 65534, env -i, python3 -I -B)
  │      • Concurrent stdout/stderr draining (prevents >64 KiB pipe deadlock)
  │      • O_CLOEXEC framed pipes + fail-closed kernel-sealed memfd (F_SEAL_WRITE)
  │      • Sequential reveal: round i+1 withheld until round i raw output arrives
  └── 5. float_reward (v2)
         • Hard-gate zeroing (atomic 0.0 + unlinks stale rubric.json / reward.json)
         • Runtime anti-double-concave guard (ScoredAxis rejects log -> geometric)
         • Multiplicative coupling (coupled_min_floor_score, coupled_geometric_score)
         • Atomic mode-0644 reward.txt -> rubric.json -> reward.json (|sum - reward| <= 1e-6)
```

### Why `SIGSTOP` Is Unconditionally Banned (`CR-3`)

Suspending a process with `SIGSTOP`, `SIGTSTP`, numeric signals `19`/`20`, or
`cgroup.freeze` leaves resident RAM, CUDA contexts, file locks, and POSIX shared-memory
segments pinned while masking liveness defects. `phase_isolator.py` raises
`BannedSignalError`, and static CI enforces `cr3_banned_sigstop` with **no escape hatch**.

### Sequential Reveal & Native Build Separation

- **Sequential reveal**: `CommitThenRevealSession` reveals round `i+1` inputs only after
  round `i` returns its raw output payload over the `O_CLOEXEC` pipe, defeating
  cross-round batching and lookahead while keeping all reference checks and timing in
  the root parent.
- **Native builds (C++ / Rust)**: Untrusted `cmake` and `cargo build --offline --locked`
  run as UID `65534` inside a dedicated build directory, followed immediately by
  `isolate_phase(65534)`. The observation driver binary is compiled and stored in a
  separate **root-owned `0555`** directory so a build-phase daemon can never tamper with
  the binary or exploit root writes.

---

## 2. Optimization Bottleneck Classification & Roofline Design

Classify every performance task by its primary physical bottleneck before selecting
metrics and `HardwareAnchor` bounds:

| Bottleneck Class | Typical Workloads | Primary Measured Metric | Hardware Anchor (`0.0` -> `1.0`) | Recommended Curve & Coupling |
|---|---|---|---|---|
| **Compute-bound** | Dense/quantized GEMM, FlashAttention, Tensor Core fused ops | Achieved TFLOPS (from parent wall-clock time over fixed FLOPs) | Hardened baseline -> 70–85% peak Tensor Core TFLOPS | `roofline_linear` + `coupled_geometric_score`, or `roofline_log_bounded` + `coupled_min_floor_score` |
| **HBM-bandwidth-bound** | Elementwise fusion, RMSNorm/RoPE, KV-cache gather/scatter, sparse reductions | Effective HBM GB/s (from parent timing with L2 flush + repeated launches) | Hardened baseline -> 75–85% peak device HBM GB/s | `roofline_linear` coupled via `coupled_min_floor_score` with scratch VRAM |
| **PCIe / Interconnect-bound** | CPU-GPU KV offload, AllReduce/AllGather, RDMA/UCX/NVLink transfers | Effective transfer GB/s + overlap efficiency | Hardened baseline -> 75–85% link ceiling | `roofline_linear` coupled via `coupled_geometric_score` with tail latency |
| **Host Memory-BW / CPU-bound** | SHM futex collectives, delta codecs, vectorized tree batchers, C++/Rust engines | Effective host GB/s or ops/s + kernel `ru_maxrss` peak RSS | Hardened baseline -> analytical host BW / vector ceiling | `roofline_linear` + `coupled_geometric_score` or `roofline_log_bounded` + `coupled_min_floor_score` |
| **Launch / Control-Plane-bound** | CUDA graph capture, scheduler step latency, serving admission & handoff | Median step latency + p90/p99 tail latency | Hardened baseline -> analytical zero-overhead floor | `roofline_log_bounded(higher_is_better=False, gamma=1.0)` + `coupled_min_floor_score` |

### Anti-Double-Concavity & Multi-Axis Coupling Rules

1. **Never stack two concave transforms**: `roofline_log_bounded` enforces `gamma >= 1.0`
   and returns a `ScoredAxis(curve_kind="concave_log")`. Because `coupled_geometric_score`
   applies a sub-unit concave power `v ** w` (`w < 1`) to each axis, passing a
   `roofline_log_bounded` output into `coupled_geometric_score` automatically raises
   `ValueError` at runtime. Pair `roofline_linear` with `coupled_geometric_score`, or
   pair `roofline_log_bounded` with `coupled_min_floor_score`.
2. **Never use uncoupled linear sums across orthogonal axes**: Writing
   `0.5 * speed_score + 0.5 * mem_score` or `(speed_score + mem_score) / 2` lets a
   candidate sacrifice one axis to `0.0` and still earn `0.50`. Use multiplicative
   coupling so any `0.0` axis collapses the entire coupled score to `0.0`.
3. **Preserve mid-band oracle headroom (`[0.40, 0.75]`)**: Calibrate baseline (`0.0`)
   and hardware roofline (`1.0`) so `oracle.patch` lands cleanly in `[0.40, 0.75]` with
   CI tolerance `< 0.20`.

---

## 3. Gate CR (`CR-1..CR-6`) Static CI Checklist

All six Gate CR rules run automatically in `.github/scripts/check_verifier_anti_patterns.py`
and `.github/scripts/check_task_prescreen.py` (warning-only on `--all` for legacy
corpus compatibility; hard errors on `--strict`, new-task PRs, and PR diff-ratchets):

| Rule | Check | Requirement |
|---|---|---|
| **CR-1** | `cr1_missing_trivial_control` | Continuous tasks (`reward_type` in `float`/`rubric`) must include a trivial-heuristic/stub/naive control with `expected_reward <= 0.25`. |
| **CR-2** | `cr2_soft_weight_safety_milestone`, `cr2_uncoupled_linear_axis_sum` | Safety, liveness, memory-leak, corruption, and anti-gaming checks must be `0.0` hard gates (never soft partial weights). Orthogonal axes must be multiplicatively coupled. |
| **CR-3** | `cr3_banned_sigstop`, `cr3_mocked_accelerator_ast_grading` | `SIGSTOP`, `SIGTSTP`, numeric `19`/`20`, and `cgroup.freeze` are unconditionally banned (no escape hatch). Accelerator tasks must execute real hardware workloads. |
| **CR-4** | `cr4_oracle_reward_band`, `cr4_wide_ci_tolerance` | Continuous tasks must declare `oracle_expected_reward` in `[0.40, 0.75]` and keep all tolerances strictly `< 0.20`. |
| **CR-5** | `cr5_missing_drift_check` | Timed performance and continuous timed verifiers must enforce a pre/post baseline hardware drift check in executable code (comments stripped). |
| **CR-6** | `cr6_neg_base_masking`, `cr6_nonzero_safety_or_antigaming_neg` | Behavioral `neg-*` controls expecting `0.0` must set `apply_after: "oracle"` when `base` expects `0.0`. Safety, liveness, memory, and anti-gaming `neg-*` controls must expect `<= 0.01`. |

For rare, justified exceptions to manifest-level rules (`cr1_missing_trivial_control`,
`cr4_oracle_reward_band`, `cr4_wide_ci_tolerance`, `cr6_neg_base_masking`), a task
manifest may include `"gate_cr_waivers": {"<rule>": "<concrete reason >= 10 chars>"}`.
`cr3_banned_sigstop` and anti-gaming rules have no waiver.

---

## 4. Canonical Gold Verifier Templates

- **Python + PyTorch GPU**: [`templates/python-gpu-verify-v2/`](../templates/python-gpu-verify-v2/)
- **Triton / CUDA Kernels**: [`templates/triton-cuda-verify-v2/`](../templates/triton-cuda-verify-v2/)
- **C++ / CMake Native**: [`templates/cpp-cmake-verify-v2/`](../templates/cpp-cmake-verify-v2/)
- **Rust / Cargo Native**: [`templates/rust-cargo-verify-v2/`](../templates/rust-cargo-verify-v2/)
