# Verify v2 Shared Runtime (`templates/verify-v2`)

Stdlib-only, fail-closed verification primitives for AI infrastructure benchmark tasks.
Vendor these modules into `tasks/<slug>/tests/` alongside `verifier_lib.py` so every
task shares uniform isolation, profiling, IPC, and continuous rubric enforcement.

## Modules

- `phase_isolator.py`:
  - `isolate_phase(...)`: convergent `SIGKILL` cleanup of all non-exempt unprivileged
    agent processes (default UID `65534`), independent `/proc` zero-process assertion,
    and zero foreign GPU compute PID check via NVML / `nvidia-smi`.
  - Explicitly forbids `SIGSTOP` / `SIGTSTP` (`BannedSignalError`).
- `profiler.py`:
  - `ParentNvmlProfiler`: captures a pre-import baseline VRAM snapshot strictly before
    candidate code loads and polls GPU VRAM + compute PIDs continuously across the full
    execution window in the trusted root parent.
  - `measure_with_drift_gate(...)`: brackets execution with a dual-sided pre/post
    baseline hardware drift probe (`|t_post - t_pre| / min(t_pre, t_post) <= max_drift`).
  - `run_timed_rounds(...)` / `compute_timing_stats(...)`: enforces `rounds >= 5`,
    `warmup_rounds >= 1`, median, mean, stdev, coefficient of variation (CV), IQR, and p90.
- `ipc_harness.py`:
  - `create_cloexec_pipe`, `send_framed_message`, `recv_framed_message`: length-prefixed
    UTF-8 JSON framing over `O_CLOEXEC` pipes with non-blocking timeout and byte caps.
  - `SealedMemfdBuffer`: parent-owned `os.memfd_create(..., MFD_CLOEXEC | MFD_ALLOW_SEALING)`
    with `F_SEAL_WRITE | F_SEAL_SHRINK | F_SEAL_GROW | F_SEAL_SEAL` read-only sealing.
  - `CLOSURE_SEALED_BOOTSTRAP` & `CommitThenRevealSession`: scrubs `__main__.__dict__`
    before importing candidate code and enforces per-round SHA-256 commitments bound to
    `(run_nonce, round_nonce)` before revealing subsequent rounds.
- `float_reward.py`:
  - Hard-gate zeroing (`publish_gated_reward`, `write_rubric_reward_atomic`): atomically
    writes `0.0` (mode `0644`) and unlinks `rubric.json` whenever any hard gate fails.
  - Multiplicative multi-axis coupling (`coupled_min_floor_score`, `coupled_geometric_score`)
    forbidding uncoupled linear trade-off sums.
  - Bounded roofline curves (`roofline_linear`, `roofline_log_bounded` with mandatory
    anti-double-concave guard `gamma >= 1.0`) and `HardwareAnchor` cross-hardware
    normalization.
  - Deterministic `rubric.json` reconciliation (`|sum - reward| <= 1e-6`).

## Canonical Language Templates

- [`templates/python-gpu-verify-v2/`](../python-gpu-verify-v2/)
- [`templates/triton-cuda-verify-v2/`](../triton-cuda-verify-v2/)
- [`templates/cpp-cmake-verify-v2/`](../cpp-cmake-verify-v2/)
- [`templates/rust-cargo-verify-v2/`](../rust-cargo-verify-v2/)

See [`docs/VERIFIER_V2_AND_RUBRIC_ENGINEERING.md`](../../docs/VERIFIER_V2_AND_RUBRIC_ENGINEERING.md)
for the complete architecture and Gate CR checklist.
