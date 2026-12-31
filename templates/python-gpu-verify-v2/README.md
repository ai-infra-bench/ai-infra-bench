# Python GPU Verify v2 Template (`python-gpu-verify-v2`)

Canonical gold verifier template for Python + PyTorch GPU infrastructure tasks
(inference schedulers, distributed memory planners, KV-cache runtimes, and
training/RL engine optimizations running on NVIDIA GPUs).

## Security & Measurement Invariants

1. **Non-overlapping phase isolation**: `tests/grade.py` runs as `root` after
   `chmod 700 /tests`, terminates all non-exempt agent processes via `SIGKILL`
   (never `SIGSTOP`), asserts zero remaining agent PIDs, and verifies zero
   foreign GPU compute PIDs before loading candidate code.
2. **Pre-import NVML v2 VRAM profiling**: `ParentNvmlProfiler` captures baseline
   GPU VRAM before the worker starts, polls continuously across the full
   execution window, and fails closed if any foreign GPU compute PID appears.
3. **Commit-then-reveal & closure-sealed worker**: `CommitThenRevealSession`
   spawns `tests/worker.py` under `setpriv --reuid=65534 --regid=65534
   --clear-groups --no-new-privs`, `env -i`, and `python3 -I` with
   `CLOSURE_SEALED_BOOTSTRAP` scrubbing `__main__.__dict__`. Each round's input
   is revealed only after the prior round's SHA-256 output commitment passes.
4. **Dual-sided pre/post drift gate & multi-round stats**: `measure_with_drift_gate`
   brackets timed execution (`>= 9` rounds after warmup) and fails closed if
   symmetric pre/post hardware drift exceeds `15%`.
5. **Hard-gated coupled continuous rubric**: correctness, numerical accuracy,
   memory safety, and anti-gaming checks form strict `0.0` hard gates; latency
   and VRAM efficiency axes combine via `coupled_geometric_score` (never an
   uncoupled linear trade-off sum).

## Customization Checklist

- Vendor `templates/verify-v2/{phase_isolator,profiler,ipc_harness,float_reward}.py`
  and `templates/python-harbor-nonroot/verifier_lib.py` into `tasks/<slug>/tests/`.
- Replace the placeholder workload in `tests/worker.py` with calls to the target
  repository's public Python/GPU APIs.
- Compute high-precision reference outputs and expected digests in `tests/grade.py`
  (never inside the unprivileged worker).
- Calibrate `HardwareAnchor` baseline and roofline constants so `oracle.patch`
  lands cleanly inside `[0.40, 0.75]` with `oracle_reward_tolerance < 0.20`.
- Populate `validation/ci-cases.json` following `validation/ci-cases.example.json`
  (including a trivial-heuristic control `<= 0.25`, `apply_after="oracle"` on
  all behavioral `neg-*` controls, and `0.0` on all safety/anti-gaming controls).
