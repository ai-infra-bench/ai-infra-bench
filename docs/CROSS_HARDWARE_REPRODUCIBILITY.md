# Cross-Hardware & Cross-Core Reproducibility Specification

This document defines the cross-CPU / cross-core reproducibility architecture for
`ai-infra-bench`, covering:

1. The **3-tier rubric hierarchy** (plus Tier 4 remediation tracking),
2. The optional **`[hardware_contract]`** declaration in `task.toml`,
3. Decoupling retryable **`measurement_invalid`** infrastructure drift from fail-closed `reward = 0.0`,
4. **Gate CR-7** static portability checks in `.github/scripts/check_verifier_anti_patterns.py`, and
5. The **2-core vs 4-core `oracle` portability verification protocol**.

---

## 1. Three-Tier Rubric Hierarchy

Tasks in `ai-infra-bench` run across heterogeneous CI runners and evaluation fleets
(e.g., 2-vCPU, 4-vCPU, and 8-vCPU containers; x86_64 AVX2 vs AVX-512 vs aarch64;
GPU vs CPU). To prevent spurious reward variance or false failures across hardware
shapes, every task targets one of three explicit tiers (auditable via
`tools/audit_cross_hardware.py`):

| Tier | Class | Description | Preferred Grading Signal |
|---|---|---|---|
| **Tier 1** | **Hardware-Invariant / Deterministic** | CPU tasks whose reward depends solely on deterministic correctness invariants, exact protocol/state behavior, logical cost counters, or byte/memory accounting. | Exact assertions, analytical counters, checksums, peak-allocation bounds. |
| **Tier 2** | **Self-Anchored / Cgroup-Scaled Wall-Clock** | CPU performance or timed tasks (`gpus = 0`) that measure relative latency/throughput against a **same-container baseline** inside a drift-gated window, with thread/worker counts clamped to cgroup quota (or single-core pinned) and zero unresolved Gate CR-7 findings. | `HardwareAnchor` + `measure_with_drift_gate()`, paired baseline/candidate timings, `cgroup` `cpu.max` / `sched_getaffinity` clamping. |
| **Tier 3** | **Explicit Hardware-Bound Contract** | Tasks that inherently require specific accelerator, core-count, or SIMD ISA capabilities (`gpus >= 1`, or `[hardware_contract]` with `hardware_bound = true`, non-empty `required_isa`, or `min_cpus > 4`). | Explicit `[hardware_contract]` in `task.toml` documenting hardware constraints and `reason`. |
| **Tier 4** | **Needs Remediation (Audit Bucket)** | CPU tasks (`gpus = 0`) without an explicit `[hardware_contract]` that currently trigger one or more Gate CR-7 warnings. | Migrate to Tier 1/2, add `# verifier-allow: cr7-... (<reason>)`, or declare `[hardware_contract]`. |

Priority order when authoring new tasks:

```text
Tier 1 (Hardware-Invariant Counters)
  > Tier 2 (Self-Anchored Single-Core / Cgroup-Scaled Wall-Clock)
    > Tier 3 (Explicit Hardware-Bound Contract)
```

---

## 2. Optional `[hardware_contract]` Schema (`task.toml`)

Portable CPU tasks omit `[hardware_contract]` (or set `hardware_bound = false`).
Tasks requiring specific CPU counts, architectures, or ISA extensions declare an
optional `[hardware_contract]` table validated by `.github/scripts/task_ci.py`:

```toml
[hardware_contract]
hardware_bound = true
min_cpus = 4
arch = ["x86_64"]
required_isa = ["avx2", "fma"]
pin_single_core = true
reason = "Benchmarks AVX2+FMA fused LUT kernels with single-core pinned comparison."
```

| Field | Type | Validation Rules |
|---|---|---|
| `hardware_bound` | `bool` | Optional strict boolean. When `true`, `reason` is mandatory. |
| `min_cpus` | `int` | Optional strict integer `>= 1`. |
| `arch` | `list[str]` | Optional non-empty list of unique values from `{"x86_64", "aarch64"}`. |
| `required_isa` | `list[str]` | Optional list of unique ISA tokens (e.g. `["avx2", "fma"]`). When non-empty, `reason` is mandatory. |
| `pin_single_core` | `bool` | Optional strict boolean indicating single-core affinity pinning. |
| `reason` | `str` | Non-empty explanation (no placeholders). Required if `hardware_bound = true` or `required_isa` is non-empty. |

Existing tasks on `main` omit `[hardware_contract]` and remain 100% backwards-compatible.
When normalizing `task.toml`, run `python3 tools/normalize_task_configs.py`.

---

## 3. Decoupling `measurement_invalid` from Agent Failure (`reward = 0.0`)

Historically, exhausting `measure_with_drift_gate()` raised `DriftGateError`, causing
verifiers to write `reward = 0.0` with no machine-readable distinction between a
defective agent solution and noisy-host CPU/thermal drift.

Verify v2 now provides a backwards-compatible decoupling layer:

1. **`MeasurementInvalidError(ProfilerError)`** in `templates/verify-v2/profiler.py`:
   - Subclasses `ProfilerError` (and thus `RuntimeError`), so existing `except RuntimeError:`
     and `except ProfilerError:` handlers continue to work without modification.
   - Carries structured metadata: `reason`, `drift_report` (`DriftProbeReport | None`),
     `retryable` (default `True`), `diagnostics`, and `.to_diagnostics()`.
   - Opt in from `measure_with_drift_gate(..., raise_measurement_invalid=True)`.
     The default `False` preserves `DriftGateError` for existing callers.

2. **`write_measurement_invalid_marker(logs_dir, reason, diagnostics, ...)`** in
   `templates/verify-v2/float_reward.py`:
   - Atomically writes fail-closed `reward.txt` = `0.0` (and `reward.json`, unlinking
     any stale `rubric.json`) so Harbor scoring never awards spurious credit.
   - Atomically writes `<logs_dir>/measurement_invalid.json` (mode `0644`, `fsync`ed)
     with `schema_version = "verify_v2.measurement_invalid.v1"`, `status = "measurement_invalid"`,
     `reason`, `retryable`, `reward = 0.0`, `timestamp_utc`, and `diagnostics`.
   - Batch runners and CI orchestrators inspect `measurement_invalid.json` and
     auto-retry trials where `retryable == true` instead of counting host noise as
     an agent failure.

```python
try:
    result, drift = profiler.measure_with_drift_gate(
        run_workload,
        max_drift=0.15,
        max_retries=2,
        raise_measurement_invalid=True,
    )
except profiler.MeasurementInvalidError as exc:
    float_reward.write_measurement_invalid_marker(
        "/logs/verifier",
        reason=exc.reason,
        diagnostics=exc.to_diagnostics(),
        retryable=exc.retryable,
    )
    return
```

---

## 4. Gate CR-7: Cross-Hardware / Cross-Core Portability

Gate CR-7 extends `.github/scripts/check_verifier_anti_patterns.py` with three static
checks. All three emit **WARNING** severity by default so existing `main` tasks do not
break CI; pass `--strict-cr7` to escalate them to hard errors:

| Rule | Scope | What It Detects | Recommended Fix |
|---|---|---|---|
| `cr7_hardcoded_oversubscription` | CPU tasks (`gpus = 0`) | Hardcoded `OMP_NUM_THREADS` / `MKL_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `NUMEXPR_NUM_THREADS` / `TORCH_NUM_THREADS` `> 4`, or hardcoded worker/reporter counts (`NUM_WORKERS`, `BG_REPORTERS`, `ThreadPoolExecutor(max_workers=N)`, etc.) `>= 6` without cgroup/affinity quota clamping (`cpu.max`, `sched_getaffinity`, `os.cpu_count`) or `[hardware_contract].min_cpus >= N`. | Clamp thread/worker counts to cgroup quota or declare `[hardware_contract].min_cpus`. |
| `cr7_unnormalized_perf_cliff` | Continuous performance tasks (`task_type = "performance"`, `reward_type` in `float`/`rubric`) | Binary hard cliff thresholds on noisy wall-clock/tail/RPS metrics (`MIN_P95_SPEEDUP`, `MIN_P99_SPEEDUP`, `MIN_SUSTAINED_RPS`, `MAX_P99_TO_P90_RATIO`, etc.). | Fold tail/throughput penalties into the continuous roofline or anchor thresholds to a same-host baseline probe. |
| `cr7_undeclared_isa_flag` | All verifier code (Python, shell, C/C++, CUDA, Rust) | Compiler flags `-mavx2`, `-mavx512*`, `-march=native`, `-mtune=native`, `target-cpu=native`, `-mfma`, or `-msse4.2` when `task.toml` lacks `[hardware_contract].required_isa`. (Docstrings and `FORBIDDEN_*`/`BANNED_*` denial regex lists are ignored.) | Declare `[hardware_contract].required_isa` and `reason`, or remove host-specific flags (prefer explicit ISA tokens over `-march=native`). |

All three rules support standard inline exemptions with a concrete reason (`>= 5` chars):

```python
# verifier-allow: cr7-hardcoded-oversubscription (stress test intentionally oversubscribes 2-core scheduler)
BG_REPORTERS = 7
```

---

## 5. 2-Core vs 4-Core `oracle` Portability Verification Protocol

Before promoting a CPU task to **Tier 2** (or claiming cross-core portability), run
the paired `oracle` (and `base`) sweep under constrained CPU quotas on the same host:

1. **Constrained Container Runs**:
   - Run `base` and `oracle` with `--cpus=2` (and pinned CPU set if supported) and
     again with `--cpus=4`.
   - Use identical memory limits (`--memory=16g`), image digest, and offline network.
   - Repeat `oracle` at least 3 times per quota when diagnosing tail variance.
2. **Pass Criteria**:
   - **`base`**: `reward == 0.0` at both 2-core and 4-core quotas (no `measurement_invalid.json`).
   - **`oracle`**: `|reward_2core - reward_4core| <= 0.10` (and both within declared
     `oracle_expected_reward ± oracle_reward_tolerance`), zero `measurement_invalid`
     retries after cooldown.
   - **Zero OOM / timeout / deadlock**: exit cleanly well under `verifier.timeout_sec`.
3. **Diagnostic Actions on Failure**:
   - If `measurement_invalid.json` triggers repeatedly: investigate background CPU
     load, thermal throttling, or overly tight `max_drift`.
   - If `oracle` drops below tolerance only on 2 cores: check `tools/audit_cross_hardware.py`
     for `cr7_hardcoded_oversubscription` (thread/worker oversubscription) or
     `cr7_unnormalized_perf_cliff` (absolute RPS/tail cliff).
   - If the task genuinely requires >= 4 cores or specific SIMD instructions:
     document it explicitly via `[hardware_contract]` (Tier 3) rather than masking
     the requirement with wider tolerances.

---

## 6. Audit CLI

Run the stdlib-only corpus audit from the repository root:

```bash
python3 tools/audit_cross_hardware.py --format markdown
python3 tools/audit_cross_hardware.py --format json
python3 tools/audit_cross_hardware.py --fail-on-tier4
python3 .github/scripts/check_verifier_anti_patterns.py --all --strict-cr7
```
