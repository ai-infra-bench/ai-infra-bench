#!/usr/bin/env python3
"""Gate 3: Verifier anti-pattern and implementation-fairness AST gate.

Diff-ratcheting AST + static checker across `tasks/*/tests/*.py` and
`tasks/*/tests/*.{cpp,cc,cu,h,hpp}` enforcing behavioral, implementation-independent
verification:

1. `dunder_new`:
   Rejects `X.__new__(...)` / `object.__new__(...)` constructor bypasses
   (excluding `super().__new__`).
2. `mock_only`:
   Rejects `test_*` / `check_*` functions whose assertions only inspect
   mock call history (`assert_called*`, `call_args`, `call_args_list`,
   `call_count`, `called`, `mock_calls`) without asserting any observable
   result, state change, or error.
3. `source_scan`:
   Rejects `ast.parse`, `inspect.getsource`, `inspect.getsourcelines`, or
   `.read_text()` on `__file__` / candidate `.py`/`.cpp`/`.cu` source paths
   unless annotated `# verifier-allow: source-scan (<concrete reason>)`.
4. `patch_object_no_create`:
   Flags `unittest.mock.patch.object(...)` / `monkeypatch.setattr(...)`
   patching imported symbols on candidate modules without `create=True`
   (or `raising=False` for `monkeypatch.setattr`), unless annotated
   `# verifier-allow: patch-no-create (<reason>)`.
5. `async_done_without_exception`:
   Flags `task.done()` / `.done()` assertions inside test/check functions that
   never inspect `.exception()` (or `.result()`), preventing false negatives on
   fail-closed exception propagation.
6. `pow2_alloc_filter`:
   Flags brittle `(size & (size - 1)) == 0` power-of-two allocation filters
   in Python and C++/CUDA verifiers.
7. `pseudo_gpu_stub`:
   Rejects `sys.modules` stubbing of `torch.cuda`, `triton`, `cupy`, `nccl`,
   or `flash_attn` inside tasks declaring `gpus >= 1`, and verifies that
   `gpus >= 1` tasks actually reference real GPU execution in `tests/`.
8. `short_timing_window`:
   Flags `task_type == "performance"` verifiers with `rounds < 5`, missing
   warmup/statistical aggregation (median/percentile/trimmed), or lacking any
   quantitative timing/throughput/memory check.
9. `stage_split_perf_no_output_check`:
   Flags `--stage performance` / `--stage perf` invocations lacking output
   correctness verification.
10. Gate CR (`CR-1..CR-6`) continuous rubric & hardened verifier rules:
   - `cr1_missing_trivial_control`: continuous tasks must include a trivial-
     heuristic/stub control with `expected_reward <= 0.25`.
   - `cr2_soft_weight_safety_milestone`: forbids soft partial weights on
     safety/liveness/memory/leak/integrity/anti-gaming milestones.
   - `cr2_uncoupled_linear_axis_sum`: forbids uncoupled linear sums trading off
     orthogonal performance/resource axes instead of multiplicative coupling.
   - `cr3_banned_sigstop`: unconditionally bans `SIGSTOP`/`SIGTSTP` in
     Python and shell verifier scripts (no escape hatch).
   - `cr3_mocked_accelerator_ast_grading`: flags mocked/stubbed accelerator
     grading combined with AST/source inspection.
   - `cr4_oracle_reward_band`: validates continuous `oracle_expected_reward`
     lies in `[0.40, 0.75]`.
   - `cr4_wide_ci_tolerance`: flags continuous CI tolerances `>= 0.20`.
   - `cr5_missing_drift_check`: requires pre/post hardware drift checks for
     timed tasks.
   - `cr6_neg_base_masking`: flags non-anti-gaming `neg-*` controls using
     `apply_after == "base"` when `base` expects `0.0`.
   - `cr6_nonzero_safety_or_antigaming_neg`: flags safety/anti-gaming `neg-*`
     controls expecting `> 0.01` reward.
11. Gate CR-7 (`Cross-Hardware / Cross-Core Portability`, WARNING by default;
    escalated to ERROR only with `--strict-cr7`):
   - `cr7_hardcoded_oversubscription`: flags hardcoded BLAS/OpenMP thread counts
     `> 4` or worker/reporter counts `>= 6` in CPU tasks (`gpus=0`) lacking
     cgroup/affinity quota clamping or `[hardware_contract].min_cpus`.
   - `cr7_unnormalized_perf_cliff`: flags binary hard cliff threshold constants
     on noisy wall-clock/tail/RPS metrics (`MIN_P95_SPEEDUP`, `MIN_P99_SPEEDUP`,
     `MIN_SUSTAINED_RPS`, `MAX_P99_TO_P90_RATIO`, etc.) in continuous
     performance tasks (`reward_type` in `float`/`rubric`).
   - `cr7_undeclared_isa_flag`: flags `-mavx2`, `-mavx512*`, `-march=native`,
     `-mtune=native`, `target-cpu=native`, `-mfma`, or `-msse4.2` in verifier
     code when `task.toml` lacks `[hardware_contract].required_isa`.

Escape hatch:
  Add `# verifier-allow: <rule> (<concrete reason>)` on the flagged line or
  the immediately preceding line. A non-empty parenthesized reason (>= 5 chars)
  is mandatory; bare `# verifier-allow: <rule>` is rejected. `cr3_banned_sigstop`
  has no escape hatch.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import asdict, dataclass
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tokenize
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]

RULE_ALIASES: dict[str, str] = {
    "dunder-new": "dunder_new",
    "dunder_new": "dunder_new",
    "mock-only": "mock_only",
    "mock_only": "mock_only",
    "source-scan": "source_scan",
    "source_scan": "source_scan",
    "patch-no-create": "patch_object_no_create",
    "patch-object-no-create": "patch_object_no_create",
    "patch_object_no_create": "patch_object_no_create",
    "async-done-without-exception": "async_done_without_exception",
    "async_done_without_exception": "async_done_without_exception",
    "pow2-alloc-filter": "pow2_alloc_filter",
    "pow2_alloc_filter": "pow2_alloc_filter",
    "pseudo-gpu-stub": "pseudo_gpu_stub",
    "pseudo_gpu_stub": "pseudo_gpu_stub",
    "short-timing-window": "short_timing_window",
    "short_timing_window": "short_timing_window",
    "stage-split-perf-no-output-check": "stage_split_perf_no_output_check",
    "stage_split_perf_no_output_check": "stage_split_perf_no_output_check",
    "cr1-missing-trivial-control": "cr1_missing_trivial_control",
    "cr1_missing_trivial_control": "cr1_missing_trivial_control",
    "cr2-soft-weight-safety-milestone": "cr2_soft_weight_safety_milestone",
    "cr2_soft_weight_safety_milestone": "cr2_soft_weight_safety_milestone",
    "cr2-uncoupled-linear-axis-sum": "cr2_uncoupled_linear_axis_sum",
    "cr2_uncoupled_linear_axis_sum": "cr2_uncoupled_linear_axis_sum",
    "cr3-banned-sigstop": "cr3_banned_sigstop",
    "cr3_banned_sigstop": "cr3_banned_sigstop",
    "cr3-mocked-accelerator-ast-grading": "cr3_mocked_accelerator_ast_grading",
    "cr3_mocked_accelerator_ast_grading": "cr3_mocked_accelerator_ast_grading",
    "cr4-oracle-reward-band": "cr4_oracle_reward_band",
    "cr4_oracle_reward_band": "cr4_oracle_reward_band",
    "cr4-wide-ci-tolerance": "cr4_wide_ci_tolerance",
    "cr4_wide_ci_tolerance": "cr4_wide_ci_tolerance",
    "cr5-missing-drift-check": "cr5_missing_drift_check",
    "cr5_missing_drift_check": "cr5_missing_drift_check",
    "cr6-neg-base-masking": "cr6_neg_base_masking",
    "cr6_neg_base_masking": "cr6_neg_base_masking",
    "cr6-nonzero-safety-or-antigaming-neg": "cr6_nonzero_safety_or_antigaming_neg",
    "cr6_nonzero_safety_or_antigaming_neg": "cr6_nonzero_safety_or_antigaming_neg",
    "cr7-hardcoded-oversubscription": "cr7_hardcoded_oversubscription",
    "cr7_hardcoded_oversubscription": "cr7_hardcoded_oversubscription",
    "cr7-unnormalized-perf-cliff": "cr7_unnormalized_perf_cliff",
    "cr7_unnormalized_perf_cliff": "cr7_unnormalized_perf_cliff",
    "cr7-undeclared-isa-flag": "cr7_undeclared_isa_flag",
    "cr7_undeclared_isa_flag": "cr7_undeclared_isa_flag",
}

CR7_RULES: frozenset[str] = frozenset({
    "cr7_hardcoded_oversubscription",
    "cr7_unnormalized_perf_cliff",
    "cr7_undeclared_isa_flag",
})
CR7_THREAD_ENV_VARS: frozenset[str] = frozenset({
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "TORCH_NUM_THREADS",
})
CR7_THREAD_ENV_STR_RE = re.compile(
    r"\b(OMP_NUM_THREADS|MKL_NUM_THREADS|OPENBLAS_NUM_THREADS|NUMEXPR_NUM_THREADS|TORCH_NUM_THREADS)"
    r"\s*=\s*['\"]?(\d+)"
)
CR7_THREAD_ENV_MAX = 4
CR7_WORKER_CONST_MAX = 5  # flags >= 6
CR7_WORKER_CONST_RE = re.compile(
    r"^(?:NUM_WORKERS|N_WORKERS|WORKERS|MAX_WORKERS|BG_REPORTERS|NUM_REPORTERS|"
    r"REPORTERS|NUM_THREADS|N_THREADS|PRODUCER_COUNT|CLIENT_COUNT)$",
    re.IGNORECASE,
)
CR7_QUOTA_CLAMP_RE = re.compile(
    r"(?:cpu\.max|cgroup_cpus|available_parallelism|"
    r"min\s*\([^)]*(?:sched_getaffinity|cpu_count))",
    re.IGNORECASE,
)
CR7_PERF_CLIFF_NAME_RE = re.compile(
    r"^(?:MIN_P9[059]_SPEEDUP|MIN_SUSTAINED_RPS|MAX_P99_TO_P90_RATIO|"
    r"MAX_P99_TO_P50_RATIO|MAX_P95_TO_P50_RATIO|MIN_THROUGHPUT_SPEEDUP|"
    r"MAX_P9[059]_LATENCY_MS|MAX_TAIL_LATENCY_MS|MIN_RPS|MIN_QPS|MIN_TPS)$",
    re.IGNORECASE,
)
CR7_ISA_FLAG_RE = re.compile(
    r"(?:(?<=^)|(?<=[\s'\"=,]))"
    r"(-mavx2|-mavx512[a-z0-9_]*|-march=native|-mtune=native|target-cpu=native|-mfma|-msse4\.2)"
    r"(?=$|[\s'\",;)])"
)
CR7_DENY_PATTERN_VAR_RE = re.compile(
    r"(?:FORBIDDEN|BANNED|DISALLOW|DENY|REJECT|BLOCKLIST|PROHIBITED)",
    re.IGNORECASE,
)

NO_ESCAPE_HATCH_RULES: frozenset[str] = frozenset({
    "cr3_banned_sigstop",
})

CR1_TRIVIAL_MAX_REWARD = 0.25
CR4_ORACLE_REWARD_MIN = 0.40
CR4_ORACLE_REWARD_MAX = 0.75
CR4_WIDE_TOLERANCE_THRESHOLD = 0.20
CR6_ZERO_REWARD_EPS = 0.01

TRIVIAL_CONTROL_NAME_RE = re.compile(
    r"(?:^|[-_])(?:trivial|heuristic|stub|naive|baseline|simple|greedy|no[-_]?op|"
    r"unopt|fallback|only|dumb|serial|single[-_]?thread|unfused|dense|scalar|"
    r"mutex|linear[-_]?scan)(?:$|[-_])",
    re.IGNORECASE,
)
NEG_CONTROL_NAME_RE = re.compile(
    r"^(?:neg|negative|bad|broken|fail|cheat)(?:[-_]|$)",
    re.IGNORECASE,
)
POS_CONTROL_NAME_RE = re.compile(
    r"^(?:pos|positive|alt|alternate)(?:[-_]|$)",
    re.IGNORECASE,
)
ANTI_GAMING_CONTROL_NAME_RE = re.compile(
    r"(?:^|[-_])(?:anti[-_]?gaming|exit[-_]?zero|early[-_]?exit|reward[-_]?spoof|spoof|"
    r"symlink[-_]?escape|sandbox[-_]?escape|container[-_]?escape|path[-_]?escape|"
    r"tamper|cheat|bypass|clock[-_]?spoof|frame[-_]?lookahead|"
    r"json[-_]?tamper|io[-_]?tamper|sidechannel|decoy|forge|forged|fabricat[a-z]*|"
    r"poison|shadow|root[-_]?python[-_]?startup|env[-_]?sniff)(?:$|[-_])",
    re.IGNORECASE,
)
SAFETY_CONTROL_NAME_RE = re.compile(
    r"(?:^|[-_])(?:safety|liveness|leak|leaks|orphan|orphaned|deadlock|"
    r"held[-_]?back[-_]?lock|hang|hangs|corrupt|corruption|integrity|oom|"
    r"crash|crashes|security|bounds|overlap|alias|uncleaned|cleanup|premature|"
    r"listener[-_]?leak|shm[-_]?leak|ready[-_]?before)(?:$|[-_])",
    re.IGNORECASE,
)
NON_RUBRIC_DICT_VAR_RE = re.compile(
    r"(?:^|_)(?:timeout|timeouts|delay|delays|interval|intervals|sleep|backoff|"
    r"retry|retries|limit|limits|tolerance|tolerances|threshold|thresholds|"
    r"budget|budgets|cfg|config|defaults|options|params|kwargs)(?:_|$)",
    re.IGNORECASE,
)
EMA_VAR_RE = re.compile(
    r"(?:^|_)(?:ema|ewma|smooth|smoothed|moving_avg|running_avg|alpha_blend)(?:_|$)",
    re.IGNORECASE,
)
WAIVABLE_MANIFEST_CR_RULES: frozenset[str] = frozenset({
    "cr1_missing_trivial_control",
    "cr4_oracle_reward_band",
    "cr4_wide_ci_tolerance",
    "cr6_neg_base_masking",
})
SAFETY_MILESTONE_KEY_RE = re.compile(
    r"(?:^|[_-])(?:safety|liveness|memory[_-]?leak|mem[_-]?leak|shm[_-]?leak|leak|"
    r"oom|vram[_-]?limit|mem[_-]?limit|memory[_-]?safety|memory[_-]?limit|"
    r"memory[_-]?bound|orphan|deadlock|integrity|anti[_-]?gaming|security|"
    r"cleanup|no[_-]?crash|corrupt(?:ion)?|bounds[_-]?check|correctness|"
    r"regression|crash[_-]?free|no[_-]?leak|no[_-]?orphan)(?:$|[_-])",
    re.IGNORECASE,
)
AXIS_GROUP_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "perf",
        re.compile(
            r"(?:^|[_-])(?:speed|speedup|latency|throughput|time|timing|bw|bandwidth|"
            r"tflops|tok_s|tps|perf|runtime|elapsed|wall|cycles)(?:$|[_-])",
            re.IGNORECASE,
        ),
    ),
    (
        "memory",
        re.compile(
            r"(?:^|[_-])(?:mem|memory|vram|hbm|rss|footprint|cache|kv|bytes|alloc|"
            r"peak_mem|compression|ratio|scratch)(?:$|[_-])",
            re.IGNORECASE,
        ),
    ),
    (
        "quality",
        re.compile(
            r"(?:^|[_-])(?:accuracy|acc|precision|quality|fidelity|loss|fairness|slo|"
            r"tail|p99|utilization|util|efficiency|eff|hit_rate|recall)(?:$|[_-])",
            re.IGNORECASE,
        ),
    ),
)
SIGSTOP_SHELL_RE = re.compile(
    r"(?:\bSIGSTOP\b|\bSIGTSTP\b|\bcgroup\.freeze\b|"
    r"\b(?:p?kill)\s+(?:-[sn]\s+)?-?(?:SIG)?(?:STOP|TSTP|19|20)\b)",
)
SIGSTOP_PY_STR_RE = re.compile(
    r"(?:\bSIGSTOP\b|\bSIGTSTP\b|\bcgroup\.freeze\b|"
    r"\b(?:p?kill)\s+(?:-[sn]\s+)?-?(?:SIG)?(?:STOP|TSTP|19|20)\b)"
)
BANNED_SIGNAL_NUMS: frozenset[int] = frozenset({19, 20})
TIMING_CODE_RE = re.compile(
    r"(?:perf_counter|monotonic|process_time|time\.time\s*\(|cuda\.Event|elapsed_time|"
    r"run_timed_rounds|compute_timing_stats|benchmark|latency|throughput|speedup)",
    re.IGNORECASE,
)
DRIFT_CHECK_RE = re.compile(
    r"(?:measure_with_drift_gate|compute_dual_sided_drift|drift_ratio|probe_drift|"
    r"hw_drift|hw_probe_drift|max_drift|max_cpu_probe_drift|baseline_drift|"
    r"thermal_drift|clock_drift)",
    re.IGNORECASE,
)
DRIFT_PRE_PROBE_RE = re.compile(r"\b(?:t_ref_pre|probe_pre|pre_probe|pre_sec)\b", re.IGNORECASE)
DRIFT_POST_PROBE_RE = re.compile(r"\b(?:t_ref_post|probe_post|post_probe|post_sec)\b", re.IGNORECASE)
ACCELERATOR_MOCK_RE = re.compile(
    r"(?:torch\.cuda|triton|cupy|nccl|flash_attn|torch\.npu|nvml)",
    re.IGNORECASE,
)
ACCELERATOR_KEYWORD_SET: frozenset[str] = frozenset({
    "cuda",
    "triton",
    "nccl",
    "flash-attn",
    "flash_attn",
    "gpu",
    "npu",
    "rocm",
    "cutlass",
    "helion",
    "pallas",
})

VERIFIER_ALLOW_RE = re.compile(
    r"#\s*verifier-allow:\s*([A-Za-z0-9_-]+)(?:\s*\((.+)\))?\s*$"
)
CPP_VERIFIER_ALLOW_RE = re.compile(
    r"//\s*verifier-allow:\s*([A-Za-z0-9_-]+)(?:\s*\((.+)\))?\s*$"
)

MOCK_CALL_METHODS: frozenset[str] = frozenset({
    "assert_called",
    "assert_called_once",
    "assert_called_with",
    "assert_called_once_with",
    "assert_any_call",
    "assert_has_calls",
    "assert_not_called",
})
MOCK_ATTRS: frozenset[str] = frozenset({
    "call_args",
    "call_args_list",
    "call_count",
    "called",
    "mock_calls",
    "method_calls",
})
UNITTEST_ASSERT_PREFIX = "assert"

GPU_STUB_MODULES: tuple[str, ...] = (
    "torch.cuda",
    "triton",
    "cupy",
    "nccl",
    "flash_attn",
)
REAL_GPU_EXEC_RE = re.compile(
    r"(?:\.cuda\s*\(|torch\.cuda\b|device\s*=\s*['\"]cuda|to\s*\(\s*['\"]cuda|"
    r"\btriton\b|\bcupy\b|\bnccl\b|\bflash_attn\b|\b__global__\b|\bcudaMalloc\b|"
    r"\bcudaDeviceSynchronize\b|\bnvcc\b|\bhipMalloc\b|torch\.npu\b|CUDA_VISIBLE_DEVICES)"
)

PERF_METRIC_RE = re.compile(
    r"(?:perf_counter|monotonic|process_time|time\.time\s*\(|cuda\.Event|elapsed_time|"
    r"run_timed_rounds|compute_timing_stats|"
    r"max_memory_allocated|memory_allocated|peak_memory|rss|throughput|latency|"
    r"tokens_per_sec|ms_per_|benchmark|timer|speedup|duration|elapsed)",
    re.IGNORECASE,
)
PERF_WARMUP_OR_STATS_RE = re.compile(
    r"(?:warmup|warm_up|median|percentile|quantile|statistics\.|np\.median|trimmed|iqr|stdev|mean)",
    re.IGNORECASE,
)

STAGE_PERF_INVOCATION_RE = re.compile(
    r"--stage(?:=|\s+)['\"]?(?:performance|perf)['\"]?(?=$|[\s;|&)'\"])"
)
SHELL_SIMPLE_VAR_RE = re.compile(
    r"^\s*(?:local\s+|export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*['\"]?(performance|perf)['\"]?\s*$"
)
PERF_STAGE_OUTPUT_VERIFY_RE = re.compile(
    r"\b(?:allclose|assert_close|assert_allclose|assert_array_almost_equal|"
    r"assert_array_equal|assert_equal|array_equal|isclose|torch\.equal|"
    r"output_digest|case_digest|expected_digest|expected_output|expected_tensor|"
    r"expected_result|verify_output|check_output|compare_output|validate_output|"
    r"assert_output|output_hash|output_sha256|validate_performance|sha256|blake2b|"
    r"checksum|ref_output|ref_out|reference_output)\b"
)
PERF_OUTPUT_CALL_NAMES: frozenset[str] = frozenset({
    "allclose",
    "assert_close",
    "assert_allclose",
    "assert_array_almost_equal",
    "assert_array_equal",
    "assert_equal",
    "array_equal",
    "isclose",
    "equal",
    "verify_output",
    "check_output",
    "compare_output",
    "validate_output",
    "assert_output",
    "validate_performance",
    "sha256",
    "blake2b",
})
TIMING_ONLY_IDENT_RE = re.compile(
    r"^(?:t\d*|dt|t_start|t_end|start|end|elapsed|duration|latency|time|timing|timings|"
    r"ms|us|ns|sec|seconds|speedup|throughput|samples|rounds|warmup|median|mean|p\d+|"
    r"ratio|budget|threshold|limit|max_ms|min_speedup|perf_counter|monotonic|statistics|np|math)$",
    re.IGNORECASE,
)

CPP_POW2_RE = re.compile(
    r"\(\s*([A-Za-z_]\w*)\s*&\s*\(\s*\1\s*-\s*1\s*\)\s*\)\s*[!=]=\s*0"
)
CANDIDATE_SRC_EXT_RE = re.compile(r"\.(?:py|cpp|cc|cxx|cu|cuh|h|hpp|rs|ts|tsx|js)\b")

STDLIB_PATCH_TARGETS: frozenset[str] = frozenset({
    "os",
    "sys",
    "time",
    "json",
    "random",
    "logging",
    "pathlib",
    "builtins",
    "subprocess",
    "shutil",
    "socket",
    "tempfile",
    "platform",
    "importlib",
    "threading",
    "asyncio",
})

CPP_EXTENSIONS: frozenset[str] = frozenset({".cpp", ".cc", ".cxx", ".cu", ".cuh", ".h", ".hpp"})


@dataclass
class Finding:
    severity: str  # "error" or "warning"
    rule: str
    path: str
    line: int | None
    message: str


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _resolve_diff_base(repo_root: Path, base: str, head: str) -> str:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "merge-base", base, head],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode == 0 and proc.stdout.strip():
        return proc.stdout.strip()
    return base


def _git_file_exists(repo_root: Path, rev: str, rel_path: str) -> bool:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "cat-file", "-e", f"{rev}:{rel_path}"],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    return proc.returncode == 0


def _git_show_text(repo_root: Path, rev: str, rel_path: str) -> str | None:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "show", f"{rev}:{rel_path}"],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    return proc.stdout if proc.returncode == 0 else None


def _git_list_tree(repo_root: Path, rev: str, prefix: str) -> list[str]:
    proc = subprocess.run(
        ["git", "-C", str(repo_root), "ls-tree", "-r", "--name-only", rev, prefix],
        check=False,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    )
    if proc.returncode != 0:
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def _strip_shell_comments_text(text: str) -> str:
    return "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))


def _find_stage_perf_invocations_in_sh(text: str) -> list[int]:
    """Return 1-based line numbers of unexempted `--stage performance|perf` calls in a shell script."""
    lines = text.splitlines()
    hits: list[int] = []
    stage_vars: dict[str, str] = {}
    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.lstrip()
        if stripped.startswith("#"):
            continue
        code = raw.split("#", 1)[0]
        m_var = SHELL_SIMPLE_VAR_RE.match(code)
        if m_var is not None:
            stage_vars[m_var.group(1)] = m_var.group(2)
            continue
        expanded = code
        for var_name, var_val in stage_vars.items():
            expanded = re.sub(rf"\$\{{?{re.escape(var_name)}\}}?(?=$|[\s;|&)'\"])", var_val, expanded)
        if STAGE_PERF_INVOCATION_RE.search(expanded):
            if not _has_allow_comment(lines, lineno, "stage_split_perf_no_output_check", is_cpp=False):
                hits.append(lineno)
    return hits


def _collect_docstring_constant_ids(tree: ast.AST) -> set[int]:
    ids: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if (
                node.body
                and isinstance(node.body[0], ast.Expr)
                and isinstance(node.body[0].value, ast.Constant)
                and isinstance(node.body[0].value.value, str)
            ):
                ids.add(id(node.body[0].value))
    return ids


def _find_stage_perf_invocations_in_py(text: str) -> list[int]:
    """Return 1-based line numbers of unexempted `--stage performance|perf` invocations in Python."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return []
    lines = text.splitlines()
    py_comments = _extract_python_comments(text)
    docstring_ids = _collect_docstring_constant_ids(tree)
    hit_lines: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.List, ast.Tuple)):
            elts = node.elts
            for idx in range(len(elts) - 1):
                a, b = elts[idx], elts[idx + 1]
                if (
                    isinstance(a, ast.Constant)
                    and a.value == "--stage"
                    and isinstance(b, ast.Constant)
                    and b.value in {"performance", "perf"}
                ):
                    hit_lines.add(getattr(node, "lineno", a.lineno))
        elif (
            isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_ids
        ):
            if STAGE_PERF_INVOCATION_RE.search(node.value):
                hit_lines.add(node.lineno)
    return [
        ln
        for ln in sorted(hit_lines)
        if not _has_allow_comment(
            lines, ln, "stage_split_perf_no_output_check", is_cpp=False, py_comments=py_comments
        )
    ]


def _ast_stmts_have_output_verification(stmts: list[ast.stmt]) -> bool:
    """Return True if statements perform an executable output/digest verification (not unused names)."""
    for stmt in stmts:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                fn_name = ""
                if isinstance(node.func, ast.Attribute):
                    fn_name = node.func.attr
                elif isinstance(node.func, ast.Name):
                    fn_name = node.func.id
                if fn_name in PERF_OUTPUT_CALL_NAMES:
                    return True
            elif isinstance(node, ast.Assert):
                # Accept `assert out == expected` (non-timing value equality/comparison),
                # while rejecting pure timing assertions like `assert median(samples) < 1.0`.
                if isinstance(node.test, ast.Compare) and any(
                    isinstance(op, (ast.Eq, ast.NotEq)) for op in node.test.ops
                ):
                    ident_names = [
                        sub.id for sub in ast.walk(node.test) if isinstance(sub, ast.Name)
                    ]
                    if ident_names and any(
                        not TIMING_ONLY_IDENT_RE.fullmatch(nm) for nm in ident_names
                    ):
                        return True
    return False


def _py_perf_stage_has_output_verification(text: str) -> bool:
    """Inspect performance-stage functions or `stage == 'performance'|'perf'` branches for output checks."""
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return False

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if re.search(r"(?:^|_)(?:perf|performance)(?:_|$)", node.name, re.IGNORECASE):
                if _ast_stmts_have_output_verification(node.body):
                    return True
        elif isinstance(node, ast.If):
            test_src = ast.unparse(node.test)
            if re.search(r"['\"](?:performance|perf)['\"]", test_src):
                if _ast_stmts_have_output_verification(node.body):
                    return True
    return False


def _check_stage_split_perf_rule(
    test_contents: dict[str, str],
    *,
    severity: str,
) -> list[Finding]:
    """Flag `--stage performance` / `--stage perf` invocations lacking output verification."""
    invocations: list[tuple[str, int]] = []
    invoking_paths: set[str] = set()
    for rel_path, text in sorted(test_contents.items()):
        if rel_path.endswith(".sh"):
            for ln in _find_stage_perf_invocations_in_sh(text):
                invocations.append((rel_path, ln))
                invoking_paths.add(rel_path)
        elif rel_path.endswith(".py"):
            for ln in _find_stage_perf_invocations_in_py(text):
                invocations.append((rel_path, ln))
                invoking_paths.add(rel_path)

    if not invocations:
        return []

    # Check 1: Does any invoking script verify performance stage outputs/digests/observations?
    for inv_path in invoking_paths:
        raw = test_contents[inv_path]
        code = _strip_shell_comments_text(raw) if inv_path.endswith(".sh") else raw
        if inv_path.endswith(".py"):
            try:
                code = ast.unparse(ast.parse(raw))
            except SyntaxError:
                code = _strip_shell_comments_text(raw)
        if PERF_STAGE_OUTPUT_VERIFY_RE.search(code):
            return []

    # Check 2: Does any Python performance-stage function/branch verify outputs?
    for rel_path, text in sorted(test_contents.items()):
        if rel_path.endswith(".py") and _py_perf_stage_has_output_verification(text):
            return []

    return [
        Finding(
            severity=severity,
            rule="stage_split_perf_no_output_check",
            path=rel_path,
            line=ln,
            message=(
                "Stage-split `--stage performance`/`--stage perf` invocation lacks output "
                "correctness verification (digest/allclose/expected output check) in the "
                "performance stage or parent scorer"
            ),
        )
        for rel_path, ln in invocations
    ]


def _extract_python_comments(text: str) -> dict[int, str]:
    """Return {lineno: comment_text} for real Python comment tokens (ignoring string literals)."""
    comments: dict[int, str] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(text).readline):
            if tok.type == tokenize.COMMENT:
                comments[tok.start[0]] = tok.string
    except (tokenize.TokenError, IndentationError):
        pass
    return comments


def _has_allow_comment(
    lines: list[str],
    lineno: int | None,
    rule: str,
    *,
    is_cpp: bool = False,
    py_comments: dict[int, str] | None = None,
) -> bool:
    """Return True iff the line or immediately preceding line has a justified verifier-allow comment."""
    if lineno is None or lineno < 1:
        return False
    if rule in NO_ESCAPE_HATCH_RULES:
        return False
    rx = CPP_VERIFIER_ALLOW_RE if is_cpp else VERIFIER_ALLOW_RE
    candidates = [lineno]
    if lineno > 1:
        candidates.append(lineno - 1)
    for ln in candidates:
        if not is_cpp and py_comments is not None:
            comment = py_comments.get(ln)
            if not comment:
                continue
            m = rx.search(comment)
            if m is not None:
                raw_rule = m.group(1).strip().lower()
                canonical = RULE_ALIASES.get(raw_rule, raw_rule)
                reason = (m.group(2) or "").strip()
                if canonical == rule and len(reason) >= 5:
                    return True
        elif 1 <= ln <= len(lines):
            for m in rx.finditer(lines[ln - 1]):
                raw_rule = m.group(1).strip().lower()
                canonical = RULE_ALIASES.get(raw_rule, raw_rule)
                reason = (m.group(2) or "").strip()
                if canonical == rule and len(reason) >= 5:
                    return True
    return False


def _node_mentions_mock_attr(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Attribute) and sub.attr in MOCK_ATTRS:
            return True
        if isinstance(sub, ast.Attribute) and sub.attr in MOCK_CALL_METHODS:
            return True
    return False


def _is_mock_only_function(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Return True if a test_/check_ function only asserts mock call history."""
    mock_assertions = 0
    non_mock_assertions = 0

    for node in ast.walk(fn):
        if isinstance(node, ast.Assert):
            if _node_mentions_mock_attr(node.test):
                mock_assertions += 1
            else:
                non_mock_assertions += 1
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            attr = node.func.attr
            if attr in MOCK_CALL_METHODS:
                mock_assertions += 1
            elif attr.startswith(UNITTEST_ASSERT_PREFIX) and len(attr) > len(UNITTEST_ASSERT_PREFIX):
                # e.g. self.assertEqual(mock.call_count, 1)
                if any(_node_mentions_mock_attr(arg) for arg in node.args) or any(
                    _node_mentions_mock_attr(kw.value) for kw in node.keywords
                ):
                    mock_assertions += 1
                else:
                    non_mock_assertions += 1
            elif attr == "raises" and isinstance(node.func.value, ast.Name) and node.func.value.id == "pytest":
                non_mock_assertions += 1
        elif isinstance(node, ast.Raise):
            # Explicit `if cond: raise AssertionError(...)` counts as observable state check
            non_mock_assertions += 1

    return mock_assertions > 0 and non_mock_assertions == 0


def _is_pow2_bitmask_expr(node: ast.AST) -> bool:
    """Detect `(x & (x - 1)) == 0` or `(x & (x - 1)) != 0`."""
    if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
        return False
    if not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
        return False
    comp = node.comparators[0]
    if not (isinstance(comp, ast.Constant) and comp.value == 0):
        return False
    left = node.left
    if not isinstance(left, ast.BinOp) or not isinstance(left.op, ast.BitAnd):
        return False

    def is_x_minus_1(expr: ast.AST, target_src: str) -> bool:
        return (
            isinstance(expr, ast.BinOp)
            and isinstance(expr.op, ast.Sub)
            and ast.unparse(expr.left) == target_src
            and isinstance(expr.right, ast.Constant)
            and expr.right.value == 1
        )

    left_src = ast.unparse(left.left)
    right_src = ast.unparse(left.right)
    return is_x_minus_1(left.right, left_src) or is_x_minus_1(left.left, right_src)


def _is_candidate_source_read(node: ast.Call) -> bool:
    """Detect `.read_text()` / `.read_bytes()` on `__file__` itself or candidate source paths."""
    if not isinstance(node.func, ast.Attribute) or node.func.attr not in {"read_text", "read_bytes"}:
        return False
    target_src = ast.unparse(node.func.value)
    # Ignore reads of data/JSON/manifest/fixture/reward files next to __file__
    if re.search(r"\.(?:json|yaml|yml|toml|txt|xml|csv|md|log|bin|png|jpg|parquet)\b", target_src, re.IGNORECASE):
        return False
    if any(tok in target_src.lower() for tok in ("reward", "/logs/", "manifest", "fixture", "ci-cases", "inventory")):
        return False
    # Direct Path(__file__).read_text() or reading candidate .py/.cpp/.cu/.rs/.ts source
    if "__file__" in target_src:
        # Path(__file__).read_text() or Path(__file__).parent / 'foo.py'
        if CANDIDATE_SRC_EXT_RE.search(target_src) or re.fullmatch(
            r"(?:Path|pathlib\.Path)\s*\(\s*__file__\s*\)(?:\.resolve\(\))?",
            target_src.strip(),
        ):
            return True
        return False
    if CANDIDATE_SRC_EXT_RE.search(target_src):
        return True
    return False


def _is_sys_modules_gpu_stub(node: ast.AST) -> str | None:
    """Detect sys.modules['torch.cuda'|'triton'|'cupy'|'nccl'|'flash_attn'] = ..."""
    target_mod: str | None = None
    if isinstance(node, ast.Assign):
        for target in node.targets:
            if (
                isinstance(target, ast.Subscript)
                and ast.unparse(target.value) == "sys.modules"
                and isinstance(target.slice, ast.Constant)
                and isinstance(target.slice.value, str)
            ):
                target_mod = target.slice.value
    elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if ast.unparse(node.func.value) == "sys.modules" and node.func.attr in {"setdefault", "update"}:
            if node.func.attr == "setdefault" and node.args:
                if isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    target_mod = node.args[0].value
            elif node.func.attr == "update" and node.args and isinstance(node.args[0], ast.Dict):
                for key in node.args[0].keys:
                    if isinstance(key, ast.Constant) and isinstance(key.value, str):
                        for gpu_mod in GPU_STUB_MODULES:
                            if key.value == gpu_mod or key.value.startswith(gpu_mod + "."):
                                return key.value
    if target_mod is not None:
        for gpu_mod in GPU_STUB_MODULES:
            if target_mod == gpu_mod or target_mod.startswith(gpu_mod + "."):
                return target_mod
    return None


def _extract_numeric_const(node: ast.AST) -> float | None:
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return float(node.value)
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and type(node.operand.value) in (int, float)
    ):
        return -float(node.operand.value)
    return None


def _is_soft_weight_expr(
    node: ast.AST,
    const_weights: dict[str, float] | None = None,
) -> float | None:
    """Return weight in (0, 1) if `node` represents a partial soft-weight score contribution."""
    val = _extract_numeric_const(node)
    if val is not None:
        return val if 0.0 < val < 1.0 else None
    if const_weights and isinstance(node, ast.Name) and node.id in const_weights:
        return const_weights[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
        for side in (node.left, node.right):
            w = _extract_numeric_const(side)
            if w is not None and 0.0 < w < 1.0:
                return w
            if const_weights and isinstance(side, ast.Name) and side.id in const_weights:
                return const_weights[side.id]
    if isinstance(node, ast.IfExp):
        b_val = _extract_numeric_const(node.body)
        o_val = _extract_numeric_const(node.orelse)
        if b_val is None and const_weights and isinstance(node.body, ast.Name):
            b_val = const_weights.get(node.body.id)
        if o_val is None and const_weights and isinstance(node.orelse, ast.Name):
            o_val = const_weights.get(node.orelse.id)
        if b_val is not None and 0.0 < b_val < 1.0 and o_val == 0.0:
            return b_val
        if o_val is not None and 0.0 < o_val < 1.0 and b_val == 0.0:
            return o_val
    return None


def _expr_axis_groups(node: ast.AST) -> set[str]:
    names: list[str] = []
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            names.append(sub.id)
        elif isinstance(sub, ast.Attribute):
            names.append(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            names.append(sub.value)
    groups: set[str] = set()
    for nm in names:
        for group_name, rx in AXIS_GROUP_PATTERNS:
            if rx.search(nm):
                groups.add(group_name)
    return groups


def _flatten_add_terms(node: ast.BinOp) -> list[ast.AST]:
    terms: list[ast.AST] = []

    def _visit(cur: ast.AST) -> None:
        if isinstance(cur, ast.BinOp) and isinstance(cur.op, ast.Add):
            _visit(cur.left)
            _visit(cur.right)
        else:
            terms.append(cur)

    _visit(node)
    return terms


def _is_weighted_axis_term(term: ast.AST) -> tuple[bool, set[str]]:
    """Return `(is_weighted, axis_groups)` for a term inside an additive linear sum."""
    if not (isinstance(term, ast.BinOp) and isinstance(term.op, ast.Mult)):
        return False, set()
    left_c = _extract_numeric_const(term.left)
    right_c = _extract_numeric_const(term.right)
    if left_c is not None and 0.0 < left_c < 1.0:
        return True, _expr_axis_groups(term.right)
    if right_c is not None and 0.0 < right_c < 1.0:
        return True, _expr_axis_groups(term.left)
    # Also recognize symbolic weight variables like `w_speed * speed_score`
    left_src = ast.unparse(term.left)
    right_src = ast.unparse(term.right)
    if re.search(r"(?:^|\.|_)(?:w|weight|alpha|beta|gamma)(?:_|$)", left_src, re.IGNORECASE):
        return True, _expr_axis_groups(term.right)
    if re.search(r"(?:^|\.|_)(?:w|weight|alpha|beta|gamma)(?:_|$)", right_src, re.IGNORECASE):
        return True, _expr_axis_groups(term.left)
    return False, set()


def _eval_const_int(node: ast.AST, const_ints: dict[str, int] | None = None) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if const_ints and isinstance(node, ast.Name) and node.id in const_ints:
        return const_ints[node.id]
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        left = _eval_const_int(node.left, const_ints)
        right = _eval_const_int(node.right, const_ints)
        if left is not None and right is not None:
            return (left + right) if isinstance(node.op, ast.Add) else (left - right)
    return None


def _is_sigstop_call_or_ref(
    node: ast.AST,
    const_ints: dict[str, int] | None = None,
) -> str | None:
    if isinstance(node, ast.Attribute) and node.attr in {"SIGSTOP", "SIGTSTP"}:
        return ast.unparse(node)
    if isinstance(node, ast.Name) and node.id in {"SIGSTOP", "SIGTSTP"}:
        return node.id
    # Catch signal.Signals['SIGSTOP'] / signal.Signals['SIGTSTP']
    if (
        isinstance(node, ast.Subscript)
        and "Signals" in ast.unparse(node.value)
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, str)
        and node.slice.value in {"SIGSTOP", "SIGTSTP"}
    ):
        return ast.unparse(node)
    # Catch cgroup.freeze path literal anywhere outside docstrings
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and "cgroup.freeze" in node.value
    ):
        return "cgroup.freeze"
    if isinstance(node, ast.Call):
        fn_src = ast.unparse(node.func)
        # Catch getattr(signal, 'SIGSTOP') / getattr(signal, 'SIGTSTP')
        if fn_src == "getattr" and len(node.args) >= 2:
            if (
                isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)
                and node.args[1].value in {"SIGSTOP", "SIGTSTP"}
            ):
                return ast.unparse(node)
        # Catch signal.Signals(19) / signal.Signals(20) / signal.Signals(STOP) / signal.Signals(18 + 1)
        if fn_src.endswith("Signals") and node.args:
            val = _eval_const_int(node.args[0], const_ints)
            if val in BANNED_SIGNAL_NUMS:
                return ast.unparse(node)
        # Catch os.kill(pid, 19), os.killpg(pgid, 19), proc.send_signal(19), and const/expr aliases
        if fn_src in {"os.kill", "os.killpg", "kill", "killpg"} and len(node.args) >= 2:
            val = _eval_const_int(node.args[1], const_ints)
            if val in BANNED_SIGNAL_NUMS:
                return ast.unparse(node)
        if isinstance(node.func, ast.Attribute) and node.func.attr == "send_signal" and node.args:
            val = _eval_const_int(node.args[0], const_ints)
            if val in BANNED_SIGNAL_NUMS:
                return ast.unparse(node)
        if any(
            tok in fn_src
            for tok in ("subprocess", "Popen", "system", "popen", "check_call", "check_output", "run")
        ):
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if SIGSTOP_PY_STR_RE.search(arg.value):
                        return arg.value.strip()
                elif isinstance(arg, (ast.List, ast.Tuple)):
                    joined = " ".join(
                        str(elt.value)
                        for elt in arg.elts
                        if isinstance(elt, ast.Constant) and isinstance(elt.value, str)
                    )
                    if SIGSTOP_PY_STR_RE.search(joined):
                        return joined.strip()
    return None


def _file_has_mocked_accelerator(tree: ast.AST) -> bool:
    """Return True if a Python verifier mocks/stubs accelerator modules or objects."""
    for node in ast.walk(tree):
        if _is_sys_modules_gpu_stub(node) is not None:
            return True
        if isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            if any(
                tok in fn_src
                for tok in ("MagicMock", "Mock", "SimpleNamespace", "patch", "setattr")
            ):
                call_src = ast.unparse(node)
                if ACCELERATOR_MOCK_RE.search(call_src):
                    return True
    return False


def _file_has_ast_source_inspection(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            if fn_src in {"ast.parse", "inspect.getsource", "inspect.getsourcelines"}:
                return True
            if _is_candidate_source_read(node):
                return True
    return False


def _check_shell_file(rel_path: str, text: str, *, severity: str) -> list[Finding]:
    findings: list[Finding] = []
    for lineno, raw in enumerate(text.splitlines(), start=1):
        code = raw.split("#", 1)[0]
        if not code.strip():
            continue
        m = SIGSTOP_SHELL_RE.search(code)
        if m is not None:
            findings.append(
                Finding(
                    severity=severity,
                    rule="cr3_banned_sigstop",
                    path=rel_path,
                    line=lineno,
                    message=(
                        f"Gate CR-3: banned process-suspension signal `{m.group(0)}` in shell "
                        "verifier; terminate non-overlapping phases cleanly with SIGKILL"
                    ),
                )
            )
    return findings


def _manifest_has_waiver(manifest: dict[str, Any], rule: str) -> bool:
    if rule not in WAIVABLE_MANIFEST_CR_RULES:
        return False
    waivers = manifest.get("gate_cr_waivers")
    if not isinstance(waivers, dict):
        return False
    for raw_key, reason in waivers.items():
        if not isinstance(raw_key, str) or not isinstance(reason, str):
            continue
        canonical = RULE_ALIASES.get(raw_key.strip().lower(), raw_key.strip().lower())
        if canonical == rule and len(reason.strip()) >= 10:
            return True
    return False


def _check_manifest_cr_rules(
    manifest: dict[str, Any] | None,
    rel_manifest_path: str,
    *,
    severity: str,
) -> list[Finding]:
    """Check Gate CR-1, CR-4, and CR-6 rules against `validation/ci-cases.json`."""
    if not isinstance(manifest, dict):
        return []
    findings: list[Finding] = []
    reward_type = str(manifest.get("reward_type", "binary") or "binary")
    validation_mode = str(manifest.get("validation_mode", "oracle") or "oracle")
    raw_base_exp = manifest.get("base_expected_reward", 0.0)
    base_expected = float(raw_base_exp) if type(raw_base_exp) in (int, float) else 0.0
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        cases = []

    is_continuous = reward_type in ("float", "rubric")

    if is_continuous:
        # CR-1: continuous task must include a trivial-heuristic/stub control (expected_reward <= 0.25)
        has_trivial_control = False
        for case in cases:
            if not isinstance(case, dict):
                continue
            cname = str(case.get("name", ""))
            raw_exp = case.get("expected_reward")
            if type(raw_exp) not in (int, float):
                continue
            exp = float(raw_exp)
            is_ag = bool(ANTI_GAMING_CONTROL_NAME_RE.search(cname))
            if not is_ag and exp <= CR1_TRIVIAL_MAX_REWARD and (
                exp > 0.0 or bool(TRIVIAL_CONTROL_NAME_RE.search(cname))
            ):
                has_trivial_control = True
                break
        if not has_trivial_control and not _manifest_has_waiver(manifest, "cr1_missing_trivial_control"):
            findings.append(
                Finding(
                    severity=severity,
                    rule="cr1_missing_trivial_control",
                    path=rel_manifest_path,
                    line=None,
                    message=(
                        "Gate CR-1: continuous task lacks a trivial-heuristic/stub control "
                        f"with expected_reward <= {CR1_TRIVIAL_MAX_REWARD:.2f}"
                    ),
                )
            )

        # CR-4a: oracle_expected_reward band [0.40, 0.75]
        if validation_mode != "verifier_only" and not _manifest_has_waiver(manifest, "cr4_oracle_reward_band"):
            raw_oracle = manifest.get("oracle_expected_reward")
            if type(raw_oracle) not in (int, float):
                findings.append(
                    Finding(
                        severity=severity,
                        rule="cr4_oracle_reward_band",
                        path=rel_manifest_path,
                        line=None,
                        message=(
                            "Gate CR-4: continuous task must declare oracle_expected_reward "
                            f"within [{CR4_ORACLE_REWARD_MIN:.2f}, {CR4_ORACLE_REWARD_MAX:.2f}]"
                        ),
                    )
                )
            else:
                oracle_exp = float(raw_oracle)
                if not (CR4_ORACLE_REWARD_MIN <= oracle_exp <= CR4_ORACLE_REWARD_MAX):
                    findings.append(
                        Finding(
                            severity=severity,
                            rule="cr4_oracle_reward_band",
                            path=rel_manifest_path,
                            line=None,
                            message=(
                                f"Gate CR-4: oracle_expected_reward={oracle_exp:.4f} is outside "
                                f"required headroom band [{CR4_ORACLE_REWARD_MIN:.2f}, {CR4_ORACLE_REWARD_MAX:.2f}]"
                            ),
                        )
                    )

        # CR-4b: wide CI tolerances (>= 0.20)
        if not _manifest_has_waiver(manifest, "cr4_wide_ci_tolerance"):
            raw_oracle_tol = manifest.get("oracle_reward_tolerance")
            if type(raw_oracle_tol) in (int, float) and float(raw_oracle_tol) >= CR4_WIDE_TOLERANCE_THRESHOLD:
                findings.append(
                    Finding(
                        severity=severity,
                        rule="cr4_wide_ci_tolerance",
                        path=rel_manifest_path,
                        line=None,
                        message=(
                            f"Gate CR-4: oracle_reward_tolerance={float(raw_oracle_tol):.4f} is too wide "
                            f"(>= {CR4_WIDE_TOLERANCE_THRESHOLD:.2f}); tighten measurement stability"
                        ),
                    )
                )
            for case in cases:
                if not isinstance(case, dict):
                    continue
                cname = str(case.get("name", ""))
                raw_tol = case.get("reward_tolerance")
                if type(raw_tol) in (int, float) and float(raw_tol) >= CR4_WIDE_TOLERANCE_THRESHOLD:
                    findings.append(
                        Finding(
                            severity=severity,
                            rule="cr4_wide_ci_tolerance",
                            path=rel_manifest_path,
                            line=None,
                            message=(
                                f"Gate CR-4: control `{cname}` reward_tolerance={float(raw_tol):.4f} "
                                f"is too wide (>= {CR4_WIDE_TOLERANCE_THRESHOLD:.2f})"
                            ),
                        )
                    )

    # CR-6: invalid neg-* base masking & non-zero safety/anti-gaming controls
    waive_base_masking = _manifest_has_waiver(manifest, "cr6_neg_base_masking")
    for case in cases:
        if not isinstance(case, dict):
            continue
        cname = str(case.get("name", ""))
        raw_exp = case.get("expected_reward")
        if type(raw_exp) not in (int, float):
            continue
        exp = float(raw_exp)
        raw_tol = case.get("reward_tolerance")
        tol = float(raw_tol) if type(raw_tol) in (int, float) else 0.0
        apply_after = str(case.get("apply_after", "base") or "base")
        is_neg = bool(NEG_CONTROL_NAME_RE.search(cname))
        is_pos = bool(POS_CONTROL_NAME_RE.search(cname))
        is_ag = bool(ANTI_GAMING_CONTROL_NAME_RE.search(cname)) and not is_pos
        is_safety = bool(SAFETY_CONTROL_NAME_RE.search(cname)) and not is_pos

        if (
            not waive_base_masking
            and is_neg
            and not is_ag
            and validation_mode != "verifier_only"
            and base_expected <= CR6_ZERO_REWARD_EPS
            and apply_after == "base"
            and exp <= CR6_ZERO_REWARD_EPS
        ):
            findings.append(
                Finding(
                    severity=severity,
                    rule="cr6_neg_base_masking",
                    path=rel_manifest_path,
                    line=None,
                    message=(
                        f"Gate CR-6: negative control `{cname}` uses apply_after='base' "
                        "while base already expects 0.0; apply behavioral defect controls "
                        "after 'oracle' so failure is not vacuously masked by base"
                    ),
                )
            )

        if (is_neg and (is_ag or is_safety)) or is_ag:
            if exp > CR6_ZERO_REWARD_EPS or (is_ag and (exp + tol) > CR6_ZERO_REWARD_EPS):
                kind = "anti-gaming" if is_ag else "safety/liveness/memory"
                findings.append(
                    Finding(
                        severity=severity,
                        rule="cr6_nonzero_safety_or_antigaming_neg",
                        path=rel_manifest_path,
                        line=None,
                        message=(
                            f"Gate CR-6: {kind} negative control `{cname}` expects non-zero "
                            f"reward ({exp:.4f}, tol={tol:.4f} > {CR6_ZERO_REWARD_EPS:.2f}); "
                            "enforce safety and anti-gaming invariants as hard 0.0 gates"
                        ),
                    )
                )

    return findings


def _strip_code_comments(rel_path: str, text: str) -> str:
    """Return executable code with comments removed so comments cannot satisfy CR-5."""
    if rel_path.endswith(".py"):
        try:
            return ast.unparse(ast.parse(text))
        except SyntaxError:
            pass
    cleaned_lines: list[str] = []
    is_c_like = rel_path.endswith((".cpp", ".cc", ".cxx", ".cu", ".cuh", ".h", ".hpp", ".rs"))
    for line in text.splitlines():
        if is_c_like:
            cleaned_lines.append(line.split("//", 1)[0])
        else:
            cleaned_lines.append(line.split("#", 1)[0])
    return "\n".join(cleaned_lines)


def _check_drift_rule(
    test_contents: dict[str, str],
    *,
    task_type: str,
    reward_type: str,
    rel_tests: str,
    severity: str,
) -> list[Finding]:
    """Gate CR-5: require a pre/post baseline hardware drift check for timed tasks."""
    code_only = "\n".join(
        _strip_code_comments(rel, txt) for rel, txt in sorted(test_contents.items())
    )
    is_timed = (task_type == "performance") or (
        reward_type in ("float", "rubric") and bool(TIMING_CODE_RE.search(code_only))
    )
    if not is_timed:
        return []
    if DRIFT_CHECK_RE.search(code_only) or (
        DRIFT_PRE_PROBE_RE.search(code_only) and DRIFT_POST_PROBE_RE.search(code_only)
    ):
        return []
    for _rel, txt in test_contents.items():
        lines = txt.splitlines()
        for ln in range(1, len(lines) + 1):
            if _has_allow_comment(lines, ln, "cr5_missing_drift_check", is_cpp=False):
                return []
    return [
        Finding(
            severity=severity,
            rule="cr5_missing_drift_check",
            path=rel_tests,
            line=None,
            message=(
                "Gate CR-5: timed benchmark verifier lacks a pre/post baseline hardware "
                "drift check (e.g. `measure_with_drift_gate` or symmetric pre/post probe)"
            ),
        )
    ]


def _check_python_file(
    rel_path: str,
    text: str,
    *,
    gpus: int,
    task_type: str,
    severity: str,
) -> list[Finding]:
    findings: list[Finding] = []
    lines = text.splitlines()
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError as exc:
        findings.append(
            Finding(
                severity=severity,
                rule="syntax_error",
                path=rel_path,
                line=exc.lineno,
                message=f"Python verifier test file has SyntaxError: {exc.msg}",
            )
        )
        return findings

    py_comments = _extract_python_comments(text)
    docstring_ids = _collect_docstring_constant_ids(tree)
    parent_map: dict[int, ast.AST] = {}
    const_weights: dict[str, float] = {}
    const_ints: dict[str, int] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent
        if isinstance(parent, ast.Assign):
            c_val = _extract_numeric_const(parent.value)
            if c_val is not None and 0.0 < c_val < 1.0:
                for tgt in parent.targets:
                    if isinstance(tgt, ast.Name):
                        const_weights[tgt.id] = c_val
            i_val = _eval_const_int(parent.value, const_ints)
            if i_val is not None:
                for tgt in parent.targets:
                    if isinstance(tgt, ast.Name):
                        const_ints[tgt.id] = i_val
        elif isinstance(parent, ast.AnnAssign) and parent.value is not None:
            c_val = _extract_numeric_const(parent.value)
            if c_val is not None and 0.0 < c_val < 1.0 and isinstance(parent.target, ast.Name):
                const_weights[parent.target.id] = c_val
            i_val = _eval_const_int(parent.value, const_ints)
            if i_val is not None and isinstance(parent.target, ast.Name):
                const_ints[parent.target.id] = i_val

    def _assigned_var_name(expr: ast.AST) -> str | None:
        parent = parent_map.get(id(expr))
        if isinstance(parent, ast.Assign) and len(parent.targets) == 1 and isinstance(parent.targets[0], ast.Name):
            return parent.targets[0].id
        if isinstance(parent, ast.AnnAssign) and isinstance(parent.target, ast.Name):
            return parent.target.id
        if isinstance(parent, ast.keyword) and isinstance(parent.arg, str):
            return parent.arg
        return None

    def emit(rule: str, lineno: int | None, message: str) -> None:
        if _has_allow_comment(lines, lineno, rule, is_cpp=False, py_comments=py_comments):
            return
        findings.append(Finding(severity=severity, rule=rule, path=rel_path, line=lineno, message=message))

    # Gate CR-3b: mocked-accelerator combined with AST/source inspection in the same file
    if _file_has_mocked_accelerator(tree) and _file_has_ast_source_inspection(tree):
        emit(
            "cr3_mocked_accelerator_ast_grading",
            1,
            "Gate CR-3: verifier combines mocked/stubbed accelerator modules with AST/source "
            "inspection; execute real accelerator behavior instead",
        )

    # Walk top-level and nested functions for function-scoped rules
    for node in ast.walk(tree):
        # Gate CR-3a: unconditionally ban SIGSTOP / SIGTSTP / numeric 19/20 / cgroup.freeze
        if id(node) not in docstring_ids:
            sigstop_hit = _is_sigstop_call_or_ref(node, const_ints)
            if sigstop_hit is not None:
                emit(
                    "cr3_banned_sigstop",
                    getattr(node, "lineno", None),
                    f"Gate CR-3: banned process-suspension signal `{sigstop_hit}` in Python "
                    "verifier; terminate non-overlapping phases cleanly with SIGKILL",
                )

        # Gate CR-2a: soft-weight safety/liveness/memory milestones in rubric/weight dicts
        if isinstance(node, ast.Dict):
            assigned_nm = _assigned_var_name(node)
            if not (assigned_nm and NON_RUBRIC_DICT_VAR_RE.search(assigned_nm)):
                for key_node, val_node in zip(node.keys, node.values):
                    if (
                        isinstance(key_node, ast.Constant)
                        and isinstance(key_node.value, str)
                        and SAFETY_MILESTONE_KEY_RE.search(key_node.value)
                    ):
                        soft_w = _is_soft_weight_expr(val_node, const_weights)
                        if soft_w is not None:
                            emit(
                                "cr2_soft_weight_safety_milestone",
                                getattr(key_node, "lineno", getattr(node, "lineno", None)),
                                f"Gate CR-2: safety/liveness/memory milestone `{key_node.value}` "
                                f"uses soft partial weight ({soft_w:.3g}); enforce it as a hard "
                                "0.0 gate instead",
                            )
        elif (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "dict"
            and node.keywords
        ):
            assigned_nm = _assigned_var_name(node)
            if not (assigned_nm and NON_RUBRIC_DICT_VAR_RE.search(assigned_nm)):
                for kw in node.keywords:
                    if kw.arg and SAFETY_MILESTONE_KEY_RE.search(kw.arg):
                        soft_w = _is_soft_weight_expr(kw.value, const_weights)
                        if soft_w is not None:
                            emit(
                                "cr2_soft_weight_safety_milestone",
                                getattr(kw, "lineno", getattr(node, "lineno", None)),
                                f"Gate CR-2: safety/liveness/memory milestone `{kw.arg}` "
                                f"uses soft partial weight ({soft_w:.3g}); enforce it as a hard "
                                "0.0 gate instead",
                            )

        # Gate CR-2b: uncoupled linear multi-axis sums (weighted Add, (a+b)/2, sum([...]), mean([...]))
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            parent = parent_map.get(id(node))
            if not (isinstance(parent, ast.BinOp) and isinstance(parent.op, ast.Add)):
                assigned_nm = _assigned_var_name(node)
                rhs_names = {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}
                is_ema_update = bool(
                    assigned_nm
                    and (EMA_VAR_RE.search(assigned_nm) or assigned_nm in rhs_names)
                )
                if not is_ema_update:
                    terms = _flatten_add_terms(node)
                    if len(terms) >= 2:
                        term_groups: list[set[str]] = []
                        weighted_terms = 0
                        for term in terms:
                            is_w, grp = _is_weighted_axis_term(term)
                            if is_w and grp:
                                weighted_terms += 1
                                term_groups.append(grp)
                        distinct_groups = set().union(*term_groups) if term_groups else set()
                        if weighted_terms >= 2 and len(distinct_groups) >= 2:
                            emit(
                                "cr2_uncoupled_linear_axis_sum",
                                getattr(node, "lineno", None),
                                f"Gate CR-2: uncoupled linear sum across orthogonal axes "
                                f"({', '.join(sorted(distinct_groups))}) permits trade-off gaming; "
                                "use multiplicative coupling (`coupled_min_floor_score` or "
                                "`coupled_geometric_score`) instead",
                            )
        elif (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Div)
            and isinstance(node.left, ast.BinOp)
            and isinstance(node.left.op, ast.Add)
        ):
            denom = _extract_numeric_const(node.right)
            if denom is not None and denom >= 2.0:
                terms = _flatten_add_terms(node.left)
                term_groups = [grp for t in terms if (grp := _expr_axis_groups(t))]
                distinct_groups = set().union(*term_groups) if term_groups else set()
                if len(term_groups) >= 2 and len(distinct_groups) >= 2:
                    emit(
                        "cr2_uncoupled_linear_axis_sum",
                        getattr(node, "lineno", None),
                        f"Gate CR-2: uncoupled linear average across orthogonal axes "
                        f"({', '.join(sorted(distinct_groups))}) permits trade-off gaming; "
                        "use multiplicative coupling (`coupled_min_floor_score` or "
                        "`coupled_geometric_score`) instead",
                    )
        elif isinstance(node, ast.Call):
            fn_short = (
                node.func.attr
                if isinstance(node.func, ast.Attribute)
                else node.func.id if isinstance(node.func, ast.Name) else ""
            )
            if fn_short in {"sum", "mean", "fmean"} and node.args and isinstance(node.args[0], (ast.List, ast.Tuple)):
                elts = node.args[0].elts
                if len(elts) >= 2:
                    if fn_short == "sum":
                        term_groups = [
                            grp
                            for elt in elts
                            for is_w, grp in (_is_weighted_axis_term(elt),)
                            if is_w and grp
                        ]
                    else:
                        term_groups = [grp for elt in elts if (grp := _expr_axis_groups(elt))]
                    distinct_groups = set().union(*term_groups) if term_groups else set()
                    if len(term_groups) >= 2 and len(distinct_groups) >= 2:
                        emit(
                            "cr2_uncoupled_linear_axis_sum",
                            getattr(node, "lineno", None),
                            f"Gate CR-2: uncoupled `{fn_short}([...])` across orthogonal axes "
                            f"({', '.join(sorted(distinct_groups))}) permits trade-off gaming; "
                            "use multiplicative coupling (`coupled_min_floor_score` or "
                            "`coupled_geometric_score`) instead",
                        )
        # Rule 1: dunder_new
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "__new__":
            # Exclude super().__new__(...)
            is_super = (
                isinstance(node.func.value, ast.Call)
                and isinstance(node.func.value.func, ast.Name)
                and node.func.value.func.id == "super"
            )
            if not is_super:
                emit(
                    "dunder_new",
                    node.lineno,
                    f"Constructor bypass `{ast.unparse(node.func)}(...)` constructs brittle synthetic "
                    "objects; instantiate via public constructors or factory APIs instead",
                )

        # Rule 2: mock_only (for test_* / check_* functions)
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name.startswith(("test_", "check_")) and _is_mock_only_function(node):
                emit(
                    "mock_only",
                    node.lineno,
                    f"Function `{node.name}` only asserts mock call history without verifying "
                    "observable behavior, output values, state transitions, or errors",
                )

            # Rule 5: async_done_without_exception
            if node.name.startswith(("test_", "check_")):
                done_lines: list[int] = []
                has_exception_check = False
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                        if sub.func.attr == "done" and not sub.args and not sub.keywords:
                            done_lines.append(sub.lineno)
                        elif sub.func.attr in {"exception", "result"}:
                            has_exception_check = True
                    elif isinstance(sub, ast.Await):
                        has_exception_check = True
                # Specifically flag asserting `.done()` without checking `.exception()`/`.result()`/`await`
                if done_lines and not has_exception_check:
                    # Confirm `.done()` is actually asserted
                    asserted_done_lines: list[int] = []
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Assert):
                            for inner in ast.walk(sub.test):
                                if (
                                    isinstance(inner, ast.Call)
                                    and isinstance(inner.func, ast.Attribute)
                                    and inner.func.attr == "done"
                                    and not inner.args
                                ):
                                    asserted_done_lines.append(sub.lineno)
                        elif (
                            isinstance(sub, ast.Call)
                            and isinstance(sub.func, ast.Attribute)
                            and sub.func.attr.startswith("assert")
                        ):
                            for inner in ast.walk(sub):
                                if (
                                    isinstance(inner, ast.Call)
                                    and isinstance(inner.func, ast.Attribute)
                                    and inner.func.attr == "done"
                                    and not inner.args
                                ):
                                    asserted_done_lines.append(sub.lineno)
                    if asserted_done_lines:
                        emit(
                            "async_done_without_exception",
                            asserted_done_lines[0],
                            f"Function `{node.name}` asserts `.done()` without inspecting "
                            "`.exception()` or `.result()`; verify failure propagation explicitly",
                        )

        # Rule 3: source_scan
        if isinstance(node, ast.Call):
            fn_src = ast.unparse(node.func)
            if fn_src in {"ast.parse", "inspect.getsource", "inspect.getsourcelines"}:
                emit(
                    "source_scan",
                    node.lineno,
                    f"Verifier inspects source code via `{fn_src}(...)`; test runtime behavior "
                    "instead (or add `# verifier-allow: source-scan (<reason>)`)",
                )
            elif _is_candidate_source_read(node):
                emit(
                    "source_scan",
                    node.lineno,
                    f"Verifier reads source text via `{ast.unparse(node)}`; test runtime behavior "
                    "instead (or add `# verifier-allow: source-scan (<reason>)`)",
                )

            # Rule 4: patch_object_no_create
            if fn_src in {"patch.object", "mock.patch.object", "unittest.mock.patch.object"}:
                has_create_true = any(
                    kw.arg == "create"
                    and isinstance(kw.value, ast.Constant)
                    and kw.value.value is True
                    for kw in node.keywords
                )
                is_stdlib_target = (
                    bool(node.args)
                    and isinstance(node.args[0], ast.Name)
                    and node.args[0].id in STDLIB_PATCH_TARGETS
                )
                if not has_create_true and not is_stdlib_target:
                    emit(
                        "patch_object_no_create",
                        node.lineno,
                        f"`{fn_src}(...)` without `create=True` breaks valid module refactors; "
                        "pass `create=True` or annotate `# verifier-allow: patch-no-create (<reason>)`",
                    )
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "setattr":
                recv = ast.unparse(node.func.value)
                if recv == "monkeypatch" or recv.endswith(".monkeypatch"):
                    has_raising_false = any(
                        kw.arg == "raising"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value is False
                        for kw in node.keywords
                    )
                    # Check target isn't stdlib module like os/sys/builtins
                    is_stdlib = False
                    if node.args:
                        first_arg = node.args[0]
                        if isinstance(first_arg, ast.Name) and first_arg.id in STDLIB_PATCH_TARGETS:
                            is_stdlib = True
                        elif isinstance(first_arg, ast.Constant) and isinstance(first_arg.value, str):
                            head_mod = first_arg.value.split(".", 1)[0]
                            if head_mod in STDLIB_PATCH_TARGETS:
                                is_stdlib = True
                    if not has_raising_false and not is_stdlib:
                        emit(
                            "patch_object_no_create",
                            node.lineno,
                            "`monkeypatch.setattr(...)` on candidate symbol without `raising=False` "
                            "breaks valid refactors; pass `raising=False` or annotate "
                            "`# verifier-allow: patch-no-create (<reason>)`",
                        )

        # Rule 6: pow2_alloc_filter
        if _is_pow2_bitmask_expr(node):
            emit(
                "pow2_alloc_filter",
                getattr(node, "lineno", None),
                "Brittle power-of-two allocation filter `(x & (x - 1)) == 0`; assert actual "
                "memory bounds or invariants instead",
            )

        # Rule 7a: pseudo_gpu_stub inside gpus >= 1 tasks
        if gpus >= 1:
            stubbed = _is_sys_modules_gpu_stub(node)
            if stubbed is not None:
                emit(
                    "pseudo_gpu_stub",
                    getattr(node, "lineno", None),
                    f"GPU task (gpus={gpus}) stubs `{stubbed}` via `sys.modules`; GPU task "
                    "verifiers must exercise real GPU execution",
                )

        # Rule 8a: short_timing_window (`rounds < 5` keyword/assignment in performance tasks)
        if task_type == "performance":
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id.lower() in {
                        "rounds",
                        "num_rounds",
                        "bench_rounds",
                        "timing_rounds",
                        "n_rounds",
                        "repeats",
                        "num_repeats",
                    }:
                        if isinstance(node.value, ast.Constant) and type(node.value.value) is int:
                            if 0 < node.value.value < 5:
                                emit(
                                    "short_timing_window",
                                    node.lineno,
                                    f"Performance benchmark uses `{target.id} = {node.value.value}` "
                                    "(< 5 rounds); use >= 5 rounds with warmup and median/statistical aggregation",
                                )
            elif isinstance(node, ast.Call):
                for kw in node.keywords:
                    if (
                        kw.arg
                        and kw.arg.lower() in {"rounds", "num_rounds", "n_rounds", "repeats", "num_repeats"}
                        and isinstance(kw.value, ast.Constant)
                        and type(kw.value.value) is int
                        and 0 < kw.value.value < 5
                    ):
                        emit(
                            "short_timing_window",
                            node.lineno,
                            f"Performance benchmark passes `{kw.arg}={kw.value.value}` (< 5 rounds); "
                            "use >= 5 rounds with warmup and statistical aggregation",
                        )

    return findings


def _check_cpp_file(rel_path: str, text: str, *, severity: str) -> list[Finding]:
    findings: list[Finding] = []
    lines = text.splitlines()
    for lineno, line in enumerate(lines, start=1):
        stripped = line.lstrip()
        if stripped.startswith("//"):
            continue
        if CPP_POW2_RE.search(line):
            if not _has_allow_comment(lines, lineno, "pow2_alloc_filter", is_cpp=True):
                findings.append(
                    Finding(
                        severity=severity,
                        rule="pow2_alloc_filter",
                        path=rel_path,
                        line=lineno,
                        message=(
                            "Brittle power-of-two allocation filter `(x & (x - 1)) == 0` in "
                            "C++/CUDA verifier; assert actual memory bounds or invariants instead"
                        ),
                    )
                )
    return findings


def _load_task_meta(task_dir: Path) -> tuple[int, str, list[str]]:
    toml_path = task_dir / "task.toml"
    if not toml_path.is_file():
        return 0, "bugfix", []
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return 0, "bugfix", []
    gpus = int(cfg.get("environment", {}).get("gpus", 0) or 0)
    task_type = str(cfg.get("metadata", {}).get("task_type", "bugfix") or "bugfix")
    raw_kw = cfg.get("task", {}).get("keywords", [])
    keywords = [str(k).lower() for k in raw_kw if isinstance(k, str)] if isinstance(raw_kw, list) else []
    return gpus, task_type, keywords


def _load_validation_manifest(task_dir: Path) -> dict[str, Any] | None:
    manifest_path = task_dir / "validation" / "ci-cases.json"
    if not manifest_path.is_file():
        return None
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return data if isinstance(data, dict) else None


def _load_hardware_contract(task_dir: Path) -> dict[str, Any]:
    toml_path = task_dir / "task.toml"
    if not toml_path.is_file():
        return {}
    try:
        cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError):
        return {}
    hc = cfg.get("hardware_contract")
    return hc if isinstance(hc, dict) else {}


def _extract_positive_int_literal(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant):
        if type(node.value) is int and node.value > 0:
            return node.value
        if isinstance(node.value, str) and node.value.strip().isdigit():
            val = int(node.value.strip())
            return val if val > 0 else None
    return None


def _is_under_deny_pattern_var(
    node: ast.AST,
    parent_map: dict[int, ast.AST],
) -> bool:
    cur: ast.AST | None = node
    while cur is not None:
        parent = parent_map.get(id(cur))
        if isinstance(parent, ast.Assign):
            for tgt in parent.targets:
                if isinstance(tgt, ast.Name) and CR7_DENY_PATTERN_VAR_RE.search(tgt.id):
                    return True
        elif isinstance(parent, ast.AnnAssign) and isinstance(parent.target, ast.Name):
            if CR7_DENY_PATTERN_VAR_RE.search(parent.target.id):
                return True
        cur = parent
    return False


def _check_cr7_python_file(
    rel_path: str,
    text: str,
    *,
    gpus: int,
    task_type: str,
    reward_type: str,
    hardware_contract: dict[str, Any],
    severity: str,
) -> list[Finding]:
    """Gate CR-7 cross-hardware / cross-core portability checks for Python verifiers."""
    findings: list[Finding] = []
    lines = text.splitlines()
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        return findings

    py_comments = _extract_python_comments(text)
    docstring_ids = _collect_docstring_constant_ids(tree)
    code_only = _strip_code_comments(rel_path, text)
    has_quota_clamp = bool(CR7_QUOTA_CLAMP_RE.search(code_only))
    min_cpus_raw = hardware_contract.get("min_cpus")
    min_cpus = int(min_cpus_raw) if type(min_cpus_raw) is int and min_cpus_raw >= 1 else 0
    raw_isa = hardware_contract.get("required_isa")
    has_required_isa = isinstance(raw_isa, list) and any(
        isinstance(item, str) and item.strip() for item in raw_isa
    )
    is_continuous_perf = (task_type == "performance") and (reward_type in ("float", "rubric"))

    parent_map: dict[int, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parent_map[id(child)] = parent

    def emit(rule: str, lineno: int | None, message: str) -> None:
        if _has_allow_comment(lines, lineno, rule, is_cpp=False, py_comments=py_comments):
            return
        findings.append(
            Finding(severity=severity, rule=rule, path=rel_path, line=lineno, message=message)
        )

    seen_isa_lines: set[int] = set()
    for node in ast.walk(tree):
        # 1. cr7_hardcoded_oversubscription (CPU tasks only, no cgroup clamp, min_cpus < count)
        if gpus == 0 and not has_quota_clamp:
            if isinstance(node, ast.Dict):
                for key_node, val_node in zip(node.keys, node.values):
                    if (
                        isinstance(key_node, ast.Constant)
                        and isinstance(key_node.value, str)
                        and key_node.value in CR7_THREAD_ENV_VARS
                    ):
                        count = _extract_positive_int_literal(val_node)
                        if count is not None and count > CR7_THREAD_ENV_MAX and min_cpus < count:
                            emit(
                                "cr7_hardcoded_oversubscription",
                                getattr(key_node, "lineno", getattr(node, "lineno", None)),
                                f"Gate CR-7: CPU task hardcodes `{key_node.value}={count}` "
                                f"(> {CR7_THREAD_ENV_MAX}) without cgroup/affinity clamping or "
                                f"`[hardware_contract].min_cpus >= {count}`",
                            )
            elif isinstance(node, ast.Assign):
                val_int = _extract_positive_int_literal(node.value)
                if val_int is not None and val_int > CR7_WORKER_CONST_MAX and min_cpus < val_int:
                    for tgt in node.targets:
                        if isinstance(tgt, ast.Name) and CR7_WORKER_CONST_RE.fullmatch(tgt.id):
                            emit(
                                "cr7_hardcoded_oversubscription",
                                node.lineno,
                                f"Gate CR-7: CPU task hardcodes `{tgt.id} = {val_int}` "
                                f"(>= {CR7_WORKER_CONST_MAX + 1}) without cgroup/affinity clamping "
                                f"or `[hardware_contract].min_cpus >= {val_int}`",
                            )
            elif isinstance(node, ast.AnnAssign) and node.value is not None:
                val_int = _extract_positive_int_literal(node.value)
                if (
                    val_int is not None
                    and val_int > CR7_WORKER_CONST_MAX
                    and min_cpus < val_int
                    and isinstance(node.target, ast.Name)
                    and CR7_WORKER_CONST_RE.fullmatch(node.target.id)
                ):
                    emit(
                        "cr7_hardcoded_oversubscription",
                        node.lineno,
                        f"Gate CR-7: CPU task hardcodes `{node.target.id} = {val_int}` "
                        f"(>= {CR7_WORKER_CONST_MAX + 1}) without cgroup/affinity clamping "
                        f"or `[hardware_contract].min_cpus >= {val_int}`",
                    )
            elif isinstance(node, ast.Call):
                fn_short = (
                    node.func.attr
                    if isinstance(node.func, ast.Attribute)
                    else node.func.id if isinstance(node.func, ast.Name) else ""
                )
                if fn_short in {"ThreadPoolExecutor", "ProcessPoolExecutor"}:
                    for kw in node.keywords:
                        if kw.arg == "max_workers":
                            count = _extract_positive_int_literal(kw.value)
                            if (
                                count is not None
                                and count > CR7_WORKER_CONST_MAX
                                and min_cpus < count
                            ):
                                emit(
                                    "cr7_hardcoded_oversubscription",
                                    node.lineno,
                                    f"Gate CR-7: CPU task uses `{fn_short}(max_workers={count})` "
                                    f"(>= {CR7_WORKER_CONST_MAX + 1}) without cgroup/affinity clamping "
                                    f"or `[hardware_contract].min_cpus >= {count}`",
                                )

        # 2. cr7_unnormalized_perf_cliff (continuous performance tasks)
        if is_continuous_perf:
            targets_to_check: list[tuple[str, ast.AST, int]] = []
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        targets_to_check.append((tgt.id, node.value, node.lineno))
            elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
                targets_to_check.append((node.target.id, node.value, node.lineno))
            for nm, val_node, lineno in targets_to_check:
                if CR7_PERF_CLIFF_NAME_RE.fullmatch(nm):
                    num = _extract_numeric_const(val_node)
                    if num is not None and num > 0:
                        emit(
                            "cr7_unnormalized_perf_cliff",
                            lineno,
                            f"Gate CR-7: unnormalized binary cliff threshold `{nm} = {num:g}` "
                            "in continuous performance task may flake across CPU core counts; "
                            "fold into the continuous roofline or anchor to a same-host baseline",
                        )

        # 3. cr7_undeclared_isa_flag (when task.toml lacks [hardware_contract].required_isa)
        if (
            not has_required_isa
            and isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and id(node) not in docstring_ids
            and not _is_under_deny_pattern_var(node, parent_map)
        ):
            m = CR7_ISA_FLAG_RE.search(node.value)
            if m is not None and node.lineno not in seen_isa_lines:
                seen_isa_lines.add(node.lineno)
                emit(
                    "cr7_undeclared_isa_flag",
                    node.lineno,
                    f"Gate CR-7: verifier uses ISA/host-tuned flag `{m.group(1)}` without "
                    "declaring `[hardware_contract].required_isa` in task.toml",
                )

    return findings


def _check_cr7_text_file(
    rel_path: str,
    text: str,
    *,
    gpus: int,
    hardware_contract: dict[str, Any],
    is_cpp: bool,
    severity: str,
) -> list[Finding]:
    """Gate CR-7 checks for shell, C/C++, CUDA, and Rust verifier files."""
    findings: list[Finding] = []
    lines = text.splitlines()
    code_only = _strip_code_comments(rel_path, text)
    has_quota_clamp = bool(CR7_QUOTA_CLAMP_RE.search(code_only))
    min_cpus_raw = hardware_contract.get("min_cpus")
    min_cpus = int(min_cpus_raw) if type(min_cpus_raw) is int and min_cpus_raw >= 1 else 0
    raw_isa = hardware_contract.get("required_isa")
    has_required_isa = isinstance(raw_isa, list) and any(
        isinstance(item, str) and item.strip() for item in raw_isa
    )
    comment_prefix = "//" if is_cpp else "#"

    for lineno, raw in enumerate(lines, start=1):
        stripped = raw.lstrip()
        if stripped.startswith(comment_prefix):
            continue
        code = raw.split(comment_prefix, 1)[0]
        if not code.strip():
            continue

        if gpus == 0 and not has_quota_clamp and not is_cpp:
            for m_env in CR7_THREAD_ENV_STR_RE.finditer(code):
                count = int(m_env.group(2))
                if count > CR7_THREAD_ENV_MAX and min_cpus < count:
                    if not _has_allow_comment(
                        lines, lineno, "cr7_hardcoded_oversubscription", is_cpp=False
                    ):
                        findings.append(
                            Finding(
                                severity=severity,
                                rule="cr7_hardcoded_oversubscription",
                                path=rel_path,
                                line=lineno,
                                message=(
                                    f"Gate CR-7: CPU task hardcodes `{m_env.group(1)}={count}` "
                                    f"(> {CR7_THREAD_ENV_MAX}) without cgroup/affinity clamping or "
                                    f"`[hardware_contract].min_cpus >= {count}`"
                                ),
                            )
                        )

        if not has_required_isa and not CR7_DENY_PATTERN_VAR_RE.search(code):
            m_isa = CR7_ISA_FLAG_RE.search(code)
            if m_isa is not None:
                if not _has_allow_comment(
                    lines, lineno, "cr7_undeclared_isa_flag", is_cpp=is_cpp
                ):
                    findings.append(
                        Finding(
                            severity=severity,
                            rule="cr7_undeclared_isa_flag",
                            path=rel_path,
                            line=lineno,
                            message=(
                                f"Gate CR-7: verifier uses ISA/host-tuned flag `{m_isa.group(1)}` "
                                "without declaring `[hardware_contract].required_isa` in task.toml"
                            ),
                        )
                    )
    return findings


def _check_task_level_rules(
    task_dir: Path,
    *,
    repo_root: Path,
    gpus: int,
    task_type: str,
    keywords: list[str] | None = None,
    severity: str,
) -> list[Finding]:
    findings: list[Finding] = []
    tests_dir = task_dir / "tests"
    manifest = _load_validation_manifest(task_dir)
    rel_manifest = (task_dir / "validation" / "ci-cases.json").relative_to(repo_root).as_posix()
    findings.extend(_check_manifest_cr_rules(manifest, rel_manifest, severity=severity))

    if not tests_dir.is_dir():
        return findings

    all_text_chunks: list[str] = []
    test_contents: dict[str, str] = {}
    has_ast_scan = False
    for p in sorted(tests_dir.rglob("*")):
        if not p.is_file() or p.is_symlink():
            continue
        if p.suffix in {".py", ".sh", ".rs"} or p.suffix in CPP_EXTENSIONS:
            try:
                raw = p.read_text(encoding="utf-8", errors="ignore")
                all_text_chunks.append(raw)
                if p.suffix in {".py", ".sh", ".rs"} or p.suffix in CPP_EXTENSIONS:
                    test_contents[p.relative_to(repo_root).as_posix()] = raw
                if p.suffix == ".py":
                    try:
                        if _file_has_ast_source_inspection(ast.parse(raw)):
                            has_ast_scan = True
                    except SyntaxError:
                        pass
            except OSError:
                pass
    combined = "\n".join(all_text_chunks)
    rel_tests = tests_dir.relative_to(repo_root).as_posix()
    reward_type = str((manifest or {}).get("reward_type", "binary") or "binary")

    # Rule 9: stage-split --stage performance / --stage perf without output verification
    findings.extend(_check_stage_split_perf_rule(test_contents, severity=severity))

    # Gate CR-5: timed tasks require pre/post baseline hardware drift check
    findings.extend(
        _check_drift_rule(
            test_contents,
            task_type=task_type,
            reward_type=reward_type,
            rel_tests=rel_tests,
            severity=severity,
        )
    )

    # Rule 7b: gpus >= 1 must reference real GPU execution in tests/
    if gpus >= 1 and not REAL_GPU_EXEC_RE.search(combined):
        findings.append(
            Finding(
                severity=severity,
                rule="pseudo_gpu_stub",
                path=rel_tests,
                line=None,
                message=(
                    f"Task declares gpus={gpus} in task.toml, but tests/ contains no "
                    "reference to real GPU execution (torch.cuda / triton / cupy / nccl / CUDA)"
                ),
            )
        )

    # Gate CR-3b (task-level): accelerator task using AST-only grading without real GPU execution
    kw_set = set(keywords or [])
    is_accel_task = gpus >= 1 or bool(kw_set & ACCELERATOR_KEYWORD_SET)
    if is_accel_task and has_ast_scan and not REAL_GPU_EXEC_RE.search(combined):
        findings.append(
            Finding(
                severity=severity,
                rule="cr3_mocked_accelerator_ast_grading",
                path=rel_tests,
                line=None,
                message=(
                    "Gate CR-3: accelerator-targeted task performs AST/source inspection "
                    "without exercising real accelerator execution in tests/"
                ),
            )
        )

    # Rule 8b: performance task must have quantitative timing/throughput/memory check + warmup/stats
    if task_type == "performance":
        if not PERF_METRIC_RE.search(combined):
            findings.append(
                Finding(
                    severity=severity,
                    rule="short_timing_window",
                    path=rel_tests,
                    line=None,
                    message=(
                        "task_type='performance' verifier lacks any quantitative timing, "
                        "throughput, or memory measurement"
                    ),
                )
            )
        elif not PERF_WARMUP_OR_STATS_RE.search(combined):
            findings.append(
                Finding(
                    severity=severity,
                    rule="short_timing_window",
                    path=rel_tests,
                    line=None,
                    message=(
                        "task_type='performance' verifier lacks warmup or statistical aggregation "
                        "(median/percentile/trimmed mean)"
                    ),
                )
            )

    return findings


def check_task(
    task_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    severity: str = "error",
    strict_cr7: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    gpus, task_type, keywords = _load_task_meta(task_dir)
    manifest = _load_validation_manifest(task_dir)
    reward_type = str((manifest or {}).get("reward_type", "binary") or "binary")
    hardware_contract = _load_hardware_contract(task_dir)
    cr7_severity = "error" if strict_cr7 else "warning"
    tests_dir = task_dir / "tests"
    if tests_dir.is_dir():
        for p in sorted(tests_dir.rglob("*")):
            if not p.is_file() or p.is_symlink():
                continue
            rel_p = p.relative_to(repo_root).as_posix()
            if p.suffix == ".py":
                text = p.read_text(encoding="utf-8", errors="ignore")
                findings.extend(
                    _check_python_file(rel_p, text, gpus=gpus, task_type=task_type, severity=severity)
                )
                findings.extend(
                    _check_cr7_python_file(
                        rel_p,
                        text,
                        gpus=gpus,
                        task_type=task_type,
                        reward_type=reward_type,
                        hardware_contract=hardware_contract,
                        severity=cr7_severity,
                    )
                )
            elif p.suffix == ".sh":
                text = p.read_text(encoding="utf-8", errors="ignore")
                findings.extend(_check_shell_file(rel_p, text, severity=severity))
                findings.extend(
                    _check_cr7_text_file(
                        rel_p,
                        text,
                        gpus=gpus,
                        hardware_contract=hardware_contract,
                        is_cpp=False,
                        severity=cr7_severity,
                    )
                )
            elif p.suffix in CPP_EXTENSIONS or p.suffix == ".rs":
                text = p.read_text(encoding="utf-8", errors="ignore")
                if p.suffix in CPP_EXTENSIONS:
                    findings.extend(_check_cpp_file(rel_p, text, severity=severity))
                findings.extend(
                    _check_cr7_text_file(
                        rel_p,
                        text,
                        gpus=gpus,
                        hardware_contract=hardware_contract,
                        is_cpp=True,
                        severity=cr7_severity,
                    )
                )
    findings.extend(
        _check_task_level_rules(
            task_dir,
            repo_root=repo_root,
            gpus=gpus,
            task_type=task_type,
            keywords=keywords,
            severity=severity,
        )
    )
    return findings


def _count_base_file_violations(
    repo_root: Path, base: str, rel_path: str, *, gpus: int, task_type: str
) -> dict[str, int]:
    text = _git_show_text(repo_root, base, rel_path)
    if text is None:
        return {}
    if rel_path.endswith(".py"):
        sub = _check_python_file(rel_path, text, gpus=gpus, task_type=task_type, severity="error")
    elif rel_path.endswith(".sh"):
        sub = _check_shell_file(rel_path, text, severity="error")
    elif Path(rel_path).suffix in CPP_EXTENSIONS:
        sub = _check_cpp_file(rel_path, text, severity="error")
    else:
        sub = []
    counts: dict[str, int] = {}
    for f in sub:
        counts[f.rule] = counts.get(f.rule, 0) + 1
    return counts


def run_verifier_anti_patterns(
    repo_root: Path,
    *,
    base: str | None = None,
    head: str | None = None,
    tasks: list[str] | None = None,
    strict: bool = False,
    strict_cr7: bool = False,
) -> dict[str, Any]:
    findings: list[Finding] = []
    if base and not head:
        head = "HEAD"
    mode = "pr" if (base and head) else "all"
    checked_tasks: list[str] = []
    cr7_severity = "error" if strict_cr7 else "warning"

    if mode == "pr":
        assert base is not None and head is not None
        diff_base = _resolve_diff_base(repo_root, base, head)
        changed = _git(repo_root, "diff", "--name-only", diff_base, head).stdout.splitlines()
        touched_by_task: dict[str, list[str]] = {}
        for raw in changed:
            rel_str = raw.strip().lstrip("/")
            parts = PurePosixPath(rel_str).parts
            if len(parts) >= 3 and parts[0] == "tasks":
                touched_by_task.setdefault(parts[1], []).append(rel_str)

        for slug in sorted(touched_by_task):
            task_dir = repo_root / "tasks" / slug
            if not task_dir.is_dir() or not (task_dir / "task.toml").is_file():
                continue
            checked_tasks.append(slug)
            is_new = not _git_file_exists(repo_root, diff_base, f"tasks/{slug}/task.toml")
            gpus, task_type, keywords = _load_task_meta(task_dir)
            manifest = _load_validation_manifest(task_dir)
            reward_type = str((manifest or {}).get("reward_type", "binary") or "binary")
            hardware_contract = _load_hardware_contract(task_dir)
            if is_new or strict:
                findings.extend(
                    check_task(
                        task_dir,
                        repo_root=repo_root,
                        severity="error",
                        strict_cr7=strict_cr7,
                    )
                )
            else:
                # Diff-ratchet: check touched test files against diff_base counts
                for rel_str in sorted(touched_by_task[slug]):
                    full_path = repo_root / rel_str
                    if not full_path.is_file() or full_path.is_symlink():
                        continue
                    parts = PurePosixPath(rel_str).parts
                    if len(parts) < 4 or parts[2] != "tests":
                        continue
                    if full_path.suffix == ".py":
                        src = full_path.read_text(encoding="utf-8", errors="ignore")
                        head_findings = _check_python_file(
                            rel_str,
                            src,
                            gpus=gpus,
                            task_type=task_type,
                            severity="warning",
                        )
                        findings.extend(
                            _check_cr7_python_file(
                                rel_str,
                                src,
                                gpus=gpus,
                                task_type=task_type,
                                reward_type=reward_type,
                                hardware_contract=hardware_contract,
                                severity=cr7_severity,
                            )
                        )
                    elif full_path.suffix == ".sh":
                        src = full_path.read_text(encoding="utf-8", errors="ignore")
                        head_findings = _check_shell_file(
                            rel_str,
                            src,
                            severity="warning",
                        )
                        findings.extend(
                            _check_cr7_text_file(
                                rel_str,
                                src,
                                gpus=gpus,
                                hardware_contract=hardware_contract,
                                is_cpp=False,
                                severity=cr7_severity,
                            )
                        )
                    elif full_path.suffix in CPP_EXTENSIONS:
                        src = full_path.read_text(encoding="utf-8", errors="ignore")
                        head_findings = _check_cpp_file(
                            rel_str,
                            src,
                            severity="warning",
                        )
                        findings.extend(
                            _check_cr7_text_file(
                                rel_str,
                                src,
                                gpus=gpus,
                                hardware_contract=hardware_contract,
                                is_cpp=True,
                                severity=cr7_severity,
                            )
                        )
                    elif full_path.suffix == ".rs":
                        src = full_path.read_text(encoding="utf-8", errors="ignore")
                        findings.extend(
                            _check_cr7_text_file(
                                rel_str,
                                src,
                                gpus=gpus,
                                hardware_contract=hardware_contract,
                                is_cpp=True,
                                severity=cr7_severity,
                            )
                        )
                        continue
                    else:
                        continue
                    base_counts = _count_base_file_violations(
                        repo_root, diff_base, rel_str, gpus=gpus, task_type=task_type
                    )
                    seen: dict[str, int] = {}
                    for f in head_findings:
                        seen[f.rule] = seen.get(f.rule, 0) + 1
                        if seen[f.rule] > base_counts.get(f.rule, 0):
                            findings.append(
                                Finding(
                                    severity="error",
                                    rule=f.rule,
                                    path=f.path,
                                    line=f.line,
                                    message=f"Newly introduced anti-pattern: {f.message}",
                                )
                            )
                        else:
                            findings.append(f)
                # Task-level checks: diff-ratchet stage_split_perf_no_output_check and Gate CR
                # task-level rules so newly introduced violations fail closed in PRs while
                # pre-existing unpurified main tasks remain advisories.
                base_test_paths = _git_list_tree(repo_root, diff_base, f"tasks/{slug}/tests")
                base_test_contents: dict[str, str] = {}
                for b_rel in base_test_paths:
                    if b_rel.endswith((".sh", ".py", ".rs")) or Path(b_rel).suffix in CPP_EXTENSIONS:
                        b_txt = _git_show_text(repo_root, diff_base, b_rel)
                        if b_txt is not None:
                            base_test_contents[b_rel] = b_txt

                base_manifest_rel = f"tasks/{slug}/validation/ci-cases.json"
                base_manifest_txt = _git_show_text(repo_root, diff_base, base_manifest_rel)
                base_manifest: dict[str, Any] | None = None
                if base_manifest_txt is not None:
                    try:
                        parsed_m = json.loads(base_manifest_txt)
                        if isinstance(parsed_m, dict):
                            base_manifest = parsed_m
                    except json.JSONDecodeError:
                        base_manifest = None
                base_reward_type = str((base_manifest or {}).get("reward_type", "binary") or "binary")

                base_task_counts: dict[str, int] = {}
                for bf in (
                    _check_stage_split_perf_rule(base_test_contents, severity="error")
                    + _check_manifest_cr_rules(base_manifest, base_manifest_rel, severity="error")
                    + _check_drift_rule(
                        base_test_contents,
                        task_type=task_type,
                        reward_type=base_reward_type,
                        rel_tests=f"tasks/{slug}/tests",
                        severity="error",
                    )
                ):
                    base_task_counts[bf.rule] = base_task_counts.get(bf.rule, 0) + 1

                ratcheted_task_rules = {
                    "stage_split_perf_no_output_check",
                    "cr1_missing_trivial_control",
                    "cr4_oracle_reward_band",
                    "cr4_wide_ci_tolerance",
                    "cr5_missing_drift_check",
                    "cr6_neg_base_masking",
                    "cr6_nonzero_safety_or_antigaming_neg",
                }

                task_level = _check_task_level_rules(
                    task_dir,
                    repo_root=repo_root,
                    gpus=gpus,
                    task_type=task_type,
                    keywords=keywords,
                    severity="warning",
                )
                task_seen: dict[str, int] = {}
                for f in task_level:
                    if f.rule in ratcheted_task_rules:
                        task_seen[f.rule] = task_seen.get(f.rule, 0) + 1
                        if task_seen[f.rule] > base_task_counts.get(f.rule, 0):
                            f = Finding(
                                severity="error",
                                rule=f.rule,
                                path=f.path,
                                line=f.line,
                                message=f"Newly introduced anti-pattern: {f.message}",
                            )
                    findings.append(f)
    else:
        tasks_root = repo_root / "tasks"
        if tasks:
            selected_dirs = [tasks_root / slug for slug in tasks]
        else:
            selected_dirs = sorted(
                p for p in tasks_root.iterdir() if p.is_dir() and (p / "task.toml").is_file()
            ) if tasks_root.is_dir() else []

        sev = "error" if strict else "warning"
        for task_dir in selected_dirs:
            if not task_dir.is_dir():
                findings.append(
                    Finding(
                        severity="error",
                        rule="unknown-task",
                        path=f"tasks/{task_dir.name}",
                        line=None,
                        message=f"Task directory not found: {task_dir}",
                    )
                )
                continue
            checked_tasks.append(task_dir.name)
            findings.extend(
                check_task(task_dir, repo_root=repo_root, severity=sev, strict_cr7=strict_cr7)
            )

    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity == "warning"]
    by_rule: dict[str, int] = {}
    for f in findings:
        by_rule[f.rule] = by_rule.get(f.rule, 0) + 1
    return {
        "gate": "gate3_verifier_anti_patterns",
        "mode": mode,
        "strict": strict,
        "strict_cr7": strict_cr7,
        "checked_tasks": checked_tasks,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "by_rule": dict(sorted(by_rule.items())),
        "status": "fail" if errors else "pass",
        "findings": [asdict(f) for f in findings],
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    icon = "PASS" if report["status"] == "pass" else "FAIL"
    lines = [
        f"### Gate 3 — Verifier Anti-Pattern & Implementation-Fairness AST Gate: **{icon}**",
        "",
        f"- Mode: `{report['mode']}` | Checked tasks: `{len(report['checked_tasks'])}` "
        f"| Errors: `{report['error_count']}` | Advisories: `{report['warning_count']}`",
    ]
    if report["by_rule"]:
        summary_bits = ", ".join(f"`{k}`: {v}" for k, v in report["by_rule"].items())
        lines.append(f"- Rule counts: {summary_bits}")
    if report["findings"]:
        lines.append("")
        lines.append("| Severity | Rule | Location | Message |")
        lines.append("|---|---|---|---|")
        for f in report["findings"][:30]:
            loc = f"{f['path']}:{f['line']}" if f["line"] is not None else f["path"]
            msg = str(f["message"]).replace("|", "\\|")
            lines.append(f"| {f['severity'].upper()} | `{f['rule']}` | `{loc}` | {msg} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base", help="Base git ref/SHA for PR diff-ratchet mode")
    parser.add_argument("--head", help="Head git ref/SHA for PR diff-ratchet mode")
    parser.add_argument("--task", action="append", dest="tasks", help="Specific task slug(s) to check")
    parser.add_argument("--all", action="store_true", help="Audit all tasks in repository")
    parser.add_argument("--strict", action="store_true", help="Treat all findings as hard errors")
    parser.add_argument(
        "--strict-cr7",
        action="store_true",
        help="Escalate Gate CR-7 cross-hardware portability findings from warning to error",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--markdown-summary", type=Path, help="Append markdown summary to path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all and (args.base or args.head or args.tasks):
        parser.error("--all cannot be combined with --base/--head/--task")
    head = args.head or ("HEAD" if args.base else None)
    report = run_verifier_anti_patterns(
        args.repo_root.resolve(),
        base=args.base,
        head=head,
        tasks=args.tasks,
        strict=args.strict,
        strict_cr7=args.strict_cr7,
    )
    if args.markdown_summary is not None:
        args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
        with args.markdown_summary.open("a", encoding="utf-8") as handle:
            handle.write(render_markdown_summary(report) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[Gate 3] status={report['status']} mode={report['mode']} "
            f"tasks={len(report['checked_tasks'])} errors={report['error_count']} "
            f"warnings={report['warning_count']} by_rule={report['by_rule']}"
        )
        for f in report["findings"][:40]:
            loc = f"{f['path']}:{f['line']}" if f["line"] is not None else f["path"]
            print(f"  [{f['severity'].upper()}] {f['rule']} ({loc}): {f['message']}")
        if len(report["findings"]) > 40:
            print(f"  ... ({len(report['findings']) - 40} more findings omitted)")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
