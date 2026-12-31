#!/usr/bin/env python3
"""Gate 4: Quantitative saturation-risk and prompt-contract pre-screen gate.

Fast pure-CPU static analyzer runnable on any task (`--task <slug>`), the full
corpus (`--all`), or a PR diff (`--base <ref> --head <ref>`):

1. Oracle Surface-Area Analysis (`solution/oracle.patch`):
   - Computes exact added/deleted LoC (excluding test files), distinct modified
     files, and detected languages (`Python`, `C++`, `CUDA`, `Rust`, `Triton`,
     `TypeScript`, `Shell`, etc.).
   - Flags `S1_HIGH_SATURATION` when non-test changed LoC <= 55 without a
     quantitative performance/VRAM threshold.
   - Flags `S1_SINGLE_FILE_CPU_SMALL` when a single-file CPU patch has < 100
     non-test changed LoC (advisory warning; error under `--strict`).
2. Prompt Checklist Density Analysis (`instruction.md`):
   - Computes lines, chars, markdown bullet count, inline code backticks, and
     composite `spec_index`.
   - Flags `S2_CHECKLIST_SATURATION` when chars > 3,500, bullets > 12, or
     excessive inline backtick density (`backticks > 35` or dense code-listing).
3. Underspecified Zero-Pass Risk:
   - Flags `C6_UNDERSPECIFIED` when `instruction.md` has < 600 chars.
4. Reward Contract & Rubric Readiness:
   - Checks whether `tests/` publishes both `reward.json` and `reward.txt`
     with host-readable `0644` permissions and detects continuous `[0, 1]` /
     `float` / structured `rubric` support.
   - Evaluates Gate CR (`CR-1..CR-6`) static flags: trivial-heuristic negative
     control presence (`CR-1`), soft-weight safety milestones and uncoupled
     linear multi-axis sums (`CR-2`), banned `SIGSTOP` and mocked-accelerator
     AST-only grading (`CR-3`), continuous `oracle_expected_reward` band
     `[0.40, 0.75]` and wide CI tolerances `>= 0.20` (`CR-4`), pre/post drift
     checks for timed tasks (`CR-5`), and `neg-*` base-masking / non-zero
     safety or anti-gaming controls (`CR-6`).
   - Emits a structured Markdown scorecard suitable for `$GITHUB_STEP_SUMMARY`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tomllib
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)
import check_verifier_anti_patterns as gate3  # noqa: E402

CR_RULE_TO_FLAG: dict[str, str] = {
    "cr1_missing_trivial_control": "CR1_MISSING_TRIVIAL_CONTROL",
    "cr2_soft_weight_safety_milestone": "CR2_SOFT_WEIGHT_SAFETY_MILESTONE",
    "cr2_uncoupled_linear_axis_sum": "CR2_UNCOUPLED_LINEAR_AXIS_SUM",
    "cr3_banned_sigstop": "CR3_BANNED_SIGSTOP",
    "cr3_mocked_accelerator_ast_grading": "CR3_MOCKED_ACCELERATOR_AST_GRADING",
    "cr4_oracle_reward_band": "CR4_ORACLE_REWARD_OUT_OF_BAND",
    "cr4_wide_ci_tolerance": "CR4_WIDE_CI_TOLERANCE",
    "cr5_missing_drift_check": "CR5_MISSING_DRIFT_CHECK",
    "cr6_neg_base_masking": "CR6_NEG_BASE_MASKING",
    "cr6_nonzero_safety_or_antigaming_neg": "CR6_NONZERO_SAFETY_OR_ANTIGAMING_NEG",
}

TEST_FILE_RE = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec)/|"
    r"(?:^|/)test_[^/]+\.py$|"
    r"_test\.(?:py|rs|go|cpp|cc|cu|ts|js)$|"
    r"\.(?:test|spec)\.(?:ts|tsx|js|jsx|mjs|cjs)$",
    re.IGNORECASE,
)

EXT_TO_LANGUAGE: dict[str, str] = {
    ".py": "Python",
    ".pyi": "Python",
    ".cpp": "C++",
    ".cc": "C++",
    ".cxx": "C++",
    ".hpp": "C++",
    ".h": "C++",
    ".c": "C++",
    ".cu": "CUDA",
    ".cuh": "CUDA",
    ".rs": "Rust",
    ".ts": "TypeScript",
    ".tsx": "TypeScript",
    ".js": "JavaScript",
    ".mjs": "JavaScript",
    ".cjs": "JavaScript",
    ".sh": "Shell",
    ".mlir": "MLIR",
}

TRITON_HINT_RE = re.compile(r"@triton\.jit\b|\btriton\.language\b|\btl\.load\b|\btl\.store\b")
PERF_THRESHOLD_RE = re.compile(
    r"(?:perf_counter|elapsed_time|cuda\.Event|max_memory_allocated|memory_allocated|"
    r"peak_memory|throughput|latency|speedup|tokens_per_sec|vram|bandwidth|tflops)",
    re.IGNORECASE,
)
BULLET_LINE_RE = re.compile(r"^\s*(?:[-*+]|\d+\.)\s+\S")
INLINE_BACKTICK_RE = re.compile(r"(?<!`)`([^`\n]+)`(?!`)")
REWARD_JSON_RE = re.compile(r"reward\.json")
REWARD_TXT_RE = re.compile(r"reward\.txt")
REWARD_0644_RE = re.compile(r"0o?644|write_reward_atomic|write_float_reward_atomic|umask\s+0?022|chmod\s+(?:-[a-zA-Z]+\s+)*0?644")
RUBRIC_HINT_RE = re.compile(r"\brubric\b|partial_score|subscore|weighted_score", re.IGNORECASE)


@dataclass
class TaskPrescreen:
    task: str
    domain: str
    task_type: str
    gpus: int
    oracle_present: bool
    non_test_added_loc: int
    non_test_deleted_loc: int
    non_test_changed_loc: int
    test_changed_loc: int
    modified_files: int
    non_test_modified_files: int
    languages: list[str]
    prompt_lines: int
    prompt_chars: int
    prompt_bullets: int
    prompt_backticks: int
    spec_index: float
    has_reward_json: bool
    has_reward_txt: bool
    has_mode_0644: bool
    reward_type: str
    has_rubric_support: bool
    has_perf_threshold: bool
    oracle_expected_reward: float | None = None
    max_ci_tolerance: float | None = None
    flags: list[str] = field(default_factory=list)
    risk_level: str = "LOW"  # LOW, MEDIUM, HIGH


def _git(repo_root: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", "-C", str(repo_root), *args],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def _is_test_path(rel_path: str) -> bool:
    return bool(TEST_FILE_RE.search(rel_path))


def analyze_oracle_patch(patch_path: Path) -> dict[str, Any]:
    if not patch_path.is_file():
        return {
            "oracle_present": False,
            "non_test_added_loc": 0,
            "non_test_deleted_loc": 0,
            "non_test_changed_loc": 0,
            "test_changed_loc": 0,
            "modified_files": 0,
            "non_test_modified_files": 0,
            "languages": [],
        }

    text = patch_path.read_text(encoding="utf-8", errors="ignore")
    current_file: str | None = None
    all_files: set[str] = set()
    non_test_files: set[str] = set()
    languages: set[str] = set()
    non_test_added = 0
    non_test_deleted = 0
    test_changed = 0

    for line in text.splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" b/", 1)
            current_file = parts[1].strip() if len(parts) == 2 else None
            if current_file:
                all_files.add(current_file)
                if not _is_test_path(current_file):
                    non_test_files.add(current_file)
                    lang = EXT_TO_LANGUAGE.get(PurePosixPath(current_file).suffix.lower())
                    if lang:
                        languages.add(lang)
            continue
        if current_file is None:
            continue
        is_add = line.startswith("+") and not line.startswith("+++")
        is_del = line.startswith("-") and not line.startswith("---")
        if not (is_add or is_del):
            continue
        if _is_test_path(current_file):
            test_changed += 1
        else:
            if is_add:
                non_test_added += 1
                if TRITON_HINT_RE.search(line[1:]):
                    languages.add("Triton")
            else:
                non_test_deleted += 1

    return {
        "oracle_present": True,
        "non_test_added_loc": non_test_added,
        "non_test_deleted_loc": non_test_deleted,
        "non_test_changed_loc": non_test_added + non_test_deleted,
        "test_changed_loc": test_changed,
        "modified_files": len(all_files),
        "non_test_modified_files": len(non_test_files),
        "languages": sorted(languages),
    }


def analyze_prompt(instruction_path: Path) -> dict[str, Any]:
    if not instruction_path.is_file():
        return {
            "prompt_lines": 0,
            "prompt_chars": 0,
            "prompt_bullets": 0,
            "prompt_backticks": 0,
            "spec_index": 0.0,
        }
    text = instruction_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()
    chars = len(text)
    in_code_fence = False
    bullets = 0
    backticks = 0
    for line in lines:
        if line.strip().startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        if BULLET_LINE_RE.match(line):
            bullets += 1
        backticks += len(INLINE_BACKTICK_RE.findall(line))

    spec_index = round((chars / 1000.0) + (bullets * 0.25) + (backticks * 0.05), 2)
    return {
        "prompt_lines": len(lines),
        "prompt_chars": chars,
        "prompt_bullets": bullets,
        "prompt_backticks": backticks,
        "spec_index": spec_index,
    }


def prescreen_task(task_dir: Path) -> TaskPrescreen:
    slug = task_dir.name
    domain = "unknown"
    task_type = "unknown"
    gpus = 0
    toml_path = task_dir / "task.toml"
    if toml_path.is_file():
        try:
            cfg = tomllib.loads(toml_path.read_text(encoding="utf-8"))
            domain = str(cfg.get("metadata", {}).get("domain", "unknown"))
            task_type = str(cfg.get("metadata", {}).get("task_type", "unknown"))
            gpus = int(cfg.get("environment", {}).get("gpus", 0) or 0)
        except (OSError, tomllib.TOMLDecodeError):
            pass

    oracle_stats = analyze_oracle_patch(task_dir / "solution" / "oracle.patch")
    prompt_stats = analyze_prompt(task_dir / "instruction.md")

    # Inspect tests/ and validation/ci-cases.json for reward contract & perf thresholds
    tests_dir = task_dir / "tests"
    tests_text_parts: list[str] = []
    if tests_dir.is_dir():
        for p in sorted(tests_dir.rglob("*")):
            if p.is_file() and not p.is_symlink() and p.suffix in {".py", ".sh", ".cpp", ".cu", ".ts", ".js"}:
                try:
                    tests_text_parts.append(p.read_text(encoding="utf-8", errors="ignore"))
                except OSError:
                    pass
    tests_text = "\n".join(tests_text_parts)

    has_reward_json = bool(REWARD_JSON_RE.search(tests_text))
    has_reward_txt = bool(REWARD_TXT_RE.search(tests_text))
    has_mode_0644 = bool(REWARD_0644_RE.search(tests_text))
    has_perf_threshold = (task_type == "performance") or bool(PERF_THRESHOLD_RE.search(tests_text))

    reward_type = "binary"
    has_rubric = bool(RUBRIC_HINT_RE.search(tests_text))
    oracle_expected_reward: float | None = None
    max_ci_tolerance: float | None = None
    ci_cases_path = task_dir / "validation" / "ci-cases.json"
    if ci_cases_path.is_file():
        try:
            manifest = json.loads(ci_cases_path.read_text(encoding="utf-8"))
            reward_type = str(manifest.get("reward_type", "binary"))
            if "rubric" in manifest or reward_type in ("float", "rubric"):
                has_rubric = True
            raw_oracle = manifest.get("oracle_expected_reward")
            if type(raw_oracle) in (int, float):
                oracle_expected_reward = float(raw_oracle)
            tols: list[float] = []
            raw_otol = manifest.get("oracle_reward_tolerance")
            if type(raw_otol) in (int, float):
                tols.append(float(raw_otol))
            for case in manifest.get("cases", []) if isinstance(manifest.get("cases"), list) else []:
                if isinstance(case, dict) and type(case.get("reward_tolerance")) in (int, float):
                    tols.append(float(case["reward_tolerance"]))
            if tols:
                max_ci_tolerance = max(tols)
        except (OSError, json.JSONDecodeError):
            pass

    flags: list[str] = []
    # 1. S1 High Saturation Risk (small non-test patch without tight perf/VRAM threshold)
    if oracle_stats["oracle_present"]:
        changed_loc = oracle_stats["non_test_changed_loc"]
        if changed_loc <= 55 and not has_perf_threshold:
            flags.append("S1_HIGH_SATURATION")
        elif (
            gpus == 0
            and oracle_stats["non_test_modified_files"] <= 1
            and changed_loc < 100
            and not has_perf_threshold
        ):
            flags.append("S1_SINGLE_FILE_CPU_SMALL")

    # 2. S2 Checklist Saturation Risk
    chars = prompt_stats["prompt_chars"]
    bullets = prompt_stats["prompt_bullets"]
    backticks = prompt_stats["prompt_backticks"]
    lines = max(prompt_stats["prompt_lines"], 1)
    if chars > 3500 or bullets > 12 or backticks > 35 or (backticks >= 20 and (backticks / lines) > 1.5):
        flags.append("S2_CHECKLIST_SATURATION")

    # 3. C6 Underspecified Zero-Pass Risk
    if chars < 600:
        flags.append("C6_UNDERSPECIFIED")

    # 4. Reward contract readiness
    if not (has_reward_json and has_reward_txt and has_mode_0644):
        flags.append("REWARD_CONTRACT_INCOMPLETE")

    # 5. Gate CR (CR-1..CR-6) static verifier & rubric checks
    repo_root_for_task = task_dir.parent.parent if task_dir.parent.name == "tasks" else task_dir.parent
    cr_findings = gate3.check_task(task_dir, repo_root=repo_root_for_task, severity="warning")
    for finding in cr_findings:
        mapped_flag = CR_RULE_TO_FLAG.get(finding.rule)
        if mapped_flag and mapped_flag not in flags:
            flags.append(mapped_flag)

    high_flags = {
        "S1_HIGH_SATURATION",
        "S2_CHECKLIST_SATURATION",
        "C6_UNDERSPECIFIED",
        *CR_RULE_TO_FLAG.values(),
    }
    if any(f in high_flags for f in flags):
        risk_level = "HIGH"
    elif flags:
        risk_level = "MEDIUM"
    else:
        risk_level = "LOW"

    return TaskPrescreen(
        task=slug,
        domain=domain,
        task_type=task_type,
        gpus=gpus,
        has_reward_json=has_reward_json,
        has_reward_txt=has_reward_txt,
        has_mode_0644=has_mode_0644,
        reward_type=reward_type,
        has_rubric_support=has_rubric,
        has_perf_threshold=has_perf_threshold,
        oracle_expected_reward=oracle_expected_reward,
        max_ci_tolerance=max_ci_tolerance,
        flags=flags,
        risk_level=risk_level,
        **oracle_stats,
        **prompt_stats,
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


def run_prescreen(
    repo_root: Path,
    *,
    base: str | None = None,
    head: str | None = None,
    tasks: list[str] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    tasks_root = repo_root / "tasks"
    if base and not head:
        head = "HEAD"
    mode = "pr" if (base and head) else "all"
    selected_dirs: list[Path] = []

    if mode == "pr":
        assert base is not None and head is not None
        diff_base = _resolve_diff_base(repo_root, base, head)
        changed = _git(repo_root, "diff", "--name-only", diff_base, head).stdout.splitlines()
        slugs: set[str] = set()
        for raw in changed:
            parts = PurePosixPath(raw.strip().lstrip("/")).parts
            if len(parts) >= 3 and parts[0] == "tasks":
                slugs.add(parts[1])
        selected_dirs = [
            tasks_root / slug
            for slug in sorted(slugs)
            if (tasks_root / slug / "task.toml").is_file()
        ]
    elif tasks:
        selected_dirs = [tasks_root / slug for slug in tasks if (tasks_root / slug).is_dir()]
    elif tasks_root.is_dir():
        selected_dirs = sorted(
            p for p in tasks_root.iterdir() if p.is_dir() and (p / "task.toml").is_file()
        )

    results = [prescreen_task(d) for d in selected_dirs]
    flag_counts: dict[str, int] = {}
    for item in results:
        for flag in item.flags:
            flag_counts[flag] = flag_counts.get(flag, 0) + 1

    strict_blockers = {
        "S1_HIGH_SATURATION",
        "S1_SINGLE_FILE_CPU_SMALL",
        "S2_CHECKLIST_SATURATION",
        "C6_UNDERSPECIFIED",
        *CR_RULE_TO_FLAG.values(),
    }
    strict_failures = [
        item.task for item in results if any(f in strict_blockers for f in item.flags)
    ]
    status = "fail" if (strict and strict_failures) else "pass"

    return {
        "gate": "gate4_task_prescreen",
        "mode": mode,
        "strict": strict,
        "tasks_analyzed": len(results),
        "flag_counts": dict(sorted(flag_counts.items())),
        "strict_failures": strict_failures,
        "status": status,
        "tasks": [asdict(r) for r in results],
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    icon = "PASS" if report["status"] == "pass" else "FAIL"
    lines = [
        f"### Gate 4 — Saturation-Risk & Prompt Contract Pre-Screen: **{icon}**",
        "",
        f"- Mode: `{report['mode']}` | Tasks analyzed: `{report['tasks_analyzed']}`",
    ]
    if report["flag_counts"]:
        bits = ", ".join(f"`{k}`: {v}" for k, v in report["flag_counts"].items())
        lines.append(f"- Risk flags: {bits}")
    if report["tasks"]:
        lines.append("")
        lines.append(
            "| Task | GPUs | Non-Test LoC (+ / -) | Files | Langs | Prompt Chars / Bullets / SpecIdx | Reward / Rubric | Risk | Flags |"
        )
        lines.append("|---|---:|---:|---:|---|---:|---|---|---|")
        for t in report["tasks"]:
            loc_str = f"{t['non_test_changed_loc']} (+{t['non_test_added_loc']}/-{t['non_test_deleted_loc']})"
            langs = ", ".join(t["languages"]) or "-"
            prompt_str = f"{t['prompt_chars']} / {t['prompt_bullets']} / {t['spec_index']}"
            rw = f"{t['reward_type']}"
            if t["has_reward_json"] and t["has_reward_txt"] and t["has_mode_0644"]:
                rw += " (0644 dual)"
            else:
                rw += " (incomplete)"
            if t["has_rubric_support"]:
                rw += " +rubric"
            flags_str = ", ".join(f"`{f}`" for f in t["flags"]) or "none"
            lines.append(
                f"| `{t['task']}` | {t['gpus']} | {loc_str} | {t['non_test_modified_files']} "
                f"| {langs} | {prompt_str} | {rw} | **{t['risk_level']}** | {flags_str} |"
            )
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base", help="Base git ref/SHA for PR diff mode")
    parser.add_argument("--head", help="Head git ref/SHA for PR diff mode")
    parser.add_argument("--task", action="append", dest="tasks", help="Specific task slug(s) to analyze")
    parser.add_argument("--all", action="store_true", help="Analyze all tasks in repository")
    parser.add_argument("--strict", action="store_true", help="Fail on S1/S2/C6 saturation/underspec flags")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--markdown-summary", type=Path, help="Append markdown summary to path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all and (args.base or args.head or args.tasks):
        parser.error("--all cannot be combined with --base/--head/--task")
    head = args.head or ("HEAD" if args.base else None)
    report = run_prescreen(
        args.repo_root.resolve(),
        base=args.base,
        head=head,
        tasks=args.tasks,
        strict=args.strict,
    )
    if args.markdown_summary is not None:
        args.markdown_summary.parent.mkdir(parents=True, exist_ok=True)
        with args.markdown_summary.open("a", encoding="utf-8") as handle:
            handle.write(render_markdown_summary(report) + "\n")

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"[Gate 4] status={report['status']} mode={report['mode']} "
            f"tasks={report['tasks_analyzed']} flags={report['flag_counts']}"
        )
        for t in report["tasks"]:
            if t["flags"]:
                print(
                    f"  [{t['risk_level']}] {t['task']}: loc={t['non_test_changed_loc']} "
                    f"files={t['non_test_modified_files']} chars={t['prompt_chars']} "
                    f"bullets={t['prompt_bullets']} spec_idx={t['spec_index']} flags={t['flags']}"
                )
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
