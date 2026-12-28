#!/usr/bin/env python3
"""Gate 2: Container reproducibility, resource concurrency, and security gate.

Performs static AST and line/regex checks across:
  - `environment/Dockerfile`
  - `task.toml`
  - `tests/test.sh` and `tests/*.py`

Checks:
1. Reproducibility:
   - Hard-reject `snapshot.debian.org` in `environment/Dockerfile`.
   - Hard-reject known-removed Ubuntu archive pins (e.g.
     `git=1:2.34.1-1ubuntu1.17`, `git-man=1:2.34.1-1ubuntu1.17`).
   - Hard-reject unpinned `:latest` or implicit untagged `FROM` images
     (excluding `scratch`, build-arg images, and named multi-stage refs).
2. Privilege, network, and reward-permission isolation:
   - Hard-reject root agent execution (`[agent].user` must be non-root, and
     `Dockerfile` must either end with a non-root `USER` matching `[agent].user`
     or provision/configure that non-root account without ending in `USER root`).
   - Hard-reject `[verifier].network_mode != "no-network"` and legacy
     `[verifier].environment_mode == "separate"`.
   - Require `chmod` restricting `/tests` (`chmod 700 /tests` / `0700` /
     `go-rwx`) in `tests/test.sh` for newly added tasks (diff-ratcheted for
     edits to existing tasks so comment-only maintenance PRs are never blocked).
   - Hard-reject `0600` / `0o600` permissions on `/logs/verifier/reward.txt`
     or `reward.json` (shell `chmod`, `install -m 600`, `umask 077` combined
     with reward writes, and Python `os.open`/`os.chmod`/`os.fchmod`/
     `Path.chmod` AST checks); require host-readable `0644` writes of both
     `reward.json` and `reward.txt` for new tasks.
   - Hard-reject root `chmod -R` or dereferencing `chown -R` (without `-h` /
     `--no-dereference`) on candidate-writable `/workspace` paths (including
     indented blocks).
3. Cgroup-aware build concurrency:
   - Reject unguarded `$(nproc)` / `` `nproc` `` / `os.cpu_count()` passed
     directly to `cmake --build -j`, `make -j`, `ninja -j`, or `cargo build -j`
     inside `tests/` without cgroup `cpu.max` / `cfs_quota_us` clamping.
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
sys.path.insert(0, str(REPO_ROOT / ".github/scripts"))
import task_ci  # noqa: E402

REMOVED_UBUNTU_ARCHIVE_PINS: tuple[str, ...] = (
    "git=1:2.34.1-1ubuntu1.17",
    "git-man=1:2.34.1-1ubuntu1.17",
)
FRAGILE_JAMMY_GIT_PIN_RE = re.compile(
    r"\bgit(?:-man)?=1:2\.34\.1-1ubuntu1\.[0-9A-Za-z._+-]+"
)

FROM_LINE_RE = re.compile(
    r"^\s*FROM\s+(?:--platform=\S+\s+)?([^\s#]+)(?:\s+AS\s+([A-Za-z0-9_.-]+))?\s*(?:#.*)?$",
    re.IGNORECASE,
)
DOCKERFILE_ARITH_RE = re.compile(r"\$\(\([^)]*\)\)")
DOCKERFILE_HEREDOC_START_RE = re.compile(
    r"(?<![<(\w])<<-?(?!<)\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1(?=$|[\s;|&)#])"
)
DOCKERFILE_USER_RE = re.compile(r"^\s*USER\s+([^\s#]+)\s*(?:#.*)?$", re.IGNORECASE)

CHMOD_TESTS_RE = re.compile(
    r"(?:chmod\s+(?:-[a-zA-Z]+\s+)*(?:0?700|go-rwx|u=rwx,go=|a-rwx,u\+rwx)\s+[^\n]*(?:/tests\b|\$TESTS_DIR\b|\$\{TESTS_DIR\}))"
    r"|(?:os\.chmod\s*\(\s*['\"]/tests['\"]\s*,\s*0o?700\s*\))"
)

SHELL_REWARD_0600_RE = re.compile(
    r"(?:chmod\s+(?:-[a-zA-Z]+\s+)*(?:0?600|go-rwx|u=rw,go=)\s+[^\n]*reward\.(?:txt|json))"
    r"|(?:install\s+[^\n]*-m\s*0?600[^\n]*reward\.(?:txt|json))"
)
SHELL_UMASK_077_RE = re.compile(r"(?:^|[;&|]\s*)umask\s+0?077\b")

ROOT_CHMOD_R_WORKSPACE_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:sudo\s+)?chmod\s+[^\n]*-[a-zA-Z]*R[^\n]*/workspace\b"
)
ROOT_CHOWN_R_WORKSPACE_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:sudo\s+)?chown\s+([^\n]*/workspace\b)"
)

DIRECT_ROOT_CANDIDATE_EXEC_RE = re.compile(
    r"(?:^|[;&|]\s*|\s)(?:"
    r"(?:(?:/[^\s'\"]+/)?python(?:3(?:\.\d+)?)?\s+(?:-[A-Za-z]+\s+)*-m\s+)?pytest\b"
    r"|(?:(?:/[^\s'\"]+/)?cargo\s+(?:build|test)\b)"
    r"|(?:(?:npx|pnpm(?:\s+exec)?|yarn|(?:/[^\s'\"]+/)?node_modules/\.bin/)?\s*vitest\b)"
    r"|(?:(?:/[^\s'\"]+/)?vllm\s+serve\b)"
    r")"
)
PRIV_DROP_RE = re.compile(
    r"(?:\bsetpriv\b|\brunuser\b|\bsudo\s+(?:[^\n]*\s+)?-u\b|\bsu\s+(?:-|[^\s]+\s+-c\b|[^\s]+)|--reuid=|\buid=65534\b)"
)
SHELL_VAR_ASSIGN_RE = re.compile(r"^\s*(?:local\s+|export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$")
NON_EXEC_PREFIX_RE = re.compile(r"^\s*(?:echo|printf|logger)\b")

SHELL_BUILD_UNGUARDED_NPROC_RE = re.compile(
    r"\b(?:cmake\s+--build|make|ninja|cargo\s+build)\b[^\n]*(?:-j|--jobs(?:=|\s+))\s*[\"']?"
    r"(?:\$\(\s*nproc\s*\)|`\s*nproc\s*`)[\"']?"
)
CGROUP_QUOTA_CLAMP_RE = re.compile(r"cpu\.max|cfs_quota_us", re.IGNORECASE)

REWARD_0644_HINT_RE = re.compile(
    r"0o?644|write_reward_atomic|write_float_reward_atomic|umask\s+0?022|"
    r"chmod\s+(?:-[a-zA-Z]+\s+)*0?644|install\s+[^\n]*-m\s*0?644"
)
REWARD_JSON_RE = re.compile(r"reward\.json")
REWARD_TXT_RE = re.compile(r"reward\.txt")

# Rules that carry pre-existing legacy baseline debt on untouched main tasks.
# New tasks in PR mode and `--strict` always fail on these.
LEGACY_ADVISORY_RULES: frozenset[str] = frozenset({
    "snapshot-debian-org",
    "removed-ubuntu-pin",
    "dockerfile-missing-nonroot-user",
    "direct-root-candidate-exec",
    "missing-chmod-tests",
    "missing-dual-reward-0644",
})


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


def _strip_shell_comments(line: str) -> str:
    stripped = line.lstrip()
    if stripped.startswith("#"):
        return ""
    return line


def _strip_comments_for_file(text: str, suffix: str) -> str:
    """Strip comment-only text so comments cannot satisfy security checks."""
    if suffix == ".sh":
        out_lines: list[str] = []
        for raw in text.splitlines():
            s = raw.lstrip()
            if s.startswith("#"):
                continue
            out_lines.append(raw)
        return "\n".join(out_lines)
    if suffix == ".py":
        try:
            tokens = tokenize.generate_tokens(io.StringIO(text).readline)
            kept: list[str] = []
            for tok in tokens:
                if tok.type == tokenize.COMMENT:
                    continue
                kept.append(tok.string)
            return " ".join(kept)
        except (tokenize.TokenError, IndentationError):
            return "\n".join(
                line for line in text.splitlines() if not line.lstrip().startswith("#")
            )
    return text


def _normalize_user_principal(user: str) -> str:
    cleaned = user.strip().strip('"').strip("'")
    return cleaned.split(":", 1)[0].strip().lower()


def _is_root_principal(user: str) -> bool:
    principal = _normalize_user_principal(user)
    return principal == "root" or bool(re.fullmatch(r"0+", principal))


def _dockerfile_provisions_user(dockerfile_text: str, user_name: str) -> bool:
    """Return True if Dockerfile provisions or explicitly delegates ownership/exec to user_name."""
    escaped = re.escape(user_name)
    patterns = (
        rf"\b(?:useradd|adduser)\b[^\n]*\b{escaped}\b",
        rf"\bchown\b[^\n]*\b{escaped}(?::[A-Za-z0-9_.-]+)?\b",
        rf"\binstall\b[^\n]*-o\s+{escaped}\b",
        rf"\bsu\b[^\n]*\b{escaped}\b",
    )
    non_comment = _strip_comments_for_file(dockerfile_text, ".sh")
    return any(re.search(pat, non_comment) for pat in patterns)


def _is_unpinned_from_image(image_ref: str, defined_stages: set[str]) -> str | None:
    """Return reason if a FROM image ref is unpinned (:latest or implicit untagged), else None."""
    ref = image_ref.strip().strip('"').strip("'")
    if not ref or ref.lower() == "scratch":
        return None
    if ref.lower() in defined_stages:
        return None
    # Build-arg parameterized image (e.g. $BASE_IMAGE or ${BASE_IMAGE})
    if "$" in ref:
        return None
    # Digest-pinned image (@sha256:...) is always pinned even without tag
    if "@sha256:" in ref.lower():
        return None
    # Split off registry port (e.g. host:5000/repo/img:tag) by inspecting only the last path segment
    last_segment = ref.rsplit("/", 1)[-1]
    if ":" not in last_segment:
        return f"Unpinned implicit-latest FROM {ref!r} breaks reproducibility; pin an explicit tag or digest"
    tag = last_segment.rsplit(":", 1)[-1].lower()
    if tag == "latest":
        return f"Unpinned FROM {ref!r} breaks build reproducibility; pin an explicit tag or digest"
    return None


def _check_dockerfile(
    rel_path: str,
    text: str,
    *,
    strict_all: bool,
    expected_agent_user: str | None = None,
) -> list[Finding]:
    findings: list[Finding] = []
    # Track USER instructions per build stage so a builder stage's `USER agent`
    # cannot mask a missing/root USER in the final runtime stage.
    stage_users: list[tuple[int, str]] = []
    stage_final_user: dict[str, tuple[int, str] | None] = {}
    current_stage_name: str | None = None
    final_stage_lines: list[str] = []
    defined_stages: set[str] = set()
    lines = text.splitlines()
    heredoc_delim: str | None = None
    for lineno, raw_line in enumerate(lines, start=1):
        in_heredoc = heredoc_delim is not None
        if in_heredoc:
            if raw_line.strip() == heredoc_delim:
                heredoc_delim = None
                continue
        line = _strip_shell_comments(raw_line)
        if not line.strip():
            continue
        if "snapshot.debian.org" in line:
            findings.append(
                Finding(
                    severity="error" if strict_all else "warning",
                    rule="snapshot-debian-org",
                    path=rel_path,
                    line=lineno,
                    message=(
                        "Dockerfile references snapshot.debian.org (unreliable HTTP 509 "
                        "rate limits); use standard Debian/Ubuntu archive mirrors instead"
                    ),
                )
            )
        for m_pin in FRAGILE_JAMMY_GIT_PIN_RE.finditer(line):
            bad_pin = m_pin.group(0)
            findings.append(
                Finding(
                    severity="error" if strict_all else "warning",
                    rule="removed-ubuntu-pin",
                    path=rel_path,
                    line=lineno,
                    message=(
                        f"Dockerfile pins fragile/removed Ubuntu Jammy archive package {bad_pin!r}; "
                        "use unpinned security track or a non-ephemeral mirror package"
                    ),
                )
            )
        if in_heredoc:
            # Skip Dockerfile FROM/USER instruction parsing inside non-Dockerfile heredoc bodies.
            continue
        m_from = FROM_LINE_RE.match(line)
        if m_from is not None:
            if current_stage_name is not None:
                stage_final_user[current_stage_name] = stage_users[-1] if stage_users else None
            image_ref = m_from.group(1)
            stage_name = m_from.group(2)
            unpinned_msg = _is_unpinned_from_image(image_ref, defined_stages)
            if unpinned_msg is not None:
                findings.append(
                    Finding(
                        severity="error",
                        rule="from-latest",
                        path=rel_path,
                        line=lineno,
                        message=unpinned_msg,
                    )
                )
            inherited = stage_final_user.get(image_ref.strip().lower())
            stage_users = [inherited] if inherited is not None else []
            current_stage_name = stage_name.lower() if stage_name else None
            if stage_name:
                defined_stages.add(stage_name.lower())
            final_stage_lines = [line]
        else:
            final_stage_lines.append(line)
        m_user = DOCKERFILE_USER_RE.match(line)
        if m_user is not None:
            stage_users.append((lineno, m_user.group(1)))
        # Strip shell arithmetic $((...)) before detecting heredoc start so $((1<<N)) never triggers.
        line_no_arith = DOCKERFILE_ARITH_RE.sub("", line)
        m_heredoc = DOCKERFILE_HEREDOC_START_RE.search(line_no_arith)
        if m_heredoc is not None:
            heredoc_delim = m_heredoc.group(2)

    # Non-root user check on the final stage:
    # 1. Explicit final `USER root` / `USER 0` / `USER "root"` / `USER 0000` is always flagged.
    # 2. If no `USER` line exists in the final stage, accept when task.toml sets a non-root
    #    [agent].user AND the final stage provisions/uses that account (matching pi-harbor-node).
    if stage_users:
        final_line, final_raw = stage_users[-1]
        if _is_root_principal(final_raw):
            findings.append(
                Finding(
                    severity="error" if strict_all else "warning",
                    rule="dockerfile-missing-nonroot-user",
                    path=rel_path,
                    line=final_line,
                    message=(
                        f"Dockerfile ends with root `USER {final_raw}`; must run as a non-root "
                        "user (e.g. `USER agent`) matching [agent].user in task.toml"
                    ),
                )
            )
        elif expected_agent_user and not _is_root_principal(expected_agent_user):
            final_user = _normalize_user_principal(final_raw)
            exp_user = _normalize_user_principal(expected_agent_user)
            if final_user != exp_user and strict_all:
                findings.append(
                    Finding(
                        severity="error",
                        rule="dockerfile-user-mismatch",
                        path=rel_path,
                        line=final_line,
                        message=(
                            f"Final Dockerfile USER {final_user!r} does not match task.toml "
                            f"[agent].user {exp_user!r}"
                        ),
                    )
                )
    else:
        exp_user = _normalize_user_principal(expected_agent_user) if expected_agent_user else ""
        final_stage_text = "\n".join(final_stage_lines) if final_stage_lines else text
        provisioned = bool(
            exp_user
            and not _is_root_principal(exp_user)
            and _dockerfile_provisions_user(final_stage_text, exp_user)
        )
        if not provisioned:
            findings.append(
                Finding(
                    severity="error" if strict_all else "warning",
                    rule="dockerfile-missing-nonroot-user",
                    path=rel_path,
                    line=None,
                    message=(
                        "Dockerfile must end with a non-root USER instruction (e.g. `USER agent`) "
                        "or provision the non-root [agent].user declared in task.toml"
                    ),
                )
            )
    return findings


def _check_task_toml(
    rel_path: str, text: str, slug: str
) -> tuple[list[Finding], str | None, str]:
    findings: list[Finding] = []
    try:
        cfg = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        findings.append(
            Finding(
                severity="error",
                rule="invalid-task-toml",
                path=rel_path,
                line=None,
                message=f"Unable to parse task.toml: {exc}",
            )
        )
        return findings, None, "root"

    agent = cfg.get("agent", {})
    agent_user = agent.get("user") if isinstance(agent, dict) else None
    if not isinstance(agent_user, str) or not agent_user.strip():
        findings.append(
            Finding(
                severity="error",
                rule="missing-agent-user",
                path=rel_path,
                line=None,
                message="[agent].user must be explicitly set to a non-root user (e.g. 'agent')",
            )
        )
    elif _is_root_principal(agent_user) and slug not in task_ci.LEGACY_ROOT_AGENT_TASKS:
        findings.append(
            Finding(
                severity="error",
                rule="root-agent-user",
                path=rel_path,
                line=None,
                message=(
                    f"[agent].user = {agent_user!r} runs the agent as root; "
                    "must use a non-root user such as 'agent'"
                ),
            )
        )

    verifier = cfg.get("verifier", {})
    verifier_user = "root"
    if isinstance(verifier, dict):
        raw_v_user = verifier.get("user")
        if isinstance(raw_v_user, str) and raw_v_user.strip():
            verifier_user = raw_v_user.strip()
        net_mode = verifier.get("network_mode", "no-network")
        if net_mode != "no-network":
            findings.append(
                Finding(
                    severity="error",
                    rule="verifier-network-mode",
                    path=rel_path,
                    line=None,
                    message=(
                        f"[verifier].network_mode must be 'no-network', got {net_mode!r}"
                    ),
                )
            )
        env_mode = verifier.get("environment_mode")
        if env_mode == "separate":
            findings.append(
                Finding(
                    severity="error",
                    rule="verifier-separate-mode",
                    path=rel_path,
                    line=None,
                    message=(
                        "Legacy [verifier].environment_mode = 'separate' is prohibited; "
                        "use isolated shared-container verification"
                    ),
                )
            )
    return findings, (agent_user if isinstance(agent_user, str) else None), verifier_user


def _is_reward_expr(node: ast.AST, reward_vars: set[str]) -> bool:
    """Heuristically detect whether an AST expression refers to reward.txt/reward.json."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return bool(re.search(r"reward\.(?:txt|json)", node.value))
    if isinstance(node, ast.Name):
        return node.id in reward_vars
    if isinstance(node, ast.JoinedStr):
        for val in node.values:
            if _is_reward_expr(val, reward_vars):
                return True
    if isinstance(node, ast.BinOp):
        return _is_reward_expr(node.left, reward_vars) or _is_reward_expr(node.right, reward_vars)
    if isinstance(node, ast.Call):
        return any(_is_reward_expr(a, reward_vars) for a in node.args) or (
            isinstance(node.func, ast.Attribute) and _is_reward_expr(node.func.value, reward_vars)
        )
    if isinstance(node, ast.Attribute):
        return _is_reward_expr(node.value, reward_vars)
    return False


def _const_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    return None


def _check_python_verifier_file(rel_path: str, text: str) -> list[Finding]:
    """AST checks on tests/*.py for 0o600 reward modes and unguarded os.cpu_count() builds."""
    findings: list[Finding] = []
    try:
        tree = ast.parse(text, filename=rel_path)
    except SyntaxError:
        return findings

    stripped_py = _strip_comments_for_file(text, ".py")
    has_cgroup_clamp = bool(CGROUP_QUOTA_CLAMP_RE.search(stripped_py))

    # Track variable names assigned reward paths or opened reward file descriptors
    reward_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            if _is_reward_expr(node.value, reward_vars):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        reward_vars.add(target.id)
        elif isinstance(node, ast.With):
            for item in node.items:
                if item.optional_vars and isinstance(item.optional_vars, ast.Name):
                    if _is_reward_expr(item.context_expr, reward_vars):
                        reward_vars.add(item.optional_vars.id)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        func = node.func
        func_name = ""
        if isinstance(func, ast.Attribute):
            if isinstance(func.value, ast.Name):
                func_name = f"{func.value.id}.{func.attr}"
            else:
                func_name = func.attr
        elif isinstance(func, ast.Name):
            func_name = func.id

        # 1. Check os.open(reward_path, flags, 0o600)
        if func_name == "os.open":
            mode_arg = node.args[2] if len(node.args) >= 3 else None
            if mode_arg is None:
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode_arg = kw.value
            if mode_arg is not None and _const_int(mode_arg) == 0o600:
                path_arg = node.args[0] if node.args else None
                if path_arg is not None and _is_reward_expr(path_arg, reward_vars):
                    findings.append(
                        Finding(
                            severity="error",
                            rule="reward-mode-0600",
                            path=rel_path,
                            line=node.lineno,
                            message=(
                                "os.open(..., 0o600) on reward path creates host-unreadable "
                                "reward files; use 0o644 atomic writes"
                            ),
                        )
                    )

        # 2. Check os.chmod(path, 0o600) / os.fchmod(fd, 0o600) / path.chmod(0o600)
        if func_name in {"os.chmod", "os.fchmod"}:
            mode_arg = node.args[1] if len(node.args) >= 2 else None
            if mode_arg is None:
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode_arg = kw.value
            target_arg = node.args[0] if node.args else None
            if (
                mode_arg is not None
                and _const_int(mode_arg) == 0o600
                and target_arg is not None
                and _is_reward_expr(target_arg, reward_vars)
            ):
                findings.append(
                    Finding(
                        severity="error",
                        rule="reward-mode-0600",
                        path=rel_path,
                        line=node.lineno,
                        message=(
                            f"{func_name}(..., 0o600) on reward target makes reward files "
                            "unreadable by host collectors; use 0o644"
                        ),
                    )
                )
        elif isinstance(func, ast.Attribute) and func.attr == "chmod":
            mode_arg = node.args[0] if node.args else None
            if mode_arg is None:
                for kw in node.keywords:
                    if kw.arg == "mode":
                        mode_arg = kw.value
            if (
                mode_arg is not None
                and _const_int(mode_arg) == 0o600
                and _is_reward_expr(func.value, reward_vars)
            ):
                findings.append(
                    Finding(
                        severity="error",
                        rule="reward-mode-0600",
                        path=rel_path,
                        line=node.lineno,
                        message=(
                            "Path.chmod(0o600) on reward path makes reward files unreadable "
                            "by host collectors; use 0o644"
                        ),
                    )
                )

        # 3. Check unguarded os.cpu_count() passed to build tools (cmake/make/ninja/cargo)
        if not has_cgroup_clamp and func_name in {
            "subprocess.run",
            "subprocess.check_call",
            "subprocess.check_output",
            "subprocess.Popen",
        }:
            cmd_src = ast.unparse(node)
            if (
                re.search(r"\b(?:cmake|make|ninja|cargo)\b", cmd_src)
                and re.search(r"-j|--jobs", cmd_src)
                and "cpu_count()" in cmd_src
            ):
                findings.append(
                    Finding(
                        severity="error",
                        rule="unguarded-nproc-build",
                        path=rel_path,
                        line=node.lineno,
                        message=(
                            "Build command passes unguarded os.cpu_count() to -j/--jobs without "
                            "cgroup cpu.max clamping"
                        ),
                    )
                )

    return findings


def _iter_shell_logical_commands(text: str) -> list[tuple[int, str]]:
    """Return (start_lineno, collapsed_command) outside heredocs with backslash continuations joined."""
    commands: list[tuple[int, str]] = []
    heredoc_delim: str | None = None
    buf_lines: list[str] = []
    buf_start: int | None = None

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if heredoc_delim is not None:
            if raw_line.strip() == heredoc_delim:
                heredoc_delim = None
            continue
        stripped = _strip_shell_comments(raw_line)
        if not stripped.strip():
            if buf_lines and buf_start is not None:
                commands.append((buf_start, " ".join(buf_lines)))
                buf_lines = []
                buf_start = None
            continue
        if buf_start is None:
            buf_start = lineno
        if stripped.rstrip().endswith("\\"):
            buf_lines.append(stripped.rstrip()[:-1].strip())
            continue
        buf_lines.append(stripped.strip())
        full_cmd = " ".join(buf_lines)
        commands.append((buf_start, full_cmd))
        buf_lines = []
        buf_start = None
        line_no_arith = DOCKERFILE_ARITH_RE.sub("", full_cmd)
        m_heredoc = DOCKERFILE_HEREDOC_START_RE.search(line_no_arith)
        if m_heredoc is not None:
            heredoc_delim = m_heredoc.group(2)

    if buf_lines and buf_start is not None:
        commands.append((buf_start, " ".join(buf_lines)))
    return commands


def _check_shell_script(
    rel_path: str,
    text: str,
    *,
    is_entrypoint: bool,
    require_chmod_tests: bool,
    require_dual_reward: bool,
    all_tests_code: str,
    verifier_user: str = "root",
    strict_new_task: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    lines = text.splitlines()
    non_comment_text = _strip_comments_for_file(text, ".sh")
    has_cgroup_clamp = bool(CGROUP_QUOTA_CLAMP_RE.search(non_comment_text))
    umask_077_line: int | None = None

    for lineno, raw_line in enumerate(lines, start=1):
        line = _strip_shell_comments(raw_line)
        if not line.strip():
            continue
        if SHELL_UMASK_077_RE.search(line) and umask_077_line is None:
            umask_077_line = lineno
        if SHELL_REWARD_0600_RE.search(line):
            findings.append(
                Finding(
                    severity="error",
                    rule="reward-mode-0600",
                    path=rel_path,
                    line=lineno,
                    message=(
                        "Setting 0600 permissions on /logs/verifier/reward.{txt,json} breaks "
                        "host artifact collection; publish reward files atomically with mode 0644"
                    ),
                )
            )
        if ROOT_CHMOD_R_WORKSPACE_RE.search(line):
            findings.append(
                Finding(
                    severity="error",
                    rule="root-chmod-r-workspace",
                    path=rel_path,
                    line=lineno,
                    message=(
                        "Recursive root `chmod -R` on candidate-writable /workspace path risks "
                        "symlink escape; avoid recursive chmod or use non-dereferencing snapshot copy"
                    ),
                )
            )
        m_chown = ROOT_CHOWN_R_WORKSPACE_RE.search(line)
        if m_chown is not None:
            args_part = m_chown.group(1)
            has_recursive = bool(re.search(r"(?:^|\s)-[a-zA-Z]*R|--recursive", args_part))
            has_no_deref = bool(re.search(r"(?:^|\s)-[a-zA-Z]*h|--no-dereference", args_part))
            if has_recursive and not has_no_deref:
                findings.append(
                    Finding(
                        severity="error",
                        rule="root-chown-r-workspace",
                        path=rel_path,
                        line=lineno,
                        message=(
                            "Recursive root `chown -R` without `-h`/`--no-dereference` on "
                            "candidate-writable /workspace path risks symlink escape"
                        ),
                    )
                )
        if not has_cgroup_clamp and SHELL_BUILD_UNGUARDED_NPROC_RE.search(line):
            findings.append(
                Finding(
                    severity="error",
                    rule="unguarded-nproc-build",
                    path=rel_path,
                    line=lineno,
                    message=(
                        "Build command passes unguarded $(nproc)/`nproc` to -j without cgroup "
                        "cpu.max clamping (can cause container OOM or timeout)"
                    ),
                )
            )

    if is_entrypoint and _is_root_principal(verifier_user):
        priv_drop_vars: set[str] = set()
        for start_line, cmd_line in _iter_shell_logical_commands(text):
            m_assign = SHELL_VAR_ASSIGN_RE.match(cmd_line)
            if m_assign is not None and PRIV_DROP_RE.search(m_assign.group(2)):
                priv_drop_vars.add(m_assign.group(1))
                continue
            if NON_EXEC_PREFIX_RE.match(cmd_line):
                continue
            m_exec = DIRECT_ROOT_CANDIDATE_EXEC_RE.search(cmd_line)
            if m_exec is None:
                continue
            uses_priv_drop = bool(PRIV_DROP_RE.search(cmd_line)) or any(
                re.search(rf"\$\{{?{re.escape(var)}\b", cmd_line) for var in priv_drop_vars
            )
            if not uses_priv_drop:
                findings.append(
                    Finding(
                        severity="error" if strict_new_task else "warning",
                        rule="direct-root-candidate-exec",
                        path=rel_path,
                        line=start_line,
                        message=(
                            "tests/test.sh invokes candidate test/build/serving tool "
                            f"({m_exec.group(0).strip()!r}) directly as root while "
                            "[verifier].user is root; drop privileges via setpriv/runuser/su/sudo -u "
                            "(or uid=65534) before executing candidate code"
                        ),
                    )
                )

    if umask_077_line is not None and (
        REWARD_TXT_RE.search(non_comment_text) or REWARD_JSON_RE.search(non_comment_text)
    ):
        if not REWARD_0644_HINT_RE.search(non_comment_text):
            findings.append(
                Finding(
                    severity="error",
                    rule="reward-mode-0600",
                    path=rel_path,
                    line=umask_077_line,
                    message=(
                        "`umask 077` in a script writing reward.txt/reward.json without explicit "
                        "0644 chmod produces host-unreadable 0600 reward files"
                    ),
                )
            )

    if is_entrypoint:
        # Check chmod restricting /tests (against comment-stripped code)
        if not CHMOD_TESTS_RE.search(all_tests_code):
            findings.append(
                Finding(
                    severity="error" if require_chmod_tests else "warning",
                    rule="missing-chmod-tests",
                    path=rel_path,
                    line=None,
                    message=(
                        "Verifier entrypoint tests/test.sh should restrict /tests permissions "
                        "(e.g. `chmod 700 /tests` or `chmod go-rwx /tests`) at startup"
                    ),
                )
            )
        # Check host-readable 0644 dual reward.json + reward.txt publishing (comment-stripped)
        has_json = bool(REWARD_JSON_RE.search(all_tests_code))
        has_txt = bool(REWARD_TXT_RE.search(all_tests_code))
        has_0644 = bool(REWARD_0644_HINT_RE.search(all_tests_code))
        if not (has_json and has_txt and has_0644):
            missing_parts = []
            if not has_json:
                missing_parts.append("reward.json")
            if not has_txt:
                missing_parts.append("reward.txt")
            if not has_0644:
                missing_parts.append("0644/umask 022 mode")
            findings.append(
                Finding(
                    severity="error" if require_dual_reward else "warning",
                    rule="missing-dual-reward-0644",
                    path=rel_path,
                    line=None,
                    message=(
                        "Verifier must atomically write host-readable (0644) reward.json AND "
                        f"reward.txt (missing: {', '.join(missing_parts)})"
                    ),
                )
            )

    return findings


def check_task(
    task_dir: Path,
    *,
    repo_root: Path = REPO_ROOT,
    strict_new_task: bool = False,
) -> list[Finding]:
    findings: list[Finding] = []
    slug = task_dir.name

    task_toml = task_dir / "task.toml"
    agent_user: str | None = None
    verifier_user: str = "root"
    if task_toml.is_file():
        rel_toml = task_toml.relative_to(repo_root).as_posix()
        toml_findings, agent_user, verifier_user = _check_task_toml(
            rel_toml, task_toml.read_text(encoding="utf-8", errors="ignore"), slug
        )
        findings.extend(toml_findings)

    dockerfile = task_dir / "environment" / "Dockerfile"
    if dockerfile.is_file():
        rel_df = dockerfile.relative_to(repo_root).as_posix()
        findings.extend(
            _check_dockerfile(
                rel_df,
                dockerfile.read_text(encoding="utf-8", errors="ignore"),
                strict_all=strict_new_task,
                expected_agent_user=agent_user,
            )
        )

    tests_dir = task_dir / "tests"
    if tests_dir.is_dir():
        test_files = sorted(
            p for p in tests_dir.rglob("*") if p.is_file() and not p.is_symlink()
        )
        all_tests_chunks: list[str] = []
        for p in test_files:
            if p.suffix in {".sh", ".py"}:
                try:
                    raw = p.read_text(encoding="utf-8", errors="ignore")
                    all_tests_chunks.append(_strip_comments_for_file(raw, p.suffix))
                except OSError:
                    pass
        all_tests_code = "\n".join(all_tests_chunks)

        for p in test_files:
            rel_p = p.relative_to(repo_root).as_posix()
            if p.suffix == ".sh":
                text = p.read_text(encoding="utf-8", errors="ignore")
                findings.extend(
                    _check_shell_script(
                        rel_p,
                        text,
                        is_entrypoint=(p.name == "test.sh" and p.parent == tests_dir),
                        require_chmod_tests=strict_new_task,
                        require_dual_reward=strict_new_task,
                        all_tests_code=all_tests_code,
                        verifier_user=verifier_user,
                        strict_new_task=strict_new_task,
                    )
                )
            elif p.suffix == ".py":
                text = p.read_text(encoding="utf-8", errors="ignore")
                findings.extend(_check_python_verifier_file(rel_p, text))

    return findings


def _count_base_task_violations(
    repo_root: Path, diff_base: str, slug: str
) -> dict[tuple[str, str], int]:
    """Evaluate the base snapshot of a task consistently so ratchet counts match head."""
    counts: dict[tuple[str, str], int] = {}
    base_findings: list[Finding] = []

    toml_rel = f"tasks/{slug}/task.toml"
    toml_text = _git_show_text(repo_root, diff_base, toml_rel)
    agent_user: str | None = None
    verifier_user: str = "root"
    if toml_text is not None:
        tf, agent_user, verifier_user = _check_task_toml(toml_rel, toml_text, slug)
        base_findings.extend(tf)

    df_rel = f"tasks/{slug}/environment/Dockerfile"
    df_text = _git_show_text(repo_root, diff_base, df_rel)
    if df_text is not None:
        base_findings.extend(
            _check_dockerfile(df_rel, df_text, strict_all=False, expected_agent_user=agent_user)
        )

    base_test_paths = _git_list_tree(repo_root, diff_base, f"tasks/{slug}/tests")
    base_test_contents: dict[str, str] = {}
    stripped_chunks: list[str] = []
    for rel_p in base_test_paths:
        suffix = PurePosixPath(rel_p).suffix
        if suffix not in {".sh", ".py"}:
            continue
        txt = _git_show_text(repo_root, diff_base, rel_p)
        if txt is not None:
            base_test_contents[rel_p] = txt
            stripped_chunks.append(_strip_comments_for_file(txt, suffix))
    all_base_tests_code = "\n".join(stripped_chunks)

    entrypoint_rel = f"tasks/{slug}/tests/test.sh"
    for rel_p, txt in sorted(base_test_contents.items()):
        if rel_p.endswith(".sh"):
            base_findings.extend(
                _check_shell_script(
                    rel_p,
                    txt,
                    is_entrypoint=(rel_p == entrypoint_rel),
                    require_chmod_tests=False,
                    require_dual_reward=False,
                    all_tests_code=all_base_tests_code,
                    verifier_user=verifier_user,
                    strict_new_task=False,
                )
            )
        elif rel_p.endswith(".py"):
            base_findings.extend(_check_python_verifier_file(rel_p, txt))

    for f in base_findings:
        key = (f.rule, f.path)
        counts[key] = counts.get(key, 0) + 1
    return counts


def run_container_and_security(
    repo_root: Path,
    *,
    base: str | None = None,
    head: str | None = None,
    tasks: list[str] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    findings: list[Finding] = []
    if base and not head:
        head = "HEAD"
    mode = "pr" if (base and head) else "all"
    checked_tasks: list[str] = []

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
            if is_new or strict:
                findings.extend(
                    check_task(
                        task_dir,
                        repo_root=repo_root,
                        strict_new_task=True,
                    )
                )
            else:
                # Diff-ratchet on modified existing tasks: evaluate base and head
                # identically (including entrypoint checks) and fail ONLY when a
                # rule's violation count increases compared to diff_base.
                base_counts = _count_base_task_violations(repo_root, diff_base, slug)
                head_findings = check_task(
                    task_dir,
                    repo_root=repo_root,
                    strict_new_task=False,
                )
                seen_counts: dict[tuple[str, str], int] = {}
                for f in head_findings:
                    key = (f.rule, f.path)
                    seen_counts[key] = seen_counts.get(key, 0) + 1
                    if f.severity == "warning":
                        if seen_counts[key] > base_counts.get(key, 0):
                            f = Finding(
                                severity="error",
                                rule=f.rule,
                                path=f.path,
                                line=f.line,
                                message=f"Newly introduced in diff: {f.message}",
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
                check_task(
                    task_dir,
                    repo_root=repo_root,
                    strict_new_task=strict,
                )
            )

    errors = [f for f in findings if f.severity == "error"]
    warnings = [f for f in findings if f.severity == "warning"]
    return {
        "gate": "gate2_container_and_security",
        "mode": mode,
        "strict": strict,
        "checked_tasks": checked_tasks,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "status": "fail" if errors else "pass",
        "findings": [asdict(f) for f in findings],
    }


def render_markdown_summary(report: dict[str, Any]) -> str:
    icon = "PASS" if report["status"] == "pass" else "FAIL"
    lines = [
        f"### Gate 2 — Container Reproducibility, Resource & Security: **{icon}**",
        "",
        f"- Mode: `{report['mode']}` | Checked tasks: `{len(report['checked_tasks'])}` "
        f"| Errors: `{report['error_count']}` | Advisories: `{report['warning_count']}`",
    ]
    if report["findings"]:
        lines.append("")
        lines.append("| Severity | Rule | Path | Line | Message |")
        lines.append("|---|---|---|---|---|")
        for f in report["findings"][:30]:
            msg = str(f["message"]).replace("|", "\\|")
            ln = str(f["line"]) if f["line"] is not None else "-"
            lines.append(f"| {f['severity'].upper()} | `{f['rule']}` | `{f['path']}` | {ln} | {msg} |")
    lines.append("")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=REPO_ROOT)
    parser.add_argument("--base", help="Base git ref/SHA for PR diff mode")
    parser.add_argument("--head", help="Head git ref/SHA for PR diff mode")
    parser.add_argument("--task", action="append", dest="tasks", help="Specific task slug(s) to check")
    parser.add_argument("--all", action="store_true", help="Audit all tasks in repository")
    parser.add_argument("--strict", action="store_true", help="Treat baseline advisories as errors")
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    parser.add_argument("--markdown-summary", type=Path, help="Append markdown summary to path")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.all and (args.base or args.head or args.tasks):
        parser.error("--all cannot be combined with --base/--head/--task")
    head = args.head or ("HEAD" if args.base else None)
    report = run_container_and_security(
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
            f"[Gate 2] status={report['status']} mode={report['mode']} "
            f"tasks={len(report['checked_tasks'])} errors={report['error_count']} "
            f"warnings={report['warning_count']}"
        )
        for f in report["findings"]:
            loc = f"{f['path']}:{f['line']}" if f["line"] is not None else f["path"]
            print(f"  [{f['severity'].upper()}] {f['rule']} ({loc}): {f['message']}")
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
