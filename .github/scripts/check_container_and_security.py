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
import shlex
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

ALLOW_ROOT_PYTEST_RE = re.compile(r"#\s*aib-allow-root-pytest:\s*(.+?)\s*$")
SHELL_VAR_ASSIGN_RE = re.compile(r"^\s*(?:local\s+|export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.+)$")
ENV_ASSIGN_TOKEN_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)=(.*)$")
SHELL_VAR_REF_RE = re.compile(r"^\$\{?([A-Za-z_][A-Za-z0-9_]*)(?:\[@\]|\[\*\])?\}?$")
PYTHON_BIN_RE = re.compile(r"^python(?:\d+(?:\.\d+)*)?$")
SHELL_BIN_SET: frozenset[str] = frozenset({"sh", "bash", "dash", "zsh"})
CARGO_EXEC_SUBCMDS: frozenset[str] = frozenset({"build", "test", "run", "bench"})
PYTEST_VALUE_FLAGS: frozenset[str] = frozenset({
    "-c", "-p", "-k", "-m", "-o", "-W", "-n",
    "--rootdir", "--junitxml", "--basetemp", "--confcutdir", "--log-file",
    "--maxfail", "--durations", "--tb", "--color", "--capture", "--import-mode",
})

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
    """Return (start_lineno, collapsed_command) outside non-shell heredocs with continuations joined."""
    commands: list[tuple[int, str]] = []
    heredoc_delim: str | None = None
    heredoc_is_shell = False
    buf_lines: list[str] = []
    buf_start: int | None = None

    for lineno, raw_line in enumerate(text.splitlines(), start=1):
        if heredoc_delim is not None:
            if raw_line.strip() == heredoc_delim:
                heredoc_delim = None
                heredoc_is_shell = False
                continue
            if heredoc_is_shell:
                stripped = _strip_shell_comments(raw_line)
                if stripped.strip():
                    commands.append((lineno, stripped.strip()))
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
            # Inspect heredoc bodies fed directly to unprivileged-absent `bash`/`sh`.
            head_toks = _tokenize_shell_line(full_cmd[: m_heredoc.start()])
            first_exe = PurePosixPath(head_toks[0]).name if head_toks else ""
            heredoc_is_shell = first_exe in SHELL_BIN_SET

    if buf_lines and buf_start is not None:
        commands.append((buf_start, " ".join(buf_lines)))
    return commands


def _tokenize_shell_line(line: str) -> list[str]:
    try:
        lex = shlex.shlex(line, posix=True, punctuation_chars=";&|")
        lex.whitespace_split = True
        return list(lex)
    except ValueError:
        return line.split()


def _split_shell_subcommands(tokens: list[str]) -> list[list[str]]:
    seps = {";", "&&", "||", "|", "&"}
    out: list[list[str]] = []
    cur: list[str] = []
    for tok in tokens:
        if tok in seps:
            if cur:
                out.append(cur)
                cur = []
        else:
            cur.append(tok)
    if cur:
        out.append(cur)
    return out


def _is_nonroot_uid_or_user(val: str) -> bool:
    cleaned = val.strip().strip('"').strip("'").lstrip("#")
    if not cleaned:
        return False
    # Reject explicit root principals (`root`, `0`, `0000`, `0:0`, `root:root`).
    return not _is_root_principal(cleaned)


def _unwrap_priv_and_wrappers(
    tokens: list[str],
    priv_drop_vars: set[str],
    env_vars: dict[str, str],
) -> tuple[bool, list[str], list[str]]:
    """Strip env/timeout/priv-drop prefixes from a subcommand.

    Returns (dropped_to_nonroot, remaining_tokens, nested_root_shell_cmds).
    Privilege drops are recognized ONLY as leading wrappers before the executable,
    and ONLY when targeting a non-root user/UID.
    """
    i = 0
    n = len(tokens)
    dropped = False
    nested_root_cmds: list[str] = []

    while i < n:
        tok = tokens[i]
        if tok in {"if", "then", "elif", "else", "do", "!", "time", "exec", "nohup"}:
            i += 1
            continue
        m_env = ENV_ASSIGN_TOKEN_RE.match(tok)
        if m_env is not None:
            env_vars[m_env.group(1)] = m_env.group(2)
            i += 1
            continue
        m_var = SHELL_VAR_REF_RE.match(tok)
        if m_var is not None and m_var.group(1) in priv_drop_vars:
            dropped = True
            i += 1
            continue

        exe = PurePosixPath(tok).name
        if exe == "env":
            i += 1
            while i < n:
                t = tokens[i]
                if t == "--":
                    i += 1
                    break
                if t in {"-u", "-C", "--unset", "--chdir", "-S", "--split-string"}:
                    i += 2
                    continue
                if t.startswith("-"):
                    i += 1
                    continue
                m_e = ENV_ASSIGN_TOKEN_RE.match(t)
                if m_e is not None:
                    env_vars[m_e.group(1)] = m_e.group(2)
                    i += 1
                    continue
                break
            continue

        if exe == "timeout":
            i += 1
            while i < n and tokens[i].startswith("-"):
                if tokens[i] in {"-k", "-s", "--kill-after", "--signal"}:
                    i += 2
                else:
                    i += 1
            # Skip duration token
            if i < n:
                i += 1
            continue

        if exe in {"nice", "stdbuf", "ionice"}:
            i += 1
            while i < n and tokens[i].startswith("-"):
                if tokens[i] in {"-n", "-i", "-o", "-e", "-c"}:
                    i += 2
                else:
                    i += 1
            continue

        if exe == "setpriv":
            i += 1
            reuid_val: str | None = None
            while i < n:
                t = tokens[i]
                if t == "--":
                    i += 1
                    break
                if t.startswith("--reuid="):
                    reuid_val = t.split("=", 1)[1]
                    i += 1
                    continue
                if t == "--reuid" and i + 1 < n:
                    reuid_val = tokens[i + 1]
                    i += 2
                    continue
                if t.startswith("--regid=") or t.startswith("--groups="):
                    i += 1
                    continue
                if t in {"--regid", "--groups", "--inh-caps", "--ambient-caps", "--bounding-set"}:
                    i += 2
                    continue
                if t.startswith("-"):
                    i += 1
                    continue
                break
            if reuid_val is not None and _is_nonroot_uid_or_user(reuid_val):
                dropped = True
            continue

        if exe == "runuser":
            i += 1
            target_user: str | None = None
            while i < n:
                t = tokens[i]
                if t == "--":
                    i += 1
                    break
                if t in {"-u", "--user", "-l", "--login"} and i + 1 < n:
                    target_user = tokens[i + 1]
                    i += 2
                    continue
                if t.startswith("--user="):
                    target_user = t.split("=", 1)[1]
                    i += 1
                    continue
                if t in {"-g", "-G", "-s", "-c", "--group", "--supp-group", "--shell", "--command"}:
                    if t in {"-c", "--command"} and i + 1 < n:
                        nested_root_cmds.append(tokens[i + 1])
                    i += 2
                    continue
                if t.startswith("-"):
                    i += 1
                    continue
                break
            if target_user is not None and _is_nonroot_uid_or_user(target_user):
                dropped = True
                nested_root_cmds.clear()
            continue

        if exe == "sudo":
            i += 1
            target_user = None
            while i < n:
                t = tokens[i]
                if t == "--":
                    i += 1
                    break
                if t in {"-u", "--user"} and i + 1 < n:
                    target_user = tokens[i + 1]
                    i += 2
                    continue
                if t.startswith("--user="):
                    target_user = t.split("=", 1)[1]
                    i += 1
                    continue
                if t in {"-g", "-p", "-C", "-D", "-r", "-t"}:
                    i += 2
                    continue
                if t.startswith("-"):
                    i += 1
                    continue
                break
            if target_user is not None and _is_nonroot_uid_or_user(target_user):
                dropped = True
            continue

        if exe == "su":
            i += 1
            target_user = None
            su_cmd: str | None = None
            while i < n:
                t = tokens[i]
                if t in {"-", "-l", "--login", "-m", "-p", "--preserve-environment"}:
                    i += 1
                    continue
                if t in {"-s", "--shell", "-g", "--group", "-G", "--supp-group"} and i + 1 < n:
                    i += 2
                    continue
                if t in {"-c", "--command"} and i + 1 < n:
                    su_cmd = tokens[i + 1]
                    i += 2
                    continue
                if t.startswith("--command="):
                    su_cmd = t.split("=", 1)[1]
                    i += 1
                    continue
                if t == "--":
                    i += 1
                    if i < n and target_user is None:
                        target_user = tokens[i]
                        i += 1
                    break
                if t.startswith("-"):
                    i += 1
                    continue
                if target_user is None:
                    target_user = t
                    i += 1
                    continue
                break
            if target_user is not None and _is_nonroot_uid_or_user(target_user):
                dropped = True
            elif su_cmd is not None:
                # `su root -c "..."` or `su -c "..."` executes as root!
                nested_root_cmds.append(su_cmd)
            continue

        break

    return dropped, tokens[i:], nested_root_cmds


def _is_nonroot_priv_drop_definition(rhs: str) -> bool:
    """Return True only if a shell variable/array assignment starts with a real non-root priv drop."""
    cleaned = rhs.strip()
    if cleaned.startswith("(") and cleaned.endswith(")"):
        cleaned = cleaned[1:-1].strip()
    elif (cleaned.startswith('"') and cleaned.endswith('"')) or (
        cleaned.startswith("'") and cleaned.endswith("'")
    ):
        cleaned = cleaned[1:-1].strip()
    toks = _tokenize_shell_line(cleaned)
    if not toks:
        return False
    first_exe = PurePosixPath(toks[0]).name
    if first_exe not in {"setpriv", "runuser", "sudo", "su"}:
        return False
    dropped, _rest, _nested = _unwrap_priv_and_wrappers(toks, set(), {})
    return dropped


def _has_allow_root_pytest_pragma(lines: list[str], lineno: int) -> bool:
    for ln in (lineno, lineno - 1):
        if 1 <= ln <= len(lines):
            m = ALLOW_ROOT_PYTEST_RE.search(lines[ln - 1])
            if m is not None and len(m.group(1).strip()) >= 5:
                return True
    return False


def _is_sanctioned_isolated_tests_pytest(
    pytest_args: list[str],
    *,
    python_isolated: bool,
    env_vars: dict[str, str],
) -> bool:
    """Allow template-sanctioned isolated root pytest strictly targeting /tests."""
    has_noconftest = False
    has_tests_rootdir = False
    has_tests_target = False
    has_non_tests_target = False

    i = 0
    while i < len(pytest_args):
        arg = pytest_args[i]
        if "/workspace" in arg:
            return False
        if arg == "--noconftest":
            has_noconftest = True
            i += 1
            continue
        if arg.startswith("--rootdir="):
            rd = arg.split("=", 1)[1]
            if rd == "/tests" or rd.startswith("/tests/"):
                has_tests_rootdir = True
            else:
                return False
            i += 1
            continue
        if arg == "--rootdir" and i + 1 < len(pytest_args):
            rd = pytest_args[i + 1]
            if rd == "/tests" or rd.startswith("/tests/"):
                has_tests_rootdir = True
            else:
                return False
            i += 2
            continue
        if arg in PYTEST_VALUE_FLAGS:
            if i + 1 < len(pytest_args) and "/workspace" in pytest_args[i + 1]:
                return False
            i += 2
            continue
        if arg.startswith("-"):
            i += 1
            continue
        if arg == "/tests" or arg.startswith("/tests/"):
            has_tests_target = True
        else:
            has_non_tests_target = True
        i += 1

    isolated = python_isolated or env_vars.get("PYTEST_DISABLE_PLUGIN_AUTOLOAD") == "1"
    return isolated and has_noconftest and has_tests_rootdir and has_tests_target and not has_non_tests_target


def _classify_direct_root_candidate_exec(
    cmd_tokens: list[str],
    env_vars: dict[str, str],
    literal_vars: dict[str, str],
    lines: list[str],
    start_line: int,
) -> str | None:
    """Return offending command summary if cmd_tokens executes candidate code as root, else None."""
    if not cmd_tokens:
        return None
    head = cmd_tokens[0]
    m_var = SHELL_VAR_REF_RE.match(head)
    if m_var is not None and m_var.group(1) in literal_vars:
        expanded = _tokenize_shell_line(literal_vars[m_var.group(1)])
        if expanded:
            cmd_tokens = expanded + cmd_tokens[1:]
            head = cmd_tokens[0]

    exe = PurePosixPath(head).name
    args = cmd_tokens[1:]

    # 1. Direct pytest / py.test
    if exe in {"pytest", "py.test"}:
        if _is_sanctioned_isolated_tests_pytest(args, python_isolated=False, env_vars=env_vars):
            return None
        if _has_allow_root_pytest_pragma(lines, start_line):
            return None
        return exe

    # 2. python -m pytest / -mpytest / -m unittest / python /workspace/...
    if PYTHON_BIN_RE.fullmatch(exe):
        python_isolated = False
        idx = 0
        while idx < len(args):
            a = args[idx]
            if a == "-I":
                python_isolated = True
                idx += 1
                continue
            if a in {"-m", "-c"}:
                if a == "-m" and idx + 1 < len(args):
                    mod = args[idx + 1]
                    rest = args[idx + 2 :]
                    if mod == "pytest":
                        if _is_sanctioned_isolated_tests_pytest(
                            rest, python_isolated=python_isolated, env_vars=env_vars
                        ):
                            return None
                        if _has_allow_root_pytest_pragma(lines, start_line):
                            return None
                        return f"{exe} -m pytest"
                    if mod == "unittest":
                        return f"{exe} -m unittest"
                break
            if a.startswith("-m") and len(a) > 2:
                mod = a[2:]
                rest = args[idx + 1 :]
                if mod == "pytest":
                    if _is_sanctioned_isolated_tests_pytest(
                        rest, python_isolated=python_isolated, env_vars=env_vars
                    ):
                        return None
                    if _has_allow_root_pytest_pragma(lines, start_line):
                        return None
                    return f"{exe} -mpytest"
                if mod == "unittest":
                    return f"{exe} -munittest"
                break
            if a.startswith("-"):
                if "I" in a[1:] and not a.startswith("--"):
                    python_isolated = True
                idx += 1
                continue
            # Direct script execution of candidate code under /workspace/
            if a.startswith("/workspace/"):
                return f"{exe} {a}"
            break
        return None

    # 3. Direct shell execution of candidate script under /workspace/
    if exe in SHELL_BIN_SET:
        for a in args:
            if a == "-c":
                break
            if a.startswith("-"):
                continue
            if a.startswith("/workspace/"):
                return f"{exe} {a}"
            break
        return None

    # 4. cargo build / test / run / bench
    if exe == "cargo":
        for a in args:
            if a.startswith("+") or a.startswith("-"):
                continue
            if a in CARGO_EXEC_SUBCMDS:
                return f"cargo {a}"
            break
        return None

    # 5. vitest / npm test / pnpm test / yarn test
    if exe == "vitest":
        return "vitest"
    if exe in {"npx", "pnpm", "yarn", "npm"}:
        pos = [a for a in args if not a.startswith("-")]
        if pos:
            if pos[0] == "vitest" or (pos[0] == "exec" and len(pos) >= 2 and pos[1] == "vitest"):
                return f"{exe} vitest"
            if exe in {"npm", "pnpm", "yarn"} and pos[0] == "test":
                return f"{exe} test"
        return None

    # 6. vllm serve
    if exe == "vllm" and args and args[0] == "serve":
        return "vllm serve"

    # 7. go test
    if exe == "go" and args and args[0] == "test":
        return "go test"

    return None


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
        literal_vars: dict[str, str] = {}

        def _audit_subcmd(sub_tokens: list[str], start_line: int) -> None:
            env_vars: dict[str, str] = {}
            dropped, remaining, nested_cmds = _unwrap_priv_and_wrappers(
                sub_tokens, priv_drop_vars, env_vars
            )
            for nested in nested_cmds:
                for nested_sub in _split_shell_subcommands(_tokenize_shell_line(nested)):
                    _audit_subcmd(nested_sub, start_line)
            if dropped or not remaining:
                return
            offender = _classify_direct_root_candidate_exec(
                remaining, env_vars, literal_vars, lines, start_line
            )
            if offender is not None:
                findings.append(
                    Finding(
                        severity="error" if strict_new_task else "warning",
                        rule="direct-root-candidate-exec",
                        path=rel_path,
                        line=start_line,
                        message=(
                            "tests/test.sh invokes candidate test/build/serving tool "
                            f"({offender!r}) directly as root while [verifier].user is root; "
                            "drop privileges via non-root setpriv/runuser/su/sudo -u before "
                            "executing candidate code (or use isolated `--rootdir=/tests --noconftest` "
                            "/ `# aib-allow-root-pytest: <reason>` for trusted /tests harnesses)"
                        ),
                    )
                )

        for start_line, cmd_line in _iter_shell_logical_commands(text):
            m_assign = SHELL_VAR_ASSIGN_RE.match(cmd_line)
            if m_assign is not None and not re.search(r"[;&|]", m_assign.group(2)):
                var_name = m_assign.group(1)
                rhs = m_assign.group(2).strip()
                if _is_nonroot_priv_drop_definition(rhs):
                    priv_drop_vars.add(var_name)
                else:
                    unquoted = rhs.strip('"').strip("'")
                    literal_vars[var_name] = unquoted
                continue
            for sub_tokens in _split_shell_subcommands(_tokenize_shell_line(cmd_line)):
                if not sub_tokens:
                    continue
                if len(sub_tokens) == 1:
                    m_inline = ENV_ASSIGN_TOKEN_RE.match(sub_tokens[0])
                    if m_inline is not None:
                        var_name, rhs = m_inline.group(1), m_inline.group(2)
                        if _is_nonroot_priv_drop_definition(rhs):
                            priv_drop_vars.add(var_name)
                        else:
                            literal_vars[var_name] = rhs
                        continue
                _audit_subcmd(sub_tokens, start_line)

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
