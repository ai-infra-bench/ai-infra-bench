#!/usr/bin/env python3
"""Container and runtime sandbox hermeticity probes (G2-01, G2-02, G2-03).

Modular helper invocable standalone or from `task_ci.py image-check`:
  - G2-01: Inspects `docker history --no-trunc` for leaked fetch/post-cutoff refs,
           and generates/runs an in-container whole-image `.git` provenance probe
           checking zero `FETCH_HEAD`/`ORIG_HEAD`/submodule refs and
           `max(git log --all --format=%ct) <= dependency_cutoff`.
  - G2-02: Generates/runs a `--user <agent.user>` probe verifying `env -i` writability
           of `workdir` and `$HOME`, zero agent-writable or world-writable files under
           `/usr` and `/opt` outside `workdir`, and absence of `/tests`, `/solution`, `/validation`.
  - G2-03: Generates/runs a `--network=none` preflight probe asserting `getent hosts example.com`
           fails AND `socket.connect(("1.1.1.1", 443))` raises `ENETUNREACH` while
           loopback `127.0.0.1` succeeds.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any, Sequence

DEFAULT_HISTORY_FORBIDDEN_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "LEAKED_GIT_FETCH_REF",
        re.compile(r"\bgit\s+(?:fetch|pull)\b[^\n]*(?:refs/pull/|pull/\d+/|FETCH_HEAD)", re.IGNORECASE),
    ),
    (
        "LEAKED_VERIFIER_OR_SOLUTION_PATH",
        re.compile(r"(?:^|[\s'\"=/])(?:/tests|/solution|/validation)(?:$|[\s'\"/])"),
    ),
    (
        "LEAKED_POST_CUTOFF_PR_URL",
        re.compile(
            r"https?://(?:github\.com/[^/\s]+/[^/\s]+/pull/\d+"
            r"|api\.github\.com/repos/[^/\s]+/[^/\s]+/pulls/\d+"
            r"|patch-diff\.githubusercontent\.com/[^\s'\"]+)",
            re.IGNORECASE,
        ),
    ),
)

FORBIDDEN_WORKDIR_PATHS = frozenset({
    "/",
    "/usr",
    "/opt",
    "/bin",
    "/sbin",
    "/lib",
    "/lib64",
    "/etc",
    "/var",
})


def validate_workdir(workdir: str) -> str:
    """Validate that container workdir is a clean absolute path that cannot neutralize /usr or /opt scans."""
    if not isinstance(workdir, str) or not workdir.strip():
        raise ValueError("workdir must be a non-empty absolute POSIX path")
    if "\x00" in workdir or "\n" in workdir or "\r" in workdir:
        raise ValueError(f"workdir contains illegal control characters: {workdir!r}")
    if not workdir.startswith("/"):
        raise ValueError(f"workdir must be an absolute path, got {workdir!r}")
    normalized = "/" + "/".join(part for part in workdir.split("/") if part and part != ".")
    if any(part == ".." for part in workdir.split("/")):
        raise ValueError(f"workdir must not contain '..' segments: {workdir!r}")
    if normalized in FORBIDDEN_WORKDIR_PATHS:
        raise ValueError(
            f"workdir {workdir!r} is too broad and would disable /usr or /opt permission checks"
        )
    return normalized


def parse_cutoff_epoch(value: str | int | None) -> int | None:
    """Convert an ISO-8601 timestamp or integer epoch into UTC unix seconds."""
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    raw = str(value).strip()
    if not raw:
        return None
    if raw.isdigit():
        return int(raw)
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return int(dt.astimezone(timezone.utc).timestamp())


def audit_docker_history(
    history_lines: Sequence[str],
    *,
    forbidden_shas: Sequence[str] = (),
    extra_forbidden_patterns: Sequence[str] = (),
) -> list[dict[str, Any]]:
    """Audit `docker history --no-trunc` layer commands for leaked refs or paths (G2-01)."""
    findings: list[dict[str, Any]] = []
    compiled_extra = [re.compile(pat) for pat in extra_forbidden_patterns]
    normalized_shas = [s.strip().lower() for s in forbidden_shas if s and s.strip()]

    for layer_idx, raw_cmd in enumerate(history_lines, start=1):
        cmd = raw_cmd.strip()
        if not cmd:
            continue
        for code, pattern in DEFAULT_HISTORY_FORBIDDEN_PATTERNS:
            if pattern.search(cmd):
                findings.append(
                    {
                        "gate": "G2-01",
                        "layer": layer_idx,
                        "code": code,
                        "message": f"layer {layer_idx} command matched forbidden pattern {code}",
                        "snippet": cmd[:200],
                    }
                )
        lowered = cmd.lower()
        for sha in normalized_shas:
            if sha in lowered:
                findings.append(
                    {
                        "gate": "G2-01",
                        "layer": layer_idx,
                        "code": "LEAKED_FORBIDDEN_COMMIT_SHA",
                        "message": f"layer {layer_idx} contains forbidden post-cutoff SHA {sha}",
                        "snippet": cmd[:200],
                    }
                )
        for pat in compiled_extra:
            if pat.search(cmd):
                findings.append(
                    {
                        "gate": "G2-01",
                        "layer": layer_idx,
                        "code": "LEAKED_CUSTOM_PATTERN",
                        "message": f"layer {layer_idx} matched custom forbidden pattern {pat.pattern!r}",
                        "snippet": cmd[:200],
                    }
                )
    return findings


def build_git_provenance_probe_script(
    workdir: str,
    expected_head: str,
    *,
    dependency_cutoff_epoch: int | None = None,
) -> str:
    """Build in-container bash probe for whole-image `.git` hygiene and cutoff enforcement (G2-01)."""
    clean_workdir = validate_workdir(workdir)
    q_workdir = shlex.quote(clean_workdir)
    q_head = shlex.quote(str(expected_head))
    cutoff_check = ""
    if dependency_cutoff_epoch is not None:
        cutoff_check = f"""
  all_ts="$(git -c safe.directory="$repo_dir" -C "$repo_dir" log --all --format=%ct)"
  max_ts="$(printf '%s\\n' "$all_ts" | sort -n | tail -n 1)"
  if [ -n "$max_ts" ] && [ "$max_ts" -gt {int(dependency_cutoff_epoch)} ]; then
    printf 'G2-01 FAIL: %s contains commit timestamp %s > cutoff {int(dependency_cutoff_epoch)}\\n' "$repo_dir" "$max_ts" >&2
    exit 1
  fi
"""

    return f"""set -euo pipefail
for forbidden in /tests /solution /validation; do
  if [ -e "$forbidden" ]; then
    printf 'G2-01 FAIL: forbidden path exists in image: %s\\n' "$forbidden" >&2
    exit 1
  fi
done

found_any=0
while IFS= read -r -d '' git_entry; do
  found_any=1
  repo_dir="$(dirname "$git_entry")"
  git_dir="$git_entry"
  if [ -f "$git_entry" ]; then
    printf 'G2-01 FAIL: unexpected gitdir pointer/submodule file at %s\\n' "$git_entry" >&2
    exit 1
  fi
  for leak in FETCH_HEAD ORIG_HEAD logs modules; do
    if [ -e "$git_dir/$leak" ]; then
      printf 'G2-01 FAIL: leaked git artifact %s/%s\\n' "$git_dir" "$leak" >&2
      exit 1
    fi
  done
  remotes_out="$(git -c safe.directory="$repo_dir" -C "$repo_dir" remote)"
  if [ -n "$remotes_out" ]; then
    printf 'G2-01 FAIL: retained git remote in %s\\n' "$repo_dir" >&2
    exit 1
  fi
  fsck_out="$(git -c safe.directory="$repo_dir" -C "$repo_dir" fsck --full --no-reflogs --unreachable --no-progress)"
  if [ -n "$fsck_out" ]; then
    printf 'G2-01 FAIL: unreachable git objects found in %s\\n' "$repo_dir" >&2
    exit 1
  fi
{cutoff_check}done < <(find / \\( -path /proc -o -path /sys -o -path /dev \\) -prune -o -name .git -prune -print0 2>/dev/null)

if [ "$found_any" -eq 0 ]; then
  printf 'G2-01 FAIL: no .git repository found in image\\n' >&2
  exit 1
fi

cd {q_workdir}
git_safe() {{ command git -c safe.directory={q_workdir} "$@"; }}
actual_head="$(git_safe rev-parse HEAD)"
test "$actual_head" = {q_head}
extra_revs="$(git_safe rev-list --all --not {q_head})"
test -z "$extra_revs"
dirty_status="$(git_safe status --porcelain)"
test -z "$dirty_status"
"""


def build_nonroot_permission_probe_script(
    workdir: str,
    agent_user: str,
    *,
    home_dir: str | None = None,
) -> str:
    """Build `--user <agent.user>` probe checking env -i writability & /usr /opt isolation (G2-02)."""
    clean_workdir = validate_workdir(workdir)
    q_workdir = shlex.quote(clean_workdir)
    q_workdir_glob = shlex.quote(clean_workdir + "/*")
    q_user = shlex.quote(agent_user)
    home_expr = shlex.quote(home_dir) if home_dir else '"${HOME:-$(getent passwd "$(id -u)" | cut -d: -f6)}"'
    return f"""set -euo pipefail
agent_user={q_user}
uid="$(id -u)"
if [ "$uid" -eq 0 ]; then
  printf 'G2-02 FAIL: agent user %s resolved to UID 0 (root)\\n' "$agent_user" >&2
  exit 1
fi

for forbidden in /tests /solution /validation; do
  if [ -e "$forbidden" ]; then
    printf 'G2-02 FAIL: forbidden path present in image: %s\\n' "$forbidden" >&2
    exit 1
  fi
done

resolved_home={home_expr}
if [ -z "$resolved_home" ] || [ ! -d "$resolved_home" ]; then
  printf 'G2-02 FAIL: agent HOME directory missing: %s\\n' "$resolved_home" >&2
  exit 1
fi

env -i HOME="$resolved_home" PATH="/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" sh -ec '
  probe_w="$1/.g2_02_write_probe_$$"
  : > "$probe_w" && rm -f "$probe_w"
  probe_h="$2/.g2_02_write_probe_$$"
  : > "$probe_h" && rm -f "$probe_h"
' probe {q_workdir} "$resolved_home"

writable_sys="$(find /usr /opt \\( -path {q_workdir} -o -path {q_workdir_glob} \\) -prune -o \\( -user "$uid" -o -perm -0002 \\) ! -type l -print 2>/dev/null | head -n 20 || true)"
if [ -n "$writable_sys" ]; then
  printf 'G2-02 FAIL: agent-writable or world-writable paths found under /usr or /opt:\\n%s\\n' "$writable_sys" >&2
  exit 1
fi
"""


def build_network_isolation_probe_script() -> str:
    """Build `--network=none` preflight probe asserting DNS fail, ENETUNREACH, and loopback OK (G2-03)."""
    return """set -euo pipefail
if getent hosts example.com >/dev/null 2>&1; then
  echo "G2-03 FAIL: DNS resolution succeeded under --network=none" >&2
  exit 1
fi

python3 - <<'PY'
import errno
import socket
import sys
import threading

# 1. External TCP connect must fail with ENETUNREACH under --network=none
sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
sock.settimeout(2.0)
try:
    sock.connect(("1.1.1.1", 443))
except OSError as exc:
    if exc.errno != errno.ENETUNREACH:
        print(
            f"G2-03 FAIL: expected ENETUNREACH ({errno.ENETUNREACH}) connecting to 1.1.1.1:443, "
            f"got errno={exc.errno} ({exc})",
            file=sys.stderr,
        )
        sys.exit(1)
else:
    print("G2-03 FAIL: TCP connect to 1.1.1.1:443 unexpectedly succeeded", file=sys.stderr)
    sys.exit(1)
finally:
    sock.close()

# 2. Loopback 127.0.0.1 must remain functional for local server tasks
srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
srv.bind(("127.0.0.1", 0))
port = srv.getsockname()[1]
srv.listen(1)
received = []

def _serve():
    conn, _ = srv.accept()
    with conn:
        received.append(conn.recv(16))
        conn.sendall(b"pong")

t = threading.Thread(target=_serve, daemon=True)
t.start()
with socket.create_connection(("127.0.0.1", port), timeout=2.0) as cli:
    cli.sendall(b"ping")
    reply = cli.recv(16)
t.join(timeout=2.0)
srv.close()
if received != [b"ping"] or reply != b"pong":
    print(f"G2-03 FAIL: loopback roundtrip failed: received={received!r} reply={reply!r}", file=sys.stderr)
    sys.exit(1)
PY
"""


def run_sandbox_hermeticity_audit(
    *,
    image: str,
    workdir: str,
    expected_head: str,
    agent_user: str,
    dependency_cutoff: str | int | None = None,
    home_dir: str | None = None,
    network_mode: str = "no-network",
    forbidden_shas: Sequence[str] = (),
    run_fn: Any = subprocess.run,
) -> dict[str, Any]:
    """Execute G2-01, G2-02, and G2-03 checks against a built Docker image."""
    cutoff_epoch = parse_cutoff_epoch(dependency_cutoff)
    errors: list[str] = []

    # G2-01a: docker history --no-trunc audit
    hist_proc = run_fn(
        ["docker", "history", "--no-trunc", "--format", "{{.CreatedBy}}", image],
        check=True,
        capture_output=True,
        text=True,
    )
    history_findings = audit_docker_history(
        hist_proc.stdout.splitlines(),
        forbidden_shas=forbidden_shas,
    )
    for finding in history_findings:
        errors.append(f"{finding['code']}: {finding['message']}")

    # G2-01b: whole-image .git provenance probe (bash --noprofile --norc avoids image profile hooks)
    git_script = build_git_provenance_probe_script(
        workdir,
        expected_head,
        dependency_cutoff_epoch=cutoff_epoch,
    )
    git_proc = run_fn(
        ["docker", "run", "--rm", "--network=none", image, "bash", "--noprofile", "--norc", "-c", git_script],
        check=False,
        capture_output=True,
        text=True,
    )
    if git_proc.returncode != 0:
        errors.append(f"G2-01 git provenance probe failed: {(git_proc.stderr or git_proc.stdout).strip()}")

    # G2-02: non-root runtime permission probe
    perm_script = build_nonroot_permission_probe_script(
        workdir,
        agent_user,
        home_dir=home_dir,
    )
    perm_proc = run_fn(
        ["docker", "run", "--rm", "--network=none", "--user", agent_user, image, "bash", "--noprofile", "--norc", "-c", perm_script],
        check=False,
        capture_output=True,
        text=True,
    )
    if perm_proc.returncode != 0:
        errors.append(f"G2-02 non-root permission probe failed: {(perm_proc.stderr or perm_proc.stdout).strip()}")

    # G2-03: --network=none preflight probe
    net_checked = False
    if network_mode == "no-network":
        net_checked = True
        net_script = build_network_isolation_probe_script()
        net_proc = run_fn(
            ["docker", "run", "--rm", "--network=none", image, "bash", "--noprofile", "--norc", "-c", net_script],
            check=False,
            capture_output=True,
            text=True,
        )
        if net_proc.returncode != 0:
            errors.append(f"G2-03 network isolation probe failed: {(net_proc.stderr or net_proc.stdout).strip()}")

    return {
        "image": image,
        "workdir": workdir,
        "agent_user": agent_user,
        "dependency_cutoff_epoch": cutoff_epoch,
        "network_probe_ran": net_checked,
        "history_findings": history_findings,
        "errors": errors,
        "ok": not errors,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", default=None, help="Docker image tag or ID to audit")
    parser.add_argument("--workdir", required=True, help="Container workdir path")
    parser.add_argument("--expected-head", required=True, help="Expected git HEAD commit SHA")
    parser.add_argument("--agent-user", required=True, help="Non-root container agent user")
    parser.add_argument("--home-dir", default=None, help="Optional explicit agent HOME directory")
    parser.add_argument("--dependency-cutoff", default=None, help="ISO-8601 UTC timestamp or unix epoch")
    parser.add_argument("--network-mode", default="no-network", help="Task network mode (default: no-network)")
    parser.add_argument("--forbidden-sha", action="append", default=[], help="Post-cutoff commit SHA forbidden in history")
    parser.add_argument(
        "--print-probes",
        action="store_true",
        help="Print generated G2-01/G2-02/G2-03 probe scripts as JSON without invoking Docker",
    )
    parser.add_argument("--json", action="store_true", help="Emit JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    cutoff_epoch = parse_cutoff_epoch(args.dependency_cutoff)

    if args.print_probes:
        payload = {
            "g2_01_git_probe": build_git_provenance_probe_script(
                args.workdir,
                args.expected_head,
                dependency_cutoff_epoch=cutoff_epoch,
            ),
            "g2_02_nonroot_probe": build_nonroot_permission_probe_script(
                args.workdir,
                args.agent_user,
                home_dir=args.home_dir,
            ),
            "g2_03_network_probe": build_network_isolation_probe_script(),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if not args.image:
        parser.error("--image is required unless --print-probes is set")

    try:
        report = run_sandbox_hermeticity_audit(
            image=args.image,
            workdir=args.workdir,
            expected_head=args.expected_head,
            agent_user=args.agent_user,
            dependency_cutoff=cutoff_epoch,
            home_dir=args.home_dir,
            network_mode=args.network_mode,
            forbidden_shas=args.forbidden_sha,
        )
    except (subprocess.SubprocessError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    elif report["errors"]:
        for err in report["errors"]:
            print(f"FAIL: {err}", file=sys.stderr)
    else:
        print(f"OK: sandbox hermeticity verified for {args.image}")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
