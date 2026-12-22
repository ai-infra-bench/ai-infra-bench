#!/usr/bin/env python3
"""Isolated root-supervised Rust verifier for mooncake-store-rs-resident-route-metadata."""

from __future__ import annotations

import json
import os
import pathlib
import pwd
import secrets
import shutil
import signal
import stat
import subprocess
import tempfile

from verifier_lib import (
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
    write_reward_atomic,
)

LOG = pathlib.Path("/logs/verifier")
BASE = pathlib.Path("/opt/mooncake-baseline/mooncake-store-rs")
PREWARMED_TARGET = pathlib.Path("/opt/mooncake-target")
WORK = pathlib.Path("/workspace/mooncake/mooncake-store-rs")
TESTS = pathlib.Path("/tests")
IDENTITY = pwd.getpwnam("agent")

CANDIDATE_CRATES = (
    "mooncake-store-authority",
    "mooncake-store-route",
)

HIDDEN_BEHAVIOR_TESTS = {
    "mooncake-store-authority": TESTS / "authority_verifier.rs",
    "mooncake-store-route": TESTS / "route_verifier.rs",
}

SCALE_TEST_SRC = TESTS / "scale_verifier.rs"

EXPECTED_BEHAVIOR_CASES = (
    "authority::case_readable_owners_multi_epoch_semantics",
    "authority::case_hot_exact_epoch_vs_cold_successor_epoch",
    "authority::case_owned_value_isolation_and_identity_overrides",
    "authority::case_gauge_snapshot_write_path_and_zero_cleanup",
    "authority::case_allocation_refs_shared_start_conflict_and_shrink",
    "authority::case_scope_and_reuse_candidates_exact_matching",
    "authority::case_owner_page_order_and_monotonic_epoch_across_reuse",
    "authority::case_suspect_fifo_delete_marker_and_protection",
    "route::case_route_directory_readable_filter_and_concurrency",
)

EXPECTED_SCALE_CASES = (
    "scale::case_resident_rss_1_replica_50k",
    "scale::case_resident_rss_3_replicas_50k",
)


def publish(reward: int) -> None:
    write_reward_atomic(LOG / "reward.txt", reward, also_write_json=True)


def publish_log(name: str, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=LOG, delete=False) as stream:
        stream.write(content)
        os.fchmod(stream.fileno(), 0o644)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, LOG / name)


def initialize_logs() -> None:
    LOG.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOG, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in ("reward.json", "reward.txt"):
            try:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode):
                os.rename(
                    name,
                    ".old-" + os.urandom(16).hex(),
                    src_dir_fd=fd,
                    dst_dir_fd=fd,
                )
    finally:
        os.close(fd)
    sanitize_verifier_log_dir(LOG)
    publish(0)
    terminate_agent_processes(IDENTITY.pw_uid)
    for path in LOG.iterdir():
        if path.name in ("reward.txt", "reward.json", "test-stdout.txt"):
            continue
        if stat.S_ISDIR(path.lstat().st_mode):
            shutil.rmtree(path)
        else:
            path.unlink()


def drop_privileges() -> None:
    os.setgroups([])
    os.setgid(IDENTITY.pw_gid)
    os.setuid(IDENTITY.pw_uid)


def run_unprivileged(
    command: list[str],
    *,
    cwd: pathlib.Path,
    log_path: pathlib.Path,
    env: dict[str, str],
    timeout: int,
) -> int:
    with log_path.open("wb") as stream:
        child = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=env,
            preexec_fn=drop_privileges,
            start_new_session=True,
        )
        try:
            return child.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
            return 124
        finally:
            terminate_agent_processes(IDENTITY.pw_uid)


def extract_nonce_lines(text: str, prefix: str, nonce: str) -> list[str]:
    marker = f"{prefix}:{nonce}:"
    return [
        line.split(marker, 1)[1].strip()
        for line in text.splitlines()
        if marker in line
    ]


def main() -> None:
    initialize_logs()
    total_cases = len(EXPECTED_BEHAVIOR_CASES) + len(EXPECTED_SCALE_CASES)
    outcome: dict[str, object] = {
        "reward": 0,
        "status": "incomplete",
        "total": total_cases,
        "passed": 0,
    }
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="mooncake-verifier-", dir="/tmp"))
    private = pathlib.Path(tempfile.mkdtemp(prefix="mooncake-private-", dir="/tmp"))
    scratch.chmod(0o755)
    private.chmod(0o700)
    try:
        ws = scratch / "mooncake-store-rs"
        shutil.copytree(BASE, ws, symlinks=False)

        # Snapshot only candidate Rust src/ trees using O_NOFOLLOW into the
        # protected baseline workspace so mooncake-store-core, Cargo.toml,
        # Cargo.lock, and build.rs cannot be tampered with.
        for crate in CANDIDATE_CRATES:
            cand_src = WORK / "crates" / crate / "src"
            dst_src = ws / "crates" / crate / "src"
            if dst_src.exists():
                shutil.rmtree(dst_src)
            copy_tree_nofollow(cand_src, dst_src, ignore_names=(), strict=True)

        # Inject trusted hidden integration tests after snapshotting candidate code.
        for crate, test_src in HIDDEN_BEHAVIOR_TESTS.items():
            tests_dir = ws / "crates" / crate / "tests"
            tests_dir.mkdir(parents=True, exist_ok=True)
            dst_test = tests_dir / "verifier_resident_route.rs"
            shutil.copyfile(test_src, dst_test)
            dst_test.chmod(0o644)

        auth_tests_dir = ws / "crates" / "mooncake-store-authority" / "tests"
        auth_tests_dir.mkdir(parents=True, exist_ok=True)
        scale_dst = auth_tests_dir / "verifier_scale.rs"
        shutil.copyfile(SCALE_TEST_SRC, scale_dst)
        scale_dst.chmod(0o644)

        subprocess.run(["chmod", "-R", "a+rX", str(ws)], check=True)

        # Seed writable target directory from pre-warmed image artifacts.
        target_dir = scratch / "target"
        subprocess.run(
            ["cp", "-a", "--reflink=auto", str(PREWARMED_TARGET), str(target_dir)],
            check=True,
        )
        subprocess.run(
            ["chown", "-R", f"{IDENTITY.pw_uid}:{IDENTITY.pw_gid}", str(target_dir)],
            check=True,
        )

        nonce = secrets.token_hex(16)
        base_env = {
            "PATH": "/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/tmp",
            "CARGO_HOME": "/opt/cargo",
            "RUSTUP_HOME": "/usr/local/rustup",
            "CARGO_TARGET_DIR": str(target_dir),
            "MOONCAKE_SKIP_NATIVE_BUILD": "1",
            "CARGO_PROFILE_DEV_DEBUG": "0",
            "CARGO_PROFILE_TEST_DEBUG": "0",
            "CARGO_INCREMENTAL": "0",
            "VERIFIER_NONCE": nonce,
        }

        # 1. Hidden behavioral integration tests.
        hidden_log = private / "hidden.log"
        rc_hidden = run_unprivileged(
            [
                "cargo",
                "test",
                "--locked",
                "--offline",
                "-p",
                "mooncake-store-authority",
                "-p",
                "mooncake-store-route",
                "--test",
                "verifier_resident_route",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            cwd=ws,
            log_path=hidden_log,
            env=base_env,
            timeout=900,
        )
        hidden_text = hidden_log.read_text(encoding="utf-8", errors="replace")
        seen_behavior = set(extract_nonce_lines(hidden_text, "VERIFIER_PASS", nonce))
        missing_behavior = [c for c in EXPECTED_BEHAVIOR_CASES if c not in seen_behavior]
        outcome["hidden_rc"] = rc_hidden
        outcome["passed"] = len(EXPECTED_BEHAVIOR_CASES) - len(missing_behavior)
        if missing_behavior:
            outcome["missing_behavior_cases"] = missing_behavior
        if rc_hidden != 0 or missing_behavior:
            outcome["status"] = "hidden_behavior_tests_failed"
            outcome["hidden_tail"] = "\n".join(
                hidden_text.replace(nonce, "<NONCE>").splitlines()[-40:]
            )
            return

        # 2. Isolated release-build scale / RSS / latency verifier.
        scale_log = private / "scale.log"
        rc_scale = run_unprivileged(
            [
                "cargo",
                "test",
                "--release",
                "--locked",
                "--offline",
                "-p",
                "mooncake-store-authority",
                "--test",
                "verifier_scale",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            cwd=ws,
            log_path=scale_log,
            env=base_env,
            timeout=900,
        )
        scale_text = scale_log.read_text(encoding="utf-8", errors="replace")
        seen_scale = set(extract_nonce_lines(scale_text, "VERIFIER_PASS", nonce))
        missing_scale = [c for c in EXPECTED_SCALE_CASES if c not in seen_scale]
        metrics: list[object] = []
        for raw in extract_nonce_lines(scale_text, "VERIFIER_METRIC", nonce):
            try:
                metrics.append(json.loads(raw))
            except json.JSONDecodeError:
                pass
        outcome["scale_rc"] = rc_scale
        outcome["scale_metrics"] = metrics
        outcome["passed"] = (
            len(EXPECTED_BEHAVIOR_CASES)
            + len(EXPECTED_SCALE_CASES)
            - len(missing_scale)
        )
        if missing_scale:
            outcome["missing_scale_cases"] = missing_scale
        if rc_scale != 0 or missing_scale:
            outcome["status"] = "scale_tests_failed"
            outcome["scale_tail"] = "\n".join(
                scale_text.replace(nonce, "<NONCE>").splitlines()[-40:]
            )
            return

        # 3. Existing authority + route unit suites to catch regressions.
        # Skip `suspect_accounting_charges_cold_primary_replica_and_reserved_capacity`:
        # at base_commit b326d2ce, suspect_route_bytes rounds `baseline` up to a
        # 64-byte boundary while adding 60_000 bytes (60_000 % 64 == 32), producing
        # delta=59_968 < 60_000 on both base and upstream PR #6483 (unrelated to #6483).
        reg_log = private / "regression.log"
        reg_env = {k: v for k, v in base_env.items() if k != "VERIFIER_NONCE"}
        rc_reg = run_unprivileged(
            [
                "cargo",
                "test",
                "--locked",
                "--offline",
                "-p",
                "mooncake-store-authority",
                "-p",
                "mooncake-store-route",
                "--lib",
                "--",
                "--test-threads=1",
                "--skip",
                "suspect_accounting_charges_cold_primary_replica_and_reserved_capacity",
            ],
            cwd=ws,
            log_path=reg_log,
            env=reg_env,
            timeout=600,
        )
        outcome["regression_rc"] = rc_reg
        if rc_reg != 0:
            reg_text = reg_log.read_text(encoding="utf-8", errors="replace")
            outcome["status"] = "regression_tests_failed"
            outcome["regression_tail"] = "\n".join(reg_text.splitlines()[-40:])
            return

        outcome["reward"] = 1
        outcome["status"] = "passed"
    except Exception as exc:
        outcome.update(reward=0, status="verification_error", error=str(exc))
    finally:
        try:
            terminate_agent_processes(IDENTITY.pw_uid)
            for source in private.iterdir():
                publish_log(source.name, source.read_bytes())
            shutil.rmtree(scratch, ignore_errors=True)
            shutil.rmtree(private, ignore_errors=True)
        except Exception as exc:
            outcome.update(reward=0, status="verification_error", error=str(exc))
        publish_log("result.json", (json.dumps(outcome, indent=2) + "\n").encode())
        publish(int(outcome["reward"]))
        print(json.dumps(outcome))


if __name__ == "__main__":
    main()
