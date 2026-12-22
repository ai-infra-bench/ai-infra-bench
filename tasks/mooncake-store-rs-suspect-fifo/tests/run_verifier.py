#!/usr/bin/env python3
"""Isolated root-supervised Rust verifier for mooncake-store-rs-suspect-fifo."""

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
    "mooncake-store-client",
    "mooncake-store-core",
)

HIDDEN_TESTS = {
    "mooncake-store-authority": TESTS / "authority_verifier.rs",
    "mooncake-store-route": TESTS / "route_verifier.rs",
    "mooncake-store-client": TESTS / "client_verifier.rs",
}

EXPECTED_CASES = (
    "authority::case_stale_probe_retains_route_and_cas_conflict",
    "authority::case_bounded_fifo_evicts_oldest_with_delete_marker_and_non_renewing",
    "authority::case_eviction_rechecks_recovered_membership_and_updated_version",
    "authority::case_cold_backing_successor_epoch_and_hot_exact_epoch",
    "authority::case_nof_and_hard_pin_protected_under_pressure",
    "authority::case_oversized_single_route_evicted_immediately",
    "route::case_route_has_readable_replicas_cold_successor_and_unreadable",
    "route::case_route_directory_filter_recovery_and_concurrent_flips",
    "client::case_client_single_and_batch_stale_snapshot_recovery",
    "client::case_client_filter_disabled_preserves_create_conflict_and_explicit_delete",
)


def publish(reward: int) -> None:
    write_reward_atomic(LOG / "reward.txt", reward)


def publish_log(name: str, content: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=LOG, delete=False) as stream:
        stream.write(content)
        os.fchmod(stream.fileno(), 0o644)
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


def main() -> None:
    initialize_logs()
    outcome: dict[str, object] = {"reward": 0, "status": "incomplete"}
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="mooncake-verifier-", dir="/tmp"))
    private = pathlib.Path(tempfile.mkdtemp(prefix="mooncake-private-", dir="/tmp"))
    scratch.chmod(0o755)
    private.chmod(0o700)
    try:
        ws = scratch / "mooncake-store-rs"
        shutil.copytree(BASE, ws, symlinks=False)

        # Snapshot only candidate Rust src/ trees using O_NOFOLLOW into the
        # protected baseline workspace so Cargo.toml, Cargo.lock, and build.rs
        # cannot be tampered with.
        for crate in CANDIDATE_CRATES:
            cand_src = WORK / "crates" / crate / "src"
            dst_src = ws / "crates" / crate / "src"
            if dst_src.exists():
                shutil.rmtree(dst_src)
            copy_tree_nofollow(cand_src, dst_src, ignore_names=(), strict=True)

        # Inject trusted hidden integration tests after snapshotting candidate code.
        for crate, test_src in HIDDEN_TESTS.items():
            tests_dir = ws / "crates" / crate / "tests"
            tests_dir.mkdir(parents=True, exist_ok=True)
            dst_test = tests_dir / "verifier_suspect_fifo.rs"
            shutil.copyfile(test_src, dst_test)
            dst_test.chmod(0o644)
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
                "-p",
                "mooncake-store-client",
                "--test",
                "verifier_suspect_fifo",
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
        observed = {
            line.split(f"VERIFIER_PASS:{nonce}:", 1)[1].strip()
            for line in hidden_text.splitlines()
            if f"VERIFIER_PASS:{nonce}:" in line
        }
        missing = [case for case in EXPECTED_CASES if case not in observed]
        outcome["hidden_rc"] = rc_hidden
        outcome["passed"] = len(EXPECTED_CASES) - len(missing)
        outcome["total"] = len(EXPECTED_CASES)
        if missing:
            outcome["missing_cases"] = missing

        if rc_hidden != 0 or missing:
            outcome["status"] = "hidden_tests_failed"
            tail_lines = hidden_text.replace(nonce, "<NONCE>").splitlines()[-35:]
            outcome["hidden_tail"] = "\n".join(tail_lines)
            return

        # Run existing authority + route unit suites to catch regressions.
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
            ],
            cwd=ws,
            log_path=reg_log,
            env=reg_env,
            timeout=600,
        )
        outcome["regression_rc"] = rc_reg
        if rc_reg != 0:
            outcome["status"] = "regression_tests_failed"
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
