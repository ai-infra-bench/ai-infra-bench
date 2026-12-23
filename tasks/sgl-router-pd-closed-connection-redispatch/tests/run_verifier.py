#!/usr/bin/env python3
"""Isolated root-supervised Rust verifier for sgl-router-pd-closed-connection-redispatch."""

from __future__ import annotations

import json
import os
import pathlib
import pwd
import re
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
BASE = pathlib.Path("/opt/sgl-router-baseline")
PREWARMED_TARGET = pathlib.Path("/opt/sgl-router-target")
WORK_SRC = pathlib.Path("/workspace/sglang/sgl-router/src")
TESTS = pathlib.Path("/tests")
IDENTITY = pwd.getpwnam("agent")

EXPECTED_CASES = (
    "plain_http1_closed_is_resent_once_and_hang_times_out",
    "plain_http1_streaming_closed_is_resent_once",
    "pd_decode_closed_once_redispatches_fresh_pair",
    "pd_decode_reset_once_redispatches_fresh_pair",
    "pd_decode_streaming_closed_once_redispatches_fresh_pair",
    "pd_prefill_closed_once_redispatches_fresh_pair",
    "pd_decode_closed_twice_escalates_and_retries_other_decode",
    "pd_decode_closed_twice_1p1d_returns_502_and_trips_breaker",
    "pd_caller_rid_closed_skips_redispatch_and_avoids_pair",
    "pd_caller_rid_closed_1p2d_returns_502_no_abort",
    "h2c_plain_and_pd_closed_are_ordinary_failures",
    "pd_generate_stream_post_2xx_boundary",
    "prometheus_counter_format_and_labels",
)

SUMMARY_RE = re.compile(
    r"^test result: ok\. (\d+) passed; 0 failed; 0 ignored; 0 measured; 0 filtered out",
    re.MULTILINE,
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
    scratch = pathlib.Path(tempfile.mkdtemp(prefix="sgl-verifier-", dir="/tmp"))
    private = pathlib.Path(tempfile.mkdtemp(prefix="sgl-private-", dir="/tmp"))
    scratch.chmod(0o755)
    private.chmod(0o700)
    nonce = secrets.token_hex(16)
    try:
        ws = scratch / "sglang"
        shutil.copytree(BASE, ws, symlinks=False)

        # Snapshot only candidate sgl-router/src/ using O_NOFOLLOW into the
        # protected baseline workspace so Cargo.toml, Cargo.lock, tests/, and
        # path dependencies cannot be tampered with.
        dst_src = ws / "sgl-router" / "src"
        if dst_src.exists():
            shutil.rmtree(dst_src)
        copy_tree_nofollow(WORK_SRC, dst_src, ignore_names=(), strict=True)

        # Inject the standalone representation-agnostic verifier test binary.
        dst_test = ws / "sgl-router" / "tests" / "pd_closed_connection_verifier.rs"
        shutil.copyfile(TESTS / "pd_closed_connection_verifier.rs", dst_test)
        dst_test.chmod(0o644)
        subprocess.run(["chmod", "-R", "a+rX", str(ws)], check=True)

        target_dir = scratch / "target"
        subprocess.run(
            ["cp", "-a", "--reflink=auto", str(PREWARMED_TARGET), str(target_dir)],
            check=True,
        )
        subprocess.run(
            ["chown", "-R", f"{IDENTITY.pw_uid}:{IDENTITY.pw_gid}", str(target_dir)],
            check=True,
        )

        env = {
            "PATH": "/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            "HOME": "/tmp",
            "RUSTUP_HOME": "/usr/local/rustup",
            "CARGO_HOME": "/opt/cargo",
            "CARGO_TARGET_DIR": str(target_dir),
            "CARGO_PROFILE_DEV_DEBUG": "0",
            "CARGO_PROFILE_TEST_DEBUG": "0",
            "CARGO_INCREMENTAL": "0",
            "SGL_VERIFIER_NONCE": nonce,
        }

        hidden_log = private / "hidden.log"
        rc_hidden = run_unprivileged(
            [
                "cargo",
                "test",
                "--locked",
                "--offline",
                "--test",
                "pd_closed_connection_verifier",
                "--",
                "--nocapture",
                "--test-threads=1",
            ],
            cwd=ws / "sgl-router",
            log_path=hidden_log,
            env=env,
            timeout=900,
        )

        hidden_text = hidden_log.read_text(encoding="utf-8", errors="replace")
        sanitized_text = hidden_text.replace(nonce, "<NONCE>")
        hidden_log.write_text(sanitized_text, encoding="utf-8")

        observed_nonce = {
            line.split(f"VERIFIER_PASS:{nonce}:", 1)[1].strip()
            for line in hidden_text.splitlines()
            if f"VERIFIER_PASS:{nonce}:" in line
        }
        observed_ok = {
            match.group(1)
            for match in re.finditer(
                rf"^test (\S+) \.\.\. (?:VERIFIER_PASS:{re.escape(nonce)}:\1\s+)?ok$",
                hidden_text,
                re.MULTILINE,
            )
        }
        summary_match = SUMMARY_RE.search(hidden_text)
        summary_ok = summary_match is not None and int(summary_match.group(1)) == len(EXPECTED_CASES)

        missing_nonce = [case for case in EXPECTED_CASES if case not in observed_nonce]
        missing_ok = [case for case in EXPECTED_CASES if case not in observed_ok]

        outcome["hidden_rc"] = rc_hidden
        outcome["passed"] = len(EXPECTED_CASES) - len(missing_nonce)
        outcome["total"] = len(EXPECTED_CASES)
        outcome["summary_ok"] = summary_ok
        if missing_nonce:
            outcome["missing_cases"] = missing_nonce
        if missing_ok:
            outcome["missing_ok"] = missing_ok

        if rc_hidden != 0 or missing_nonce or missing_ok or not summary_ok:
            outcome["status"] = "hidden_tests_failed"
            outcome["hidden_tail"] = "\n".join(sanitized_text.splitlines()[-40:])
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
