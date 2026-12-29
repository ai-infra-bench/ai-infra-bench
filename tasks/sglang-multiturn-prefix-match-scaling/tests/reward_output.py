#!/usr/bin/env python3
"""Initialize and atomically publish Harbor's two reward files."""
import json
import os
import secrets
import stat
import sys

LOGS = "/logs"


def open_verifier_dir():
    logs_fd = os.open(LOGS, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fd = os.open("verifier", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=logs_fd)
        except FileNotFoundError:
            os.mkdir("verifier", 0o755, dir_fd=logs_fd)
            fd = os.open("verifier", os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW,
                         dir_fd=logs_fd)
    finally:
        os.close(logs_fd)
    os.fchown(fd, 0, 0)
    os.fchmod(fd, 0o755)
    return fd


def remove_entry(directory_fd, name):
    try:
        info = os.stat(name, dir_fd=directory_fd, follow_symlinks=False)
    except FileNotFoundError:
        return
    if stat.S_ISDIR(info.st_mode):
        # Do not traverse untrusted directory trees before settling rewards.
        os.rename(name, f'.discard-{secrets.token_hex(16)}',
                  src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    else:
        os.unlink(name, dir_fd=directory_fd)


def atomic_write(directory_fd, name, data):
    temporary = f".reward-{os.getpid()}-{secrets.token_hex(8)}"
    fd = os.open(temporary, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                 0o600, dir_fd=directory_fd)
    try:
        os.fchown(fd, 0, 0)
        with os.fdopen(fd, "wb", closefd=False) as stream:
            stream.write(data)
            stream.flush()
            os.fsync(fd)
        os.fchmod(fd, 0o644)
    finally:
        os.close(fd)
    try:
        os.replace(temporary, name, src_dir_fd=directory_fd, dst_dir_fd=directory_fd)
    except BaseException:
        try:
            os.unlink(temporary, dir_fd=directory_fd)
        except FileNotFoundError:
            pass
        raise


def publish(reward, *, initialize=False):
    directory_fd = open_verifier_dir()
    try:
        if initialize:
            # Clear stale worker outputs before the shell opens any log paths.
            for name in ("reward.txt", "reward.json", "junit.xml", "status.json",
                         "baseline-performance.json", "candidate-performance.json",
                         "baseline-performance.log", "candidate-performance.log",
                         "pytest.log", "integrity.log", "performance.log"):
                remove_entry(directory_fd, name)
        atomic_write(directory_fd, "reward.txt", f"{reward}\n".encode())
        atomic_write(directory_fd, "reward.json",
                     (json.dumps({"reward": reward}) + "\n").encode())
    finally:
        os.close(directory_fd)


def main():
    if len(sys.argv) < 2:
        raise SystemExit("usage: reward_output.py init|publish REWARD")
    action = sys.argv[1]
    if action == "init":
        publish(0, initialize=True)
    elif action == "publish" and len(sys.argv) == 3:
        reward = int(sys.argv[2])
        if reward not in (0, 1):
            raise SystemExit("reward must be 0 or 1")
        publish(reward)
    else:
        raise SystemExit("usage: reward_output.py init|publish REWARD")


if __name__ == "__main__":
    main()
