"""Publish the verifier reward in the shared Harbor container."""

import argparse
import os
from pathlib import Path
import tempfile


def initialize(directory):
    # Harbor gives the agent access to this directory before verification.
    directory.mkdir(exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchown(fd, 0, 0)
        os.fchmod(fd, 0o755)
    finally:
        os.close(fd)

    reset_reward(directory)


def reset_reward(directory):
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        scratch = Path(scratch)
        # Move any prior entries aside, including directories and dangling
        # symlinks. Harbor gives reward.json priority over reward.txt.
        for name in ("reward.json", "reward.txt"):
            try:
                (directory / name).replace(scratch / name)
            except FileNotFoundError:
                pass
        publish(directory, 0)


def publish(directory, value):
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        reward = Path(scratch) / "reward.txt"
        reward.write_text(f"{value}\n", encoding="ascii")
        reward.chmod(0o644)
        reward.replace(directory / reward.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=("initialize", "succeed"))
    args = parser.parse_args()
    if args.action == "initialize":
        initialize(args.directory)
    else:
        publish(args.directory, 1)
