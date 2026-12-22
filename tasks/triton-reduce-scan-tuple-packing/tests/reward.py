"""Publish atomic dual reward.txt and reward.json in the Harbor verifier dir."""

import argparse
import json
import os
from pathlib import Path
import tempfile


def initialize(directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fchown(fd, 0, 0)
        os.fchmod(fd, 0o755)
    finally:
        os.close(fd)

    reset_reward(directory)


def reset_reward(directory: Path) -> None:
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        scratch_path = Path(scratch)
        for name in ("reward.json", "reward.txt"):
            try:
                (directory / name).replace(scratch_path / name)
            except FileNotFoundError:
                pass
        publish(directory, 0)


def publish(directory: Path, value: int) -> None:
    with tempfile.TemporaryDirectory(dir=directory) as scratch:
        scratch_path = Path(scratch)
        txt = scratch_path / "reward.txt"
        txt.write_text(f"{value}\n", encoding="ascii")
        txt.chmod(0o644)
        txt.replace(directory / "reward.txt")

        js = scratch_path / "reward.json"
        js.write_text(json.dumps({"reward": value}) + "\n", encoding="ascii")
        js.chmod(0o644)
        js.replace(directory / "reward.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("action", choices=("initialize", "succeed"))
    args = parser.parse_args()
    if args.action == "initialize":
        initialize(args.directory)
    else:
        publish(args.directory, 1)
