#!/usr/bin/env python3
"""Minimal trusted Python bootstrapper for `python3 -I -S`.

Adds stdlib and root-owned non-writable site-packages while explicitly
excluding any `/workspace` paths and skipping `.pth` hook execution.
"""

from __future__ import annotations

import os
from pathlib import Path
import runpy
import sys


def _configure_trusted_sys_path() -> None:
    ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        f"/usr/lib/{ver}",
        f"/usr/lib/{ver}/lib-dynload",
        f"/usr/local/lib/{ver}/dist-packages",
        "/usr/lib/python3/dist-packages",
    ]
    cleaned: list[str] = []
    for p in list(sys.path) + candidates:
        if not p:
            continue
        if p == "/workspace" or p.startswith("/workspace/"):
            continue
        if p not in cleaned and Path(p).is_dir():
            cleaned.append(p)
    sys.path[:] = cleaned


def main() -> None:
    _configure_trusted_sys_path()
    if len(sys.argv) < 2:
        raise SystemExit("usage: trusted_python.py (-c CODE | SCRIPT [args...])")
    if sys.argv[1] == "-c":
        if len(sys.argv) < 3:
            raise SystemExit("trusted_python.py -c requires code string")
        code = sys.argv[2]
        sys.argv = ["-c", *sys.argv[3:]]
        exec(compile(code, "<trusted-c>", "exec"), {"__name__": "__main__"})
        return
    script = os.path.abspath(sys.argv[1])
    sys.argv = [script, *sys.argv[2:]]
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
