"""Launch trusted verifier code without site initialization or candidate paths.

Invoke with `python3 -I -S`. Adds only root-owned, non-group/world-writable
installed dependency directories directly; never executes `.pth` files,
`sitecustomize`, `usercustomize`, or editable finders.
"""

from __future__ import annotations

from pathlib import Path
import runpy
import sys
import sysconfig

if not sys.flags.isolated or not sys.flags.no_site:
    raise RuntimeError("trusted Python requires -I -S")

version = f"{sys.version_info.major}.{sys.version_info.minor}"
candidate_paths = [
    sysconfig.get_path("purelib"),
    sysconfig.get_path("platlib"),
    f"/usr/local/lib/python{version}/site-packages",
    f"/usr/local/lib/python{version}/dist-packages",
    "/usr/lib/python3/dist-packages",
]

for entry in candidate_paths:
    if not entry or entry in sys.path or not Path(entry).is_dir():
        continue
    resolved = Path(entry).resolve()
    for directory in (resolved, *resolved.parents):
        metadata = directory.stat()
        if metadata.st_uid != 0 or (metadata.st_mode & 0o022):
            raise RuntimeError(f"untrusted dependency directory: {directory}")
    sys.path.append(str(resolved))

for entry in sys.path:
    if entry == "/workspace/torchtitan" or entry.startswith("/workspace/"):
        raise RuntimeError(f"untrusted workspace path in sys.path: {entry}")

if len(sys.argv) < 2:
    raise RuntimeError("missing trusted program")

program = sys.argv[1]
sys.argv = sys.argv[1:]
if program == "-c":
    if len(sys.argv) < 2:
        raise RuntimeError("missing -c command string")
    code = sys.argv[1]
    sys.argv = ["-c", *sys.argv[2:]]
    exec(compile(code, "<trusted-command>", "exec"), {"__name__": "__main__"})
elif program == "-":
    exec(compile(sys.stdin.read(), "<trusted-stdin>", "exec"), {"__name__": "__main__"})
else:
    runpy.run_path(program, run_name="__main__")
