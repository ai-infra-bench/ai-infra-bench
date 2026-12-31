"""Root-side: snapshot the candidate pipelining package and point the installed torch at it.

The agent's checkout stays untouched. Only regular ``.py`` files are kept from the snapshot
(compiled bytecode, extension modules and other planted files are dropped), and the
root-owned site-packages link is re-pointed at the read-only, root-owned copy.
"""

import os
import sys
import sysconfig
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import verifier_lib  # noqa: E402

SOURCE = Path("/workspace/pytorch/torch/distributed/pipelining")
DEST = Path(sys.argv[1])

if DEST.exists():
    raise SystemExit(f"{DEST} already exists")
DEST.parent.mkdir(parents=True, exist_ok=True)
verifier_lib.copy_tree_nofollow(SOURCE, DEST, strict=True)
for parent, dirs, files in os.walk(DEST, topdown=False):
    for name in files:
        if not name.endswith(".py"):
            path = Path(parent) / name
            os.chmod(parent, 0o755)
            path.unlink()
for parent, dirs, files in os.walk(DEST):
    os.chmod(parent, 0o555)
if not (DEST / "__init__.py").is_file():
    raise SystemExit("candidate pipelining package has no __init__.py")

link = Path(sysconfig.get_paths()["purelib"]) / "torch" / "distributed" / "pipelining"
if not link.is_symlink():
    raise SystemExit(f"unexpected installation layout: {link} is not a link")
tmp = link.with_name(".pipelining-verifier")
if tmp.is_symlink() or tmp.exists():
    tmp.unlink()
os.symlink(DEST, tmp)
os.replace(tmp, link)
print(f"candidate pipelining snapshot: {DEST}")
