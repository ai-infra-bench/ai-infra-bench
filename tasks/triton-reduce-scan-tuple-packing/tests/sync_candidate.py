"""Safely snapshot candidate include/ and lib/ into the trusted baseline tree.

Only regular files under include/ and lib/ are read using O_NOFOLLOW. Unchanged
files keep their baseline mtime so Ninja performs a fast incremental rebuild.
Hidden C++ swizzling tests are injected into baseline SwizzleTest.cpp.
"""

from __future__ import annotations

import os
from pathlib import Path
import stat
import sys

ALLOWED_SUBTREES = ("include", "lib")
CANDIDATE_ROOT = Path("/workspace/triton")
BASELINE_SRC = Path("/opt/triton-baseline/src")
SWIZZLE_EXTRA = Path("/tests/swizzle_extra.cpp")
SWIZZLE_TARGET = BASELINE_SRC / "unittest/Dialect/TritonGPU/SwizzleTest.cpp"


def _read_regular_nofollow(path: Path) -> bytes:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise RuntimeError(f"Refusing non-regular file in candidate tree: {path}")
        chunks: list[bytes] = []
        while True:
            chunk = os.read(fd, 1 << 20)
            if not chunk:
                break
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _walk_candidate_subtree(root: Path, subtree: str) -> dict[Path, bytes]:
    base = root / subtree
    if not base.exists():
        raise RuntimeError(f"Missing candidate subtree: {base}")
    if base.is_symlink() or not base.is_dir():
        raise RuntimeError(f"Candidate subtree is not a real directory: {base}")

    files: dict[Path, bytes] = {}
    stack = [base]
    while stack:
        current = stack.pop()
        with os.scandir(current) as entries:
            for entry in entries:
                entry_path = Path(entry.path)
                if entry.is_symlink():
                    raise RuntimeError(f"Symlink forbidden in candidate tree: {entry_path}")
                if entry.is_dir(follow_symlinks=False):
                    stack.append(entry_path)
                elif entry.is_file(follow_symlinks=False):
                    rel = entry_path.relative_to(root)
                    if ".." in rel.parts or rel.is_absolute():
                        raise RuntimeError(f"Unsafe relative path: {rel}")
                    files[rel] = _read_regular_nofollow(entry_path)
                else:
                    raise RuntimeError(f"Special file forbidden in candidate tree: {entry_path}")
    return files


def sync_candidate() -> None:
    updated = 0
    removed = 0
    for subtree in ALLOWED_SUBTREES:
        cand_files = _walk_candidate_subtree(CANDIDATE_ROOT, subtree)
        dst_root = BASELINE_SRC / subtree

        # Remove files that exist in baseline but were removed by candidate.
        for existing in sorted(dst_root.rglob("*"), reverse=True):
            if existing.is_file():
                rel = existing.relative_to(BASELINE_SRC)
                if rel not in cand_files:
                    existing.unlink()
                    removed += 1

        # Write only new or modified files so Ninja skips unchanged translation units.
        for rel, content in sorted(cand_files.items()):
            dst = BASELINE_SRC / rel
            if dst.is_file() and dst.read_bytes() == content:
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(content)
            updated += 1

    # Inject hidden SwizzleTest cases into the trusted baseline SwizzleTest.cpp.
    swizzle_src = SWIZZLE_TARGET.read_text(encoding="utf-8")
    extra_code = SWIZZLE_EXTRA.read_text(encoding="utf-8")
    marker = "\n} // namespace\n"
    if "HiddenGroupedScanRecords" not in swizzle_src:
        if marker not in swizzle_src:
            raise RuntimeError("Could not locate anonymous namespace end in SwizzleTest.cpp")
        idx = swizzle_src.rfind(marker)
        swizzle_src = swizzle_src[:idx] + "\n" + extra_code + swizzle_src[idx:]
        SWIZZLE_TARGET.write_text(swizzle_src, encoding="utf-8")

    print(f"Synced candidate include/ and lib/: updated={updated}, removed={removed}")


if __name__ == "__main__":
    try:
        sync_candidate()
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
