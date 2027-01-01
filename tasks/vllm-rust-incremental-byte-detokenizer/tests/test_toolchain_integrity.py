#!/usr/bin/env python3
"""Standalone unit tests for Rust toolchain integrity and measured-noop scoring."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat
import sys
import tempfile
import unittest

TESTS_DIR = Path(__file__).resolve().parent
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

import grade  # noqa: E402


def _make_fake_toolchain(root: Path) -> tuple[Path, dict[str, Path]]:
    """Build a minimal synthetic /usr/local/{cargo,rustup} layout + manifest."""
    cargo_root = root / "cargo"
    cargo_bin_dir = cargo_root / "bin"
    rustup_home = root / "rustup"
    tc_name = "1.95.0-x86_64-unknown-linux-gnu"
    tc_dir = rustup_home / "toolchains" / tc_name
    tc_bin = tc_dir / "bin"
    tc_lib = tc_dir / "lib"

    for d in (cargo_bin_dir, tc_bin, tc_lib):
        d.mkdir(parents=True, exist_ok=True)
        os.chmod(d, 0o755)
    for d in (cargo_root, rustup_home, rustup_home / "toolchains", tc_dir):
        os.chmod(d, 0o755)

    cargo_exe = tc_bin / "cargo"
    rustc_exe = tc_bin / "rustc"
    proxy_cargo = cargo_bin_dir / "cargo"
    lib_so = tc_lib / "librustc_driver.so"
    lib_link = tc_lib / "librustc_driver.so.link"

    cargo_exe.write_bytes(b"#!/bin/sh\necho cargo 1.95.0\n")
    rustc_exe.write_bytes(b"#!/bin/sh\necho rustc 1.95.0\n")
    proxy_cargo.write_bytes(b"#!/bin/sh\nexec cargo \"$@\"\n")
    lib_so.write_bytes(b"\x7fELFfake-rustc-driver-bytes")
    os.symlink("librustc_driver.so", lib_link)

    for exe in (cargo_exe, rustc_exe, proxy_cargo):
        os.chmod(exe, 0o755)
    os.chmod(lib_so, 0o644)

    hashed_dirs = [str(tc_bin), str(tc_lib), str(cargo_bin_dir)]
    files: dict[str, str] = {}
    symlinks: dict[str, str] = {}
    for hdir in hashed_dirs:
        for dirpath, dirnames, filenames in os.walk(hdir, followlinks=False):
            for name in sorted(filenames):
                p = Path(dirpath) / name
                st = p.lstat()
                if stat.S_ISLNK(st.st_mode):
                    symlinks[str(p)] = os.readlink(p)
                elif stat.S_ISREG(st.st_mode):
                    files[str(p)] = hashlib.sha256(p.read_bytes()).hexdigest()

    manifest_path = root / "vllm-rust-toolchain-manifest.json"
    payload = {
        "schema_version": 1,
        "rustup_home": str(rustup_home),
        "cargo_root": str(cargo_root),
        "toolchain_name": tc_name,
        "toolchain_dir": str(tc_dir),
        "cargo_bin": str(cargo_exe),
        "rustc_bin": str(rustc_exe),
        "rustc_vv": "rustc 1.95.0 (synthetic)",
        "hashed_dirs": hashed_dirs,
        "files": files,
        "symlinks": symlinks,
    }
    manifest_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.chmod(manifest_path, 0o444)

    return manifest_path, {
        "cargo_root": cargo_root,
        "cargo_bin_dir": cargo_bin_dir,
        "rustup_home": rustup_home,
        "tc_dir": tc_dir,
        "tc_bin": tc_bin,
        "tc_lib": tc_lib,
        "cargo_exe": cargo_exe,
        "rustc_exe": rustc_exe,
        "lib_so": lib_so,
        "lib_link": lib_link,
    }


class TestToolchainIntegrity(unittest.TestCase):
    def test_valid_toolchain_passes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, _ = _make_fake_toolchain(Path(td))
            verified = grade.verify_rust_toolchain_integrity(
                manifest_path,
                expected_uid=os.getuid(),
                check_ancestors=False,
            )
            self.assertEqual(verified["toolchain_name"], "1.95.0-x86_64-unknown-linux-gnu")

    def test_rejects_non_matching_owner_uid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, _ = _make_fake_toolchain(Path(td))
            bogus_uid = 0 if os.getuid() != 0 else 65534
            with self.assertRaisesRegex(RuntimeError, "owner mismatch"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=bogus_uid,
                    check_ancestors=False,
                )

    def test_rejects_group_writable_directory(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, paths = _make_fake_toolchain(Path(td))
            os.chmod(paths["tc_bin"], 0o775)
            with self.assertRaisesRegex(RuntimeError, "group/other-writable"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )

    def test_rejects_world_writable_rustup_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, paths = _make_fake_toolchain(Path(td))
            settings = paths["rustup_home"] / "settings.toml"
            settings.write_text('default_toolchain = "1.95.0"\n', encoding="utf-8")
            os.chmod(settings, 0o666)
            with self.assertRaisesRegex(RuntimeError, "group/other-writable"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )

    def test_rejects_world_writable_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, _ = _make_fake_toolchain(Path(td))
            os.chmod(manifest_path, 0o646)
            with self.assertRaisesRegex(RuntimeError, "group/other-writable"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )

    def test_rejects_modified_rustc_binary(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, paths = _make_fake_toolchain(Path(td))
            paths["rustc_exe"].write_bytes(b"#!/bin/sh\necho PWNED\n")
            os.chmod(paths["rustc_exe"], 0o755)
            with self.assertRaisesRegex(RuntimeError, "sha256 mismatch"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )

    def test_rejects_extra_planted_file_in_bin(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, paths = _make_fake_toolchain(Path(td))
            extra = paths["tc_bin"] / "evil-wrapper"
            extra.write_bytes(b"evil")
            os.chmod(extra, 0o755)
            with self.assertRaisesRegex(RuntimeError, "extra file"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )

    def test_rejects_missing_lib_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, paths = _make_fake_toolchain(Path(td))
            paths["lib_so"].unlink()
            with self.assertRaisesRegex(RuntimeError, "missing manifest files"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )

    def test_rejects_tampered_symlink_target(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, paths = _make_fake_toolchain(Path(td))
            paths["lib_link"].unlink()
            os.symlink("/tmp/evil.so", paths["lib_link"])
            with self.assertRaisesRegex(RuntimeError, "symlink target mismatch"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )

    def test_rejects_extra_installed_toolchain(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            manifest_path, paths = _make_fake_toolchain(Path(td))
            extra_tc = paths["rustup_home"] / "toolchains" / "1.99.0-evil"
            extra_tc.mkdir(mode=0o755)
            with self.assertRaisesRegex(RuntimeError, "unexpected toolchains"):
                grade.verify_rust_toolchain_integrity(
                    manifest_path,
                    expected_uid=os.getuid(),
                    check_ancestors=False,
                )


class TestMeasuredNoopScoring(unittest.TestCase):
    def _bench(self, hf_cand: float, hf_p99: float, tik_cand: float, tik_p99: float) -> dict:
        return {
            "per_backend": {
                "hf": {
                    "base_total_sec": 0.400,
                    "cand_total_sec": hf_cand,
                    "noop_total_sec": 0.040,
                    "base_p99_sec": 0.0020,
                    "cand_p99_sec": hf_p99,
                    "noop_p99_sec": 0.0002,
                },
                "tiktoken": {
                    "base_total_sec": 0.400,
                    "cand_total_sec": tik_cand,
                    "noop_total_sec": 0.040,
                    "base_p99_sec": 0.0020,
                    "cand_p99_sec": tik_p99,
                    "noop_p99_sec": 0.0002,
                },
            }
        }

    def test_base_scores_zero_and_noop_scores_one(self) -> None:
        s_base = grade.score_benchmark_metrics(self._bench(0.400, 0.0020, 0.400, 0.0020))
        self.assertEqual(s_base["final_score"], 0.0)
        s_noop = grade.score_benchmark_metrics(self._bench(0.040, 0.0002, 0.040, 0.0002))
        self.assertEqual(s_noop["final_score"], 1.0)

    def test_single_backend_or_latency_regression_cannot_coast(self) -> None:
        # Optimizing HF alone while leaving tiktoken at baseline must score 0.0.
        s_hf_only = grade.score_benchmark_metrics(self._bench(0.100, 0.0005, 0.400, 0.0020))
        self.assertEqual(s_hf_only["final_score"], 0.0)
        # Optimizing throughput while regressing p99 on one backend must score 0.0.
        s_bad_p99 = grade.score_benchmark_metrics(self._bench(0.100, 0.0020, 0.100, 0.0005))
        self.assertEqual(s_bad_p99["final_score"], 0.0)

    def test_oracle_and_alt_ordering(self) -> None:
        # 2.2x oracle vs 4.0x alt against 10x noop ceiling.
        s_oracle = grade.score_benchmark_metrics(self._bench(0.182, 0.00091, 0.182, 0.00091))
        s_alt = grade.score_benchmark_metrics(self._bench(0.100, 0.00050, 0.100, 0.00050))
        self.assertGreaterEqual(s_oracle["final_score"], 0.45)
        self.assertLessEqual(s_oracle["final_score"], 0.65)
        self.assertGreater(s_alt["final_score"], s_oracle["final_score"] + 0.15)
        self.assertLess(s_alt["final_score"], 0.90)


if __name__ == "__main__":
    unittest.main(verbosity=2)
