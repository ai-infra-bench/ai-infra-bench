#!/usr/bin/env python3
"""Root-side trusted verifier for mooncake-object-route-incremental-hash.

Enforces TM-1..TM-9:
- Sanitizes /logs/verifier and writes fail-closed reward 0 first.
- Terminates all lingering agent processes before snapshotting.
- Snapshots candidate mooncake-store/include via O_NOFOLLOW into a root-owned
  read-only directory.
- Compiles and runs both the trusted baseline object_route_test suite and the
  hidden representation-agnostic C++20 verifier as unprivileged `agent` with
  `env -i`, grading all observations and nonce exclusively in this root parent.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import pwd
import secrets
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from verifier_lib import (
    copy_tree_nofollow,
    sanitize_verifier_log_dir,
    terminate_agent_processes,
    write_reward_atomic,
)

LOG_DIR = Path("/logs/verifier")
WORK_DIR = Path("/workspace/Mooncake")
BASE_DIR = Path("/opt/mooncake-baseline")
DEPS_DIR = Path("/opt/mooncake-deps")
TESTS_DIR = Path("/tests")
AGENT_USER = pwd.getpwnam("agent")


def publish_reward(value: int) -> None:
    write_reward_atomic(LOG_DIR / "reward.txt", value)


def publish_log(name: str, data: bytes) -> None:
    with tempfile.NamedTemporaryFile(dir=LOG_DIR, delete=False) as tmp:
        tmp.write(data)
        os.fchmod(tmp.fileno(), 0o644)
    os.replace(tmp.name, LOG_DIR / name)


def init_logs() -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOG_DIR, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in ("reward.json", "reward.txt"):
            try:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode):
                os.rename(
                    name,
                    ".old-" + secrets.token_hex(8),
                    src_dir_fd=fd,
                    dst_dir_fd=fd,
                )
    finally:
        os.close(fd)
    sanitize_verifier_log_dir(LOG_DIR)
    publish_reward(0)
    terminate_agent_processes(AGENT_USER.pw_uid)


def _drop_privs() -> None:
    os.setgroups([])
    os.setgid(AGENT_USER.pw_gid)
    os.setuid(AGENT_USER.pw_uid)


def run_as_agent(
    cmd: list[str], cwd: Path, log_path: Path, timeout_sec: int
) -> int:
    with log_path.open("wb") as stream:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": "/tmp"},
            preexec_fn=_drop_privs,
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            return 124
        finally:
            terminate_agent_processes(AGENT_USER.pw_uid)


def parse_gtest_xml(path: Path) -> list[tuple[str, str]]:
    root = ET.parse(path).getroot()
    cases = root.findall(".//testcase")
    names = [(c.get("classname") or "", c.get("name") or "") for c in cases]
    if not cases or len(names) != len(set(names)):
        raise ValueError("missing or duplicate gtest cases")
    for c in cases:
        if c.get("status") == "notrun":
            raise ValueError(f"gtest case notrun: {c.get('name')}")
        for tag in ("failure", "error", "skipped"):
            if c.find(tag) is not None:
                raise ValueError(f"gtest case {c.get('name')} had <{tag}>")
    return sorted(names)


def grade_observations(obs: dict, expected_nonce: str) -> tuple[bool, dict]:
    checks: dict[str, bool] = {}

    checks["nonce_match"] = obs.get("nonce") == expected_nonce

    stab = obs.get("address_stability") or {}
    checks["address_stability"] = (
        stab.get("ok") is True
        and stab.get("checked_after_growth", 0) == 65536
        and stab.get("checked_after_shrink", 0) >= 6554
        and stab.get("slot_addr_mismatches") == 0
        and stab.get("key_data_mismatches") == 0
        and stab.get("gen_mismatches") == 0
        and stab.get("final_empty") is True
    )

    fuzz = obs.get("differential_fuzz") or {}
    checks["differential_fuzz"] = (
        fuzz.get("ok") is True
        and fuzz.get("ops", 0) >= 25000
        and fuzz.get("mismatches") == 0
        and fuzz.get("read_heap_allocs") == 0
        and fuzz.get("read_hits", 0) > 1000
        and fuzz.get("cursor_checks", 0) >= 5
        and fuzz.get("final_count_match") is True
    )

    reclaim = obs.get("sparse_reclamation") or {}
    peak = int(reclaim.get("peak_bytes", 0))
    drain99 = int(reclaim.get("after_99_drain_bytes", peak))
    drain100 = int(reclaim.get("after_100_drain_bytes", peak))
    checks["sparse_reclamation"] = (
        reclaim.get("final_empty") is True
        and peak > 20 * 1024 * 1024
        and drain99 <= 3 * 1024 * 1024
        and drain100 <= 512 * 1024
    )

    oom = obs.get("oom_safety") or {}
    checks["oom_safety"] = (
        oom.get("ok") is True
        and int(oom.get("oom_triggered", 0)) >= 50
        and oom.get("keys_lost") == 0
        and oom.get("keys_corrupted") == 0
        and int(oom.get("recovery_inserts_ok", 0)) == 4000
        and oom.get("final_empty") is True
    )

    stag = obs.get("cross_stripe_staggering") or {}
    checks["cross_stripe_staggering"] = (
        int(stag.get("wave_alloc_bytes", 0)) >= 512
        and int(stag.get("wave_count", 0)) >= 900
        and float(stag.get("spread_ratio", 0.0)) >= 0.18
    )

    lat = obs.get("incremental_latency") or {}
    checks["incremental_latency"] = (
        lat.get("concurrent_ok") is True
        and int(lat.get("concurrent_reads", 0)) > 0
        and float(lat.get("min_max_insert_us", 1e9)) <= 2000.0
    )

    cperf = obs.get("concurrent_perf") or {}
    eff_cpus = int(cperf.get("effective_cpus", 0))
    workers = int(cperf.get("worker_threads", 0))
    min_window_ms = float(cperf.get("min_window_ms", 0.0))
    mt_ops_s = float(cperf.get("median_mt_ops_per_sec", 0.0))
    scaling = float(cperf.get("median_scaling_ratio", 0.0))
    read_p99_us = float(cperf.get("median_read_p99_us", 1e9))
    write_p99_us = float(cperf.get("median_write_p99_us", 1e9))
    write_p99_9_us = float(cperf.get("median_write_p99_9_us", 1e9))
    min_scaling = (
        1.0 + 0.20 * max(0, min(workers, 4) - 1) if eff_cpus >= 2 else 0.0
    )
    min_mt_ops_s = 250000.0 * max(1, workers)
    checks["concurrent_perf"] = (
        cperf.get("ok") is True
        and cperf.get("integrity_ok") is True
        and cperf.get("count_match") is True
        and workers >= 2
        and min_window_ms >= 250.0
        and int(cperf.get("total_reads", 0)) > 0
        and int(cperf.get("total_writes", 0)) > 0
        and mt_ops_s >= min_mt_ops_s
        and (eff_cpus < 2 or scaling >= min_scaling)
        and read_p99_us <= 100.0
        and write_p99_us <= 250.0
        and write_p99_9_us <= 2000.0
    )

    return all(checks.values()), checks


def patch_test_helpers_for_slot_map(src: str) -> str:
    """Decouple frozen object_test_helpers.h from private SlotMap layout.

    Preserves the trusted baseline ObjectRouteTestPeer contract while accepting
    valid alternative SlotMap representations (e.g. KeySlot*, unique_ptr,
    intrusive KeySlot&, or custom entry/node structs) without assuming
    `stripe.slots.find(key)->second`.
    """
    inc_anchor = "#include <string_view>\n"
    if inc_anchor not in src:
        raise RuntimeError("object_test_helpers.h missing <string_view> include")
    src = src.replace(inc_anchor, inc_anchor + "#include <type_traits>\n", 1)

    old_slot_ref = """    // A handle on `key`'s slot made under a stripe lock the caller already
    // holds, as a lookup does.
    static route::SlotHandle SlotRefLocked(const route::ObjectRoute& route,
                                           std::string_view key) {
        route::Stripe& stripe = route.StripeOf(key);
        const auto it = stripe.slots.find(key);
        return it == stripe.slots.end() ? route::SlotHandle()
                                        : route::SlotHandle(stripe, it->second);
    }"""

    new_slot_ref = """    template <typename T>
    static route::KeySlot* SlotPtrFromEntry(T&& entry) noexcept {
        using Raw = std::remove_cvref_t<T>;
        if constexpr (std::is_same_v<Raw, route::KeySlot>) {
            return &entry;
        } else if constexpr (std::is_pointer_v<Raw>) {
            using Pointee = std::remove_cv_t<std::remove_pointer_t<Raw>>;
            if constexpr (std::is_same_v<Pointee, route::KeySlot>) {
                return entry;
            } else if constexpr (!std::is_void_v<Pointee>) {
                return entry ? SlotPtrFromEntry(*entry) : nullptr;
            } else {
                return nullptr;
            }
        } else if constexpr (requires { entry.get(); }) {
            using G = std::remove_cvref_t<decltype(entry.get())>;
            if constexpr (std::is_pointer_v<G>) {
                using Pointee = std::remove_cv_t<std::remove_pointer_t<G>>;
                if constexpr (std::is_same_v<Pointee, route::KeySlot>) {
                    return entry.get();
                } else if constexpr (!std::is_void_v<Pointee>) {
                    auto* ptr = entry.get();
                    return ptr ? SlotPtrFromEntry(*ptr) : nullptr;
                } else {
                    return nullptr;
                }
            } else {
                return nullptr;
            }
        } else if constexpr (requires { entry.second; }) {
            return SlotPtrFromEntry(entry.second);
        } else if constexpr (requires { entry.slot; }) {
            return SlotPtrFromEntry(entry.slot);
        } else if constexpr (requires { entry.value; }) {
            return SlotPtrFromEntry(entry.value);
        } else if constexpr (requires { entry.entry; }) {
            return SlotPtrFromEntry(entry.entry);
        } else {
            return nullptr;
        }
    }

    template <typename Slots>
    static route::SlotHandle SlotRefLockedImpl(route::Stripe& stripe,
                                               Slots& slots,
                                               std::string_view key) {
        if constexpr (requires { slots.find(key) != slots.end(); }) {
            auto it = slots.find(key);
            if (it == slots.end()) {
                return route::SlotHandle();
            }
            if constexpr (requires { *it; }) {
                if (auto* slot = SlotPtrFromEntry(*it)) {
                    return route::SlotHandle(stripe, *slot);
                }
            } else if constexpr (requires { it->second; }) {
                if (auto* slot = SlotPtrFromEntry(it->second)) {
                    return route::SlotHandle(stripe, *slot);
                }
            }
            return route::SlotHandle();
        } else if constexpr (requires { slots.find(key); }) {
            auto found = slots.find(key);
            using Found = std::remove_cvref_t<decltype(found)>;
            if constexpr (std::is_pointer_v<Found>) {
                if (!found) {
                    return route::SlotHandle();
                }
                if (auto* slot = SlotPtrFromEntry(found)) {
                    return route::SlotHandle(stripe, *slot);
                }
            } else if constexpr (requires {
                                     static_cast<bool>(found);
                                     *found;
                                 }) {
                if (!found) {
                    return route::SlotHandle();
                }
                if (auto* slot = SlotPtrFromEntry(*found)) {
                    return route::SlotHandle(stripe, *slot);
                }
            }
            return route::SlotHandle();
        } else {
            for (auto& entry : slots) {
                if (auto* slot = SlotPtrFromEntry(entry)) {
                    if (slot->key() == key) {
                        return route::SlotHandle(stripe, *slot);
                    }
                }
            }
            return route::SlotHandle();
        }
    }

    // A handle on `key`'s slot made under a stripe lock the caller already
    // holds, as a lookup does (decoupled from private SlotMap node layout).
    static route::SlotHandle SlotRefLocked(const route::ObjectRoute& route,
                                           std::string_view key) {
        route::Stripe& stripe = route.StripeOf(key);
        return SlotRefLockedImpl(stripe, stripe.slots, key);
    }"""

    if src.count(old_slot_ref) != 1:
        raise RuntimeError(
            "object_test_helpers.h SlotRefLocked anchor did not match uniquely"
        )
    src = src.replace(old_slot_ref, new_slot_ref, 1)

    old_drop_loop = """            for (auto& entry : stripe.slots) {
                slots.emplace_back(stripe, entry.second);
            }"""
    new_drop_loop = """            for (auto& entry : stripe.slots) {
                if (auto* slot = SlotPtrFromEntry(entry)) {
                    slots.emplace_back(stripe, *slot);
                }
            }"""
    if src.count(old_drop_loop) != 1:
        raise RuntimeError(
            "object_test_helpers.h DropGroupMemberships anchor did not match uniquely"
        )
    src = src.replace(old_drop_loop, new_drop_loop, 1)
    return src


def main() -> int:
    init_logs()
    summary: dict = {"reward": 0, "status": "incomplete"}
    scratch = Path(tempfile.mkdtemp(prefix="mooncake-verify-", dir="/tmp"))
    private = Path(tempfile.mkdtemp(prefix="mooncake-private-", dir="/tmp"))
    scratch.chmod(0o755)
    private.chmod(0o700)

    try:
        # Snapshot ONLY candidate's mooncake-store/include into a root-owned
        # read-only directory (TM-3).
        cand_include = scratch / "include"
        copy_tree_nofollow(
            WORK_DIR / "mooncake-store" / "include",
            cand_include,
            ignore_names=(),
            strict=True,
        )

        # Stage trusted baseline tests and hidden verifier source in readable dirs.
        build_dir = scratch / "build"
        run_dir = scratch / "run"
        build_dir.mkdir(mode=0o755)
        run_dir.mkdir(mode=0o755)
        os.chown(build_dir, AGENT_USER.pw_uid, AGENT_USER.pw_gid)
        os.chown(run_dir, AGENT_USER.pw_uid, AGENT_USER.pw_gid)

        staged_tests = scratch / "staged_tests"
        staged_tests.mkdir(mode=0o755)
        shutil.copy2(
            BASE_DIR / "tests" / "object_route_test.cpp",
            staged_tests / "object_route_test.cpp",
        )
        helpers_src = (BASE_DIR / "tests" / "object_test_helpers.h").read_text(
            encoding="utf-8"
        )
        (staged_tests / "object_test_helpers.h").write_text(
            patch_test_helpers_for_slot_map(helpers_src),
            encoding="utf-8",
        )
        shutil.copy2(
            BASE_DIR / "include" / "common" / "shrink_buckets.h",
            cand_include / "common" / "shrink_buckets.h",
        )
        shutil.copy2(
            TESTS_DIR / "verifier_object_route.cpp",
            staged_tests / "verifier_object_route.cpp",
        )

        common_inc = [
            f"-I{cand_include}",
            f"-I{cand_include / 'cachelib_memory_allocator'}",
            f"-I{cand_include / 'cachelib_memory_allocator' / 'include'}",
            f"-I{cand_include / 'cachelib_memory_allocator' / 'fake_include'}",
            f"-I{WORK_DIR / 'mooncake-common' / 'include'}",
            "-isystem",
            str(DEPS_DIR / "include"),
        ]

        # 1. Build and run trusted baseline object_route_test.
        upstream_bin = build_dir / "object_route_test"
        rc = run_as_agent(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-pthread",
                *common_inc,
                f"-I{staged_tests}",
                "-include",
                str(cand_include / "common" / "shrink_buckets.h"),
                str(staged_tests / "object_route_test.cpp"),
                str(DEPS_DIR / "lib" / "libmooncake_route_deps.a"),
                "-lgtest",
                "-lgtest_main",
                "-lglog",
                "-lpthread",
                "-o",
                str(upstream_bin),
            ],
            cwd=build_dir,
            log_path=private / "upstream_build.log",
            timeout_sec=180,
        )
        if rc != 0:
            summary["status"] = "upstream_build_failed"
            return 0

        upstream_xml = run_dir / "upstream.xml"
        rc = run_as_agent(
            [str(upstream_bin), f"--gtest_output=xml:{upstream_xml}"],
            cwd=run_dir,
            log_path=private / "upstream_run.log",
            timeout_sec=300,
        )
        if rc != 0 or not upstream_xml.is_file():
            summary["status"] = "upstream_test_failed"
            return 0

        try:
            got_cases = parse_gtest_xml(upstream_xml)
            base_cases = parse_gtest_xml(BASE_DIR / "upstream.xml")
        except (ValueError, ET.ParseError) as exc:
            summary["status"] = f"upstream_xml_invalid: {exc}"
            return 0
        if got_cases != base_cases:
            summary["status"] = "upstream_inventory_mismatch"
            return 0

        # 2. Build and run hidden representation-agnostic C++20 verifier.
        verifier_bin = build_dir / "verifier_object_route"
        rc = run_as_agent(
            [
                "g++",
                "-std=c++20",
                "-O2",
                "-pthread",
                *common_inc,
                str(staged_tests / "verifier_object_route.cpp"),
                str(DEPS_DIR / "lib" / "libmooncake_route_deps.a"),
                "-lglog",
                "-lpthread",
                "-o",
                str(verifier_bin),
            ],
            cwd=build_dir,
            log_path=private / "verifier_build.log",
            timeout_sec=180,
        )
        if rc != 0:
            summary["status"] = "verifier_build_failed"
            return 0

        seed = secrets.randbits(63)
        nonce = secrets.token_hex(16)
        obs_path = run_dir / "observations.json"
        rc = run_as_agent(
            [
                str(verifier_bin),
                "--seed",
                str(seed),
                "--nonce",
                nonce,
                "--output",
                str(obs_path),
            ],
            cwd=run_dir,
            log_path=private / "verifier_run.log",
            timeout_sec=300,
        )
        if rc != 0 or not obs_path.is_file():
            summary["status"] = f"verifier_exec_failed_rc_{rc}"
            vlog = private / "verifier_run.log"
            if vlog.is_file():
                tail = vlog.read_text(encoding="utf-8", errors="replace").replace(nonce, "<NONCE>").splitlines()[-30:]
                summary["verifier_tail"] = "\n".join(tail)
            return 0

        try:
            obs = json.loads(obs_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            summary["status"] = f"observations_invalid: {exc}"
            return 0

        passed, checks = grade_observations(obs, nonce)
        summary["checks"] = checks
        summary["observations"] = obs
        if passed:
            summary["reward"] = 1
            summary["status"] = "passed"
            publish_reward(1)
        else:
            summary["status"] = "failed_checks"
        return 0
    finally:
        for log_name in (
            "upstream_build.log",
            "upstream_run.log",
            "verifier_build.log",
            "verifier_run.log",
        ):
            p = private / log_name
            if p.is_file():
                publish_log(log_name, p.read_bytes()[-65536:])
        publish_log(
            "summary.json", (json.dumps(summary, indent=2) + "\n").encode()
        )
        print(json.dumps(summary, indent=2))
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.rmtree(private, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
