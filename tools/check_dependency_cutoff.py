#!/usr/bin/env python3
"""Audit pinned Python lockfiles to verify every package upload time <= dependency_cutoff.

Supports PyPI JSON API, PyTorch wheel indices (PEP 691 / simple HTML), local JSON caching,
and offline fixtures for deterministic unit testing and air-gapped verification.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import json
from pathlib import Path
import re
import ssl
import sys
import time
import tomllib
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PIN_RE = re.compile(r"^([A-Za-z0-9][A-Za-z0-9._-]*)==([^\s;\\]+)")
PEP503_RE = re.compile(r"[-_.]+")
LOCAL_TAG_RE = re.compile(r"\+(cpu|cu\d+|rocm[\d.]+)$", re.I)


def normalize_name(name: str) -> str:
    return PEP503_RE.sub("-", name).lower()


def parse_iso_utc(raw: str) -> datetime:
    text = raw.strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_requirements(requirements_path: Path) -> list[tuple[str, str]]:
    pins: list[tuple[str, str]] = []
    for raw_line in requirements_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or line.startswith("-"):
            continue
        match = PIN_RE.match(line)
        if match:
            pins.append((normalize_name(match.group(1)), match.group(2)))
    return pins


def parse_overrides(raw_overrides: list[str]) -> dict[str, datetime]:
    overrides: dict[str, datetime] = {}
    for item in raw_overrides:
        if "=" not in item:
            raise ValueError(f"invalid override {item!r}; expected pkg=YYYY-MM-DDTHH:MM:SSZ")
        pkg, ts = item.split("=", 1)
        overrides[normalize_name(pkg.strip())] = parse_iso_utc(ts)
    return overrides


def _read_response(req: Request, timeout: int) -> tuple[bytes, str | None]:
    for attempt in range(3):
        try:
            with urlopen(req, timeout=timeout) as resp:
                return resp.read(), resp.headers.get("Last-Modified")
        except HTTPError as exc:
            retryable = exc.code in (408, 429) or 500 <= exc.code < 600
            if attempt == 2 or not retryable:
                raise
        except (URLError, TimeoutError, ConnectionError, ssl.SSLError) as exc:
            reason = exc.reason if isinstance(exc, URLError) else exc
            if attempt == 2 or isinstance(reason, ssl.SSLCertVerificationError):
                raise
        time.sleep(0.5 * 2**attempt)
    raise AssertionError("request attempts exhausted")


def _fetch_json(url: str, *, headers: dict[str, str] | None = None, timeout: int = 20) -> dict[str, Any]:
    req = Request(url, headers={"User-Agent": "ai-infra-bench-cutoff-audit/1.0", **(headers or {})})
    body, _ = _read_response(req, timeout)
    return json.loads(body.decode("utf-8"))


def _fetch_pypi_upload_time(pkg: str, version: str) -> dict[str, Any]:
    url = f"https://pypi.org/pypi/{pkg}/{version}/json"
    data = _fetch_json(url)
    files = data.get("urls") or []
    times: list[str] = []
    for entry in files:
        ts = entry.get("upload_time_iso_8601") or entry.get("upload_time")
        if isinstance(ts, str) and ts.strip():
            times.append(ts.strip())
    if not times:
        raise RuntimeError(f"no upload_time found on PyPI for {pkg}=={version}")
    parsed = sorted((parse_iso_utc(t), t) for t in times)
    return {
        "upload_time": parsed[0][0].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "latest_upload_time": parsed[-1][0].strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": url,
    }


def _fetch_pytorch_wheel_upload_time(pkg: str, version: str, torch_backend: str = "cpu") -> dict[str, Any]:
    m = LOCAL_TAG_RE.search(version)
    backend = m.group(1).lower() if m else torch_backend
    simple_url = f"https://download.pytorch.org/whl/{backend}/{pkg}/"
    try:
        data = _fetch_json(simple_url, headers={"Accept": "application/vnd.pypi.simple.v1+json"})
        files = data.get("files") or []
        matching = [
            f for f in files
            if f"-{version}-" in (f.get("filename") or "") or f"-{version}." in (f.get("filename") or "")
        ]
        upload_times = [
            parse_iso_utc(f["upload-time"])
            for f in matching
            if isinstance(f.get("upload-time"), str) and f["upload-time"].strip()
        ]
        if upload_times:
            earliest = min(upload_times)
            return {
                "upload_time": earliest.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source": simple_url,
            }
        # Fallback: HTTP HEAD Last-Modified on the first matching wheel URL
        for entry in matching:
            file_url = entry.get("url")
            if isinstance(file_url, str) and file_url.startswith("https://"):
                req = Request(file_url, method="HEAD", headers={"User-Agent": "ai-infra-bench-cutoff-audit/1.0"})
                _, last_mod = _read_response(req, timeout=20)
                if last_mod:
                    dt = parsedate_to_datetime(last_mod).astimezone(timezone.utc)
                    return {
                        "upload_time": dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "source": file_url,
                    }
    except (HTTPError, URLError, OSError, ValueError):
        pass

    # Fallback: check base version release date on PyPI (e.g. torch==2.13.0 for 2.13.0+cpu)
    base_ver = LOCAL_TAG_RE.sub("", version)
    if base_ver != version:
        info = _fetch_pypi_upload_time(pkg, base_ver)
        info["source"] = f"{info['source']} (base version for {version})"
        return info
    raise RuntimeError(f"unable to determine upload time for PyTorch index package {pkg}=={version}")


def lookup_package_upload(
    pkg: str,
    version: str,
    *,
    cache: dict[str, Any],
    offline_fixture: dict[str, Any] | None,
    torch_backend: str = "cpu",
) -> dict[str, Any]:
    key = f"{pkg}=={version}"
    if offline_fixture is not None:
        entry = offline_fixture.get(key) or offline_fixture.get(f"{pkg}=={version.lower()}")
        if entry is None:
            raise LookupError(f"missing package {key} in offline fixture")
        if isinstance(entry, str):
            return {"upload_time": parse_iso_utc(entry).strftime("%Y-%m-%dT%H:%M:%SZ"), "source": "offline-fixture"}
        if isinstance(entry, dict) and isinstance(entry.get("upload_time"), str):
            return {
                "upload_time": parse_iso_utc(entry["upload_time"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "source": str(entry.get("source", "offline-fixture")),
            }
        raise ValueError(f"invalid offline fixture entry for {key}: {entry!r}")

    if key in cache and isinstance(cache[key], dict) and isinstance(cache[key].get("upload_time"), str):
        return cache[key]

    if LOCAL_TAG_RE.search(version):
        info = _fetch_pytorch_wheel_upload_time(pkg, version, torch_backend=torch_backend)
    else:
        info = _fetch_pypi_upload_time(pkg, version)
    cache[key] = info
    return info


def audit_requirements(
    requirements_path: Path,
    cutoff_iso: str,
    *,
    overrides: dict[str, datetime] | None = None,
    cache_path: Path | None = None,
    offline_fixture_path: Path | None = None,
    torch_backend: str = "cpu",
) -> dict[str, Any]:
    cutoff_dt = parse_iso_utc(cutoff_iso)
    override_map = overrides or {}
    pins = parse_requirements(requirements_path)

    cache: dict[str, Any] = {}
    if cache_path and cache_path.is_file():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))

    offline_fixture: dict[str, Any] | None = None
    if offline_fixture_path is not None:
        raw_fix = json.loads(offline_fixture_path.read_text(encoding="utf-8"))
        offline_fixture = raw_fix.get("packages", raw_fix) if isinstance(raw_fix, dict) else {}

    passed: list[dict[str, Any]] = []
    violations: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for pkg, version in pins:
        effective_cutoff = override_map.get(pkg, cutoff_dt)
        used_override = pkg in override_map
        try:
            info = lookup_package_upload(
                pkg,
                version,
                cache=cache,
                offline_fixture=offline_fixture,
                torch_backend=torch_backend,
            )
            upload_dt = parse_iso_utc(info["upload_time"])
            record = {
                "package": pkg,
                "version": version,
                "upload_time": upload_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "effective_cutoff": effective_cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "override_applied": used_override,
                "source": info.get("source", ""),
            }
            if upload_dt <= effective_cutoff:
                passed.append(record)
            else:
                violations.append(record)
        except Exception as exc:
            errors.append({"package": pkg, "version": version, "error": str(exc)})

    if cache_path and offline_fixture is None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return {
        "requirements": str(requirements_path),
        "dependency_cutoff": cutoff_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_packages": len(pins),
        "passed_count": len(passed),
        "violation_count": len(violations),
        "error_count": len(errors),
        "ok": len(violations) == 0 and len(errors) == 0 and len(pins) > 0,
        "violations": violations,
        "errors": errors,
        "passed": passed,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", type=Path, help="Task directory containing task.toml and environment/lock/requirements.txt")
    parser.add_argument("--requirements", type=Path, help="Path to pinned requirements.txt (when --task is not used)")
    parser.add_argument("--cutoff", help="UTC ISO dependency cutoff (e.g. 2026-12-04T04:05:56Z)")
    parser.add_argument("--override", action="append", default=[], help="Per-package cutoff override (pkg=ISO)")
    parser.add_argument("--torch-backend", default="cpu", help="PyTorch wheel index backend (default: cpu)")
    parser.add_argument("--cache", type=Path, default=None, help="Optional JSON cache file for lookup results")
    parser.add_argument("--offline-fixture", type=Path, default=None, help="Offline JSON fixture mapping pkg==ver to upload_time")
    parser.add_argument("--json", action="store_true", help="Emit structured JSON report")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    raw_overrides = list(args.override)
    torch_backend = args.torch_backend
    if args.task:
        task_dir = args.task.resolve()
        task_cfg = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
        cutoff = args.cutoff or task_cfg["metadata"]["dependency_cutoff"]
        req_path = args.requirements or (task_dir / "environment" / "lock" / "requirements.txt")
        manifest_path = task_dir / "environment" / "lock" / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            raw_overrides = list(manifest.get("dependency_cutoff_overrides") or []) + raw_overrides
            if manifest.get("torch_backend"):
                torch_backend = manifest["torch_backend"]
    else:
        if not args.requirements or not args.cutoff:
            parser.error("provide either --task <dir> or both --requirements <path> and --cutoff <ISO>")
        req_path = args.requirements.resolve()
        cutoff = args.cutoff

    report = audit_requirements(
        req_path,
        cutoff,
        overrides=parse_overrides(raw_overrides),
        cache_path=args.cache,
        offline_fixture_path=args.offline_fixture,
        torch_backend=torch_backend,
    )

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        status = "OK" if report["ok"] else "FAILED"
        print(
            f"{status}: {report['passed_count']}/{report['total_packages']} packages <= {report['dependency_cutoff']} "
            f"(violations={report['violation_count']}, errors={report['error_count']})"
        )
        for v in report["violations"]:
            print(
                f"  VIOLATION {v['package']}=={v['version']}: uploaded {v['upload_time']} > cutoff {v['effective_cutoff']}"
            )
        for e in report["errors"]:
            print(f"  ERROR {e['package']}=={e['version']}: {e['error']}")

    return 0 if report["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
