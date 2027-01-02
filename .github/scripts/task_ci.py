#!/usr/bin/env python3
"""Trusted helpers for ai-infra-bench task CI."""

from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import uuid
from pathlib import Path, PurePath, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

import tomllib

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
from normalize_image_manifests import check_file_hashes, normalize_manifest
from normalize_task_configs import KEY_ORDER, SECTION_ORDER, normalize_config
from sync_collect_hooks import render_command, updated_config

TASKS_DIR = REPO_ROOT / "tasks"
PROJECTS_PATH = REPO_ROOT / ".github" / "projects.json"
RUNNER_CLASSES_PATH = REPO_ROOT / ".github" / "runner-classes.json"
RUNNER_CLASSES_OVERLAY_ENV = "AI_INFRA_RUNNER_CLASSES_OVERLAY"
SUPPORTED_RUNNER_PLATFORMS: dict[str, tuple[str, ...]] = {
    "linux/amd64": ("x86_64", "amd64"),
    "linux/arm64": ("aarch64", "arm64"),
}
SUPPORTED_CONTRACT_ARCHES: frozenset[str] = frozenset({"x86_64", "aarch64"})
OPTIONAL_SECTIONS: frozenset[str] = frozenset({"hardware_contract"})
HARDWARE_CONTRACT_ISA_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
SUPPORTED_DEVICE_BACKENDS: tuple[str, ...] = ("nvidia", "ascend")
ALLOWED_RUNNER_ENTRY_KEYS: frozenset[str] = frozenset({
    "github_labels",
    "platform",
    "data_proxy_url",
    "gpu_types",
    "allowed_gpu_counts",
    "device_backend",
})
REWARD_TYPES: tuple[str, ...] = ("binary", "float", "rubric")
ENV_HASH_EXCLUDES = {"image-manifest.json", ".DS_Store"}
TASK_DOMAINS = ("inference", "training", "agent_harness")
TASK_TYPES = ("feature", "bugfix", "performance")
REQUIRED_FILES = (
    "instruction.md", "environment/Dockerfile", "environment/image-manifest.json",
    "environment/lock/manifest.json", "tests/test.sh", "validation/ci-cases.json",
)
# The dependency lock is the target ecosystem's own: pip requirements for Python
# targets (vLLM and NeMo Gym), the repository's package-lock.json for Node targets (pi).
DEPENDENCY_LOCKS = ("environment/lock/requirements.txt", "environment/lock/package-lock.json")
INLINE_REQUIREMENTS_RE = re.compile(
    r"cat\s*>\s*\S+\s*<<'([A-Z0-9_]*REQUIREMENTS[A-Z0-9_]*)'\n(.*?)\n\1(?:\n|$)",
    re.DOTALL,
)
FIXED_CONFIG = {
    "task": {"version": "1.0.0"},
    "environment": {
        "cpus": 8, "memory_mb": 16384, "storage_mb": 51200,
        "build_timeout_sec": 10800, "network_mode": "no-network",
    },
    "agent": {"timeout_sec": 36000},
    "verifier": {"timeout_sec": 7200},
}
# Legacy tasks on main still running [agent].user = "root" (tracked in #144).
# New tasks must use a non-root [agent].user (#140, #141, #145).
LEGACY_ROOT_AGENT_TASKS: frozenset[str] = frozenset({
})
FORBIDDEN_ARTIFACT_DIR_PARTS: frozenset[str] = frozenset({"runs", "trajectories"})


class ContractError(ValueError):
    pass


def run(*args: str, capture: bool = True) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=REPO_ROOT,
        check=True,
        text=True,
        stdout=subprocess.PIPE if capture else None,
    )


def load_toml(path: Path) -> dict[str, Any]:
    return tomllib.loads(path.read_text())


def load_projects() -> dict[str, Any]:
    data = json.loads(PROJECTS_PATH.read_text())
    if data.get("schema_version") != "ai_infra_bench_projects.v1":
        raise ContractError("unsupported projects registry schema")
    projects = data.get("projects")
    if not isinstance(projects, dict) or not projects:
        raise ContractError("projects registry has no projects")
    for keyword, entry in projects.items():
        if not isinstance(keyword, str) or not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", keyword):
            raise ContractError(f"invalid project keyword in projects registry: {keyword!r}")
        if (
            not isinstance(entry, dict)
            or not isinstance(entry.get("repository"), str)
            or not re.fullmatch(r"[^/\s]+/[^/\s]+", entry["repository"])
            or not isinstance(entry.get("displayName"), str)
            or not entry["displayName"].strip()
        ):
            raise ContractError(f"invalid project entry for {keyword!r} in projects registry")
    return projects


def project_keywords() -> tuple[str, ...]:
    return tuple(load_projects().keys())


PROJECT_KEYWORDS = project_keywords()


def _validate_data_proxy_url(data_proxy_url: Any, context: str) -> None:
    proxy_is_valid = isinstance(data_proxy_url, str)
    if proxy_is_valid:
        try:
            parsed_proxy = urlsplit(data_proxy_url)
            proxy_is_valid = (
                not data_proxy_url
                or (
                    parsed_proxy.scheme == "http"
                    and parsed_proxy.hostname == "127.0.0.1"
                    and parsed_proxy.port is not None
                    and parsed_proxy.username is None
                    and parsed_proxy.password is None
                    and not parsed_proxy.path
                    and not parsed_proxy.query
                    and not parsed_proxy.fragment
                )
            )
        except ValueError:
            proxy_is_valid = False
    if not proxy_is_valid:
        raise ContractError(
            f"{context}: runner data_proxy_url must be an uncredentialed "
            "loopback HTTP URL"
        )


def _validate_runner_entry(name: str, entry: Any, path: Path) -> None:
    context = f"{path}:{name}"
    if not isinstance(name, str) or not name.strip() or name != name.strip():
        raise ContractError(f"{path}: invalid runner class name {name!r}")
    if not isinstance(entry, dict):
        raise ContractError(f"{context}: runner class entry must be a JSON object")
    unknown = sorted(set(entry) - ALLOWED_RUNNER_ENTRY_KEYS)
    if unknown:
        raise ContractError(f"{context}: unknown runner class field(s): {unknown}")
    labels = entry.get("github_labels")
    if (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(item, str) and item.strip() and item == item.strip() for item in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ContractError(f"{context}: github_labels must be unique non-empty trimmed strings")
    platform_name = entry.get("platform")
    if not isinstance(platform_name, str) or platform_name not in SUPPORTED_RUNNER_PLATFORMS:
        raise ContractError(
            f"{context}: platform must be one of {', '.join(SUPPORTED_RUNNER_PLATFORMS)}"
        )
    if "data_proxy_url" in entry:
        _validate_data_proxy_url(entry["data_proxy_url"], context)
    if name == "CPU":
        forbidden_cpu = sorted({"gpu_types", "allowed_gpu_counts", "device_backend"} & set(entry))
        if forbidden_cpu:
            raise ContractError(f"{context}: CPU runner class must not declare {forbidden_cpu}")
        return
    gpu_types = entry.get("gpu_types")
    if (
        not isinstance(gpu_types, list)
        or not gpu_types
        or not all(isinstance(item, str) and item.strip() and item == item.strip() for item in gpu_types)
        or len(set(gpu_types)) != len(gpu_types)
    ):
        raise ContractError(f"{context}: gpu_types must be unique non-empty trimmed strings")
    counts = entry.get("allowed_gpu_counts")
    if (
        not isinstance(counts, list)
        or not counts
        or not all(type(item) is int and item > 0 for item in counts)
        or len(set(counts)) != len(counts)
    ):
        raise ContractError(f"{context}: allowed_gpu_counts must be unique positive integers")
    backend = entry.get("device_backend", "nvidia")
    if not isinstance(backend, str) or backend not in SUPPORTED_DEVICE_BACKENDS:
        raise ContractError(
            f"{context}: device_backend must be one of {', '.join(SUPPORTED_DEVICE_BACKENDS)}"
        )


def _parse_runner_classes_file(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text())
    if data.get("schema_version") != "ai_infra_bench_runner_classes.v1":
        raise ContractError(f"unsupported runner class schema in {path}")
    accelerators = data.get("accelerators")
    if not isinstance(accelerators, dict) or not accelerators:
        raise ContractError(f"runner class file has no accelerators: {path}")
    for name, entry in accelerators.items():
        _validate_runner_entry(name, entry, path)
    return accelerators


def load_runner_classes() -> dict[str, Any]:
    accelerators = dict(_parse_runner_classes_file(RUNNER_CLASSES_PATH))
    overlay_raw = os.environ.get(RUNNER_CLASSES_OVERLAY_ENV, "").strip()
    if overlay_raw:
        overlay_path = Path(overlay_raw)
        if not overlay_path.is_absolute():
            overlay_path = REPO_ROOT / overlay_path
        if not overlay_path.is_file():
            raise ContractError(
                f"{RUNNER_CLASSES_OVERLAY_ENV} does not exist: {overlay_path}"
            )
        accelerators.update(_parse_runner_classes_file(overlay_path))
    return accelerators


def allowed_gpu_types() -> list[str]:
    return sorted(
        {
            gpu_type
            for candidate in load_runner_classes().values()
            for gpu_type in candidate.get("gpu_types", [])
            if isinstance(gpu_type, str) and gpu_type.strip()
        }
    )


def check_embedded_requirements(dockerfile_path: Path, requirements_path: Path) -> None:
    if not requirements_path.is_file():
        return
    dockerfile_text = dockerfile_path.read_text()
    matches = list(INLINE_REQUIREMENTS_RE.finditer(dockerfile_text))
    if not matches:
        return
    expected = requirements_path.read_text().rstrip() + "\n"
    for match in matches:
        embedded = match.group(2).rstrip() + "\n"
        if embedded != expected:
            raise ContractError(
                "embedded Dockerfile requirements do not match environment/lock/requirements.txt"
            )


def task_dirs() -> list[Path]:
    return sorted(
        path for path in TASKS_DIR.iterdir() if path.is_dir() and (path / "task.toml").is_file()
    )


def gpu_type_matches(actual: str, requested: str) -> bool:
    """Match a family or model, including A100-40GB against A100-SXM4-40GB."""
    actual_parts = set(re.findall(r"[a-z0-9]+", actual.lower())) - {"nvidia"}
    requested_parts = set(re.findall(r"[a-z0-9]+", requested.lower())) - {"nvidia"}
    return bool(requested_parts) and requested_parts <= actual_parts


def task_contract(task_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = load_toml(task_dir / "task.toml")
    if not all(isinstance(config.get(key, {}), dict) for key in ("metadata", "environment")):
        raise ContractError(f"{task_dir.name}: metadata and environment must be tables")
    domain = config.get("metadata", {}).get("domain")
    if not isinstance(domain, str) or domain not in TASK_DOMAINS:
        raise ContractError(
            f"{task_dir.name}: [metadata].domain must be one of {', '.join(TASK_DOMAINS)}"
        )
    environment = config.get("environment", {})
    legacy = {"accelerator", "topology"}.intersection(environment)
    if legacy or "environment_profile" in config.get("metadata", {}):
        raise ContractError(
            f"{task_dir.name}: use [environment].gpus and gpu_types instead of "
            "accelerator, topology, or metadata.environment_profile"
        )
    task_gpus = environment.get("gpus", 0)
    if type(task_gpus) is not int or task_gpus < 0:
        raise ContractError(f"{task_dir.name}: [environment].gpus must be a nonnegative integer")
    gpu_types = environment.get("gpu_types", [])
    if not isinstance(gpu_types, list) or not all(
        isinstance(item, str) and item.strip() for item in gpu_types
    ):
        raise ContractError(f"{task_dir.name}: [environment].gpu_types must be a list of non-empty strings")
    if environment.get("tpu") is not None:
        raise ContractError(f"{task_dir.name}: the CI runners do not support TPU tasks")
    classes = load_runner_classes()
    if task_gpus == 0:
        if gpu_types:
            raise ContractError(f"{task_dir.name}: gpu_types requires a positive gpus count")
        runner = classes["CPU"]
    else:
        candidates = [
            candidate for candidate in classes.values()
            if task_gpus in candidate.get("allowed_gpu_counts", [])
            and candidate.get("gpu_types")
            and (
                not gpu_types
                or any(
                    gpu_type_matches(requested, supported)
                    for requested in gpu_types for supported in candidate["gpu_types"]
                )
            )
        ]
        if not candidates:
            raise ContractError(
                f"{task_dir.name}: no CI runner supports gpus={task_gpus}, "
                f"gpu_types={gpu_types}; check .github/runner-classes.json"
            )
        runner = candidates[0]
    workdir = environment.get("workdir")
    if (
        not isinstance(workdir, str)
        or not Path(workdir).is_absolute()
        or any(character in workdir for character in "\r\n\0")
    ):
        raise ContractError(f"{task_dir.name}: [environment].workdir must be absolute")

    labels = runner.get("github_labels")
    if not isinstance(labels, list) or not labels or not all(
        isinstance(item, str) and item for item in labels
    ):
        raise ContractError(f"{task_dir.name}: invalid trusted runner labels")
    if not isinstance(runner.get("platform"), str):
        raise ContractError(f"{task_dir.name}: runner platform is missing")
    _validate_data_proxy_url(runner.get("data_proxy_url", ""), task_dir.name)
    if "hardware_contract" in config:
        validate_hardware_contract(config, task_dir.name)
    return config, runner


def validate_hardware_contract(
    config: dict[str, Any],
    task_name: str = "",
) -> dict[str, Any] | None:
    """Validate optional `[hardware_contract]` table in `task.toml`."""
    if "hardware_contract" not in config:
        return None
    prefix = f"{task_name}: " if task_name else ""
    table = config["hardware_contract"]
    if not isinstance(table, dict):
        raise ContractError(f"{prefix}[hardware_contract] must be a table")
    allowed = set(KEY_ORDER["hardware_contract"])
    unknown = sorted(set(table) - allowed)
    if unknown:
        raise ContractError(f"{prefix}unknown [hardware_contract] keys: {unknown}")

    if "hardware_bound" in table and type(table["hardware_bound"]) is not bool:
        raise ContractError(f"{prefix}[hardware_contract].hardware_bound must be a boolean")
    if "pin_single_core" in table and type(table["pin_single_core"]) is not bool:
        raise ContractError(f"{prefix}[hardware_contract].pin_single_core must be a boolean")
    if "min_cpus" in table:
        min_cpus = table["min_cpus"]
        if type(min_cpus) is not int or min_cpus < 1:
            raise ContractError(f"{prefix}[hardware_contract].min_cpus must be an integer >= 1")
    if "arch" in table:
        arch = table["arch"]
        if (
            not isinstance(arch, list)
            or not arch
            or not all(isinstance(item, str) and item in SUPPORTED_CONTRACT_ARCHES for item in arch)
            or len(set(arch)) != len(arch)
        ):
            raise ContractError(
                f"{prefix}[hardware_contract].arch must be a non-empty list of unique values "
                f"from {sorted(SUPPORTED_CONTRACT_ARCHES)}"
            )
    if "required_isa" in table:
        required_isa = table["required_isa"]
        if (
            not isinstance(required_isa, list)
            or not all(
                isinstance(item, str)
                and item == item.strip()
                and bool(HARDWARE_CONTRACT_ISA_RE.fullmatch(item))
                for item in required_isa
            )
            or len(set(required_isa)) != len(required_isa)
        ):
            raise ContractError(
                f"{prefix}[hardware_contract].required_isa must be a list of unique ISA tokens "
                "(e.g. ['avx2', 'fma'])"
            )
    if "reason" in table:
        _text(table["reason"], f"{prefix}[hardware_contract].reason")

    if (table.get("hardware_bound") is True or bool(table.get("required_isa"))) and "reason" not in table:
        raise ContractError(
            f"{prefix}[hardware_contract].reason is required when hardware_bound=true "
            "or required_isa is non-empty"
        )
    return dict(table)


def _validate_oracle_float_contract(
    task_dir: Path,
    manifest: dict[str, Any],
    validation_mode: str,
    reward_type: str,
) -> tuple[float, float | None]:
    if reward_type not in ("float", "rubric"):
        if "oracle_expected_reward" in manifest:
            raise ContractError(
                f"{task_dir.name}: oracle_expected_reward is only allowed when reward_type='float' or 'rubric'"
            )
        if "oracle_reward_tolerance" in manifest:
            raise ContractError(
                f"{task_dir.name}: oracle_reward_tolerance is only allowed when reward_type='float' or 'rubric'"
            )
        return 1.0, None

    oracle_expected = 1.0
    if "oracle_expected_reward" in manifest:
        if validation_mode == "verifier_only":
            raise ContractError(
                f"{task_dir.name}: oracle_expected_reward cannot be used with validation_mode='verifier_only'"
            )
        oracle_expected = _parse_finite_reward(
            manifest["oracle_expected_reward"],
            f"{task_dir.name}: oracle_expected_reward",
            allow_string=False,
        )
        if not (0.0 < oracle_expected <= 1.0):
            raise ContractError(
                f"{task_dir.name}: oracle_expected_reward must be > 0.0 and <= 1.0"
            )

    oracle_tol: float | None = None
    if "oracle_reward_tolerance" in manifest:
        if validation_mode == "verifier_only":
            raise ContractError(
                f"{task_dir.name}: oracle_reward_tolerance cannot be used with validation_mode='verifier_only'"
            )
        oracle_tol = _parse_finite_reward(
            manifest["oracle_reward_tolerance"],
            f"{task_dir.name}: oracle_reward_tolerance",
            allow_string=False,
        )
        if oracle_tol < 0.0:
            raise ContractError(
                f"{task_dir.name}: oracle_reward_tolerance must be non-negative"
            )
        if oracle_tol >= oracle_expected:
            raise ContractError(
                f"{task_dir.name}: oracle_reward_tolerance ({oracle_tol}) must be strictly "
                f"less than oracle_expected_reward ({oracle_expected}) so base (0.0) cannot pass oracle"
            )

    return oracle_expected, oracle_tol


def validation_manifest(task_dir: Path) -> dict[str, Any]:
    manifest_path = task_dir / "validation" / "ci-cases.json"
    if not manifest_path.is_file():
        raise ContractError(f"{task_dir.name}: missing validation/ci-cases.json")
    manifest = json.loads(manifest_path.read_text())
    schema = manifest.get("schema_version")
    if schema not in {"ai_infra_bench_validation_cases.v1", "ai_infra_bench_validation_cases.v2"}:
        raise ContractError(f"{task_dir.name}: unsupported validation case schema")
    cases = manifest.get("cases")
    if not isinstance(cases, list):
        raise ContractError(f"{task_dir.name}: validation cases must be a list")
    validation_mode = task_validation_mode(task_dir, manifest)
    reward_type = task_reward_type(task_dir, manifest)
    _validate_oracle_float_contract(task_dir, manifest, validation_mode, reward_type)

    declared: set[str] = set()
    names: set[str] = set()
    for case in cases:
        if not isinstance(case, dict):
            raise ContractError(f"{task_dir.name}: invalid validation case")
        name = case.get("name")
        patch_name = case.get("patch")
        if not isinstance(name, str) or not name or name in names:
            raise ContractError(f"{task_dir.name}: duplicate or invalid case name {name!r}")
        if name in ("base", "oracle"):
            raise ContractError(
                f"{task_dir.name}: control name {name!r} is reserved for a built-in case"
            )
        patch_parts = Path(patch_name).parts if isinstance(patch_name, str) else ()
        expected_parts = 2 if schema.endswith(".v2") else 1
        if (
            not isinstance(patch_name, str)
            or len(patch_parts) != expected_parts
            or (expected_parts == 2 and patch_parts[0] != "patches")
            or "\\" in patch_name
            or Path(patch_name).as_posix() != patch_name
            or not patch_name.endswith(".patch")
            or patch_name in declared
        ):
            raise ContractError(f"{task_dir.name}: invalid patch path {patch_name!r}")
        expected_reward = case.get("expected_reward")
        if reward_type in ("float", "rubric"):
            value = _parse_finite_reward(
                expected_reward, f"{task_dir.name}/{name}: expected_reward", allow_string=False
            )
            if not (0.0 <= value <= 1.0):
                raise ContractError(
                    f"{task_dir.name}/{name}: expected_reward must be in [0.0, 1.0]"
                )
            if "reward_tolerance" in case:
                tol = _parse_finite_reward(
                    case["reward_tolerance"],
                    f"{task_dir.name}/{name}: reward_tolerance",
                    allow_string=False,
                )
                if tol < 0.0:
                    raise ContractError(
                        f"{task_dir.name}/{name}: reward_tolerance must be non-negative"
                    )
        else:
            if type(expected_reward) is not int or expected_reward not in (0, 1):
                raise ContractError(
                    f"{task_dir.name}/{name}: expected_reward must be integer 0 or 1"
                )
            if "reward_tolerance" in case:
                raise ContractError(
                    f"{task_dir.name}/{name}: reward_tolerance is only allowed when reward_type='float' or 'rubric'"
                )
        apply_after = case.get("apply_after", "base")
        if apply_after not in ("base", "oracle"):
            raise ContractError(
                f"{task_dir.name}/{name}: apply_after must be base or oracle"
            )
        if validation_mode == "verifier_only" and apply_after == "oracle":
            raise ContractError(
                f"{task_dir.name}/{name}: verifier_only controls cannot use apply_after=oracle"
            )
        patch_path = task_dir / "validation" / patch_name
        if patch_path.is_symlink() or patch_path.parent.is_symlink() or not patch_path.is_file():
            raise ContractError(f"{task_dir.name}/{name}: patch is missing")
        digest = hashlib.sha256(patch_path.read_bytes()).hexdigest()
        if digest != case.get("patch_sha256"):
            raise ContractError(f"{task_dir.name}/{name}: patch SHA-256 mismatch")
        names.add(name)
        declared.add(patch_name)

    patch_dir = task_dir / "validation"
    if schema.endswith(".v2"):
        patch_dir /= "patches"
    actual = {
        path.relative_to(task_dir / "validation").as_posix()
        for path in patch_dir.glob("*.patch")
    }
    if declared != actual:
        missing = sorted(actual - declared)
        stale = sorted(declared - actual)
        raise ContractError(
            f"{task_dir.name}: validation manifest mismatch; "
            f"missing={missing}, stale={stale}"
        )
    reviewed_replay_config(task_dir, manifest)
    return manifest


def inline_replay_bytes(reference: Any) -> bytes:
    """Serialize curator JSON inputs without a separate file for each case."""
    if (not isinstance(reference, dict) or set(reference) != {"content", "sha256"}
            or not isinstance(reference["content"], dict) or not reference["content"]):
        raise ContractError("Inline replay inputs require nonempty JSON content and sha256")
    content = (json.dumps(reference["content"], indent=2) + "\n").encode()
    if hashlib.sha256(content).hexdigest() != reference["sha256"]:
        raise ContractError("Changed inline reviewed replay input")
    return content


def reviewed_replay_config(task_dir: Path, manifest: dict[str, Any]) -> dict[str, Any] | None:
    """Validate curator-owned replay inputs; never infer an adapter from a solver."""
    if "reviewed_replay" not in manifest:
        return None
    config = manifest["reviewed_replay"]
    if not isinstance(config, dict) or set(config) != {"runner", "cases"}:
        raise ContractError(f"{task_dir.name}: invalid reviewed_replay declaration")
    if load_toml(task_dir / "task.toml").get("environment", {}).get("gpus", 0):
        raise ContractError("Reviewed replay CI supports CPU tasks only; GPU lease integration is required")

    def checked_file(reference: Any) -> Path:
        if not isinstance(reference, dict) or set(reference) != {"path", "sha256"}:
            raise ContractError("reviewed replay inputs require explicit path and sha256")
        name = reference["path"]
        parts = Path(name).parts if isinstance(name, str) else ()
        if (not isinstance(name, str) or len(parts) < 2 or parts[0] != "tools"
                or ".." in parts or "\\" in name or Path(name).as_posix() != name):
            raise ContractError(f"Unsafe reviewed replay input path: {name!r}")
        path = task_dir / "validation"
        if path.is_symlink():
            raise ContractError("Reviewed replay validation directory must not be a symlink")
        for part in parts:
            path /= part
            if path.is_symlink():
                raise ContractError(f"Reviewed replay input must not be a symlink: {name}")
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != reference["sha256"]:
            raise ContractError(f"Missing or changed reviewed replay input: {name}")
        return path

    checked_file(config["runner"])
    expected = {"base", *(case["name"] for case in manifest["cases"])}
    if task_validation_mode(task_dir, manifest) == "oracle":
        expected.add("oracle")
    if not isinstance(config["cases"], dict) or set(config["cases"]) != expected:
        raise ContractError("Reviewed replay profiles must exactly cover all declared CI cases")
    for name, inputs in config["cases"].items():
        if not isinstance(inputs, dict) or set(inputs) != {"binding", "scenario", "review_evidence"}:
            raise ContractError(f"{name}: explicit binding, scenario and review_evidence required")
        content = {}
        for role, reference in inputs.items():
            if role != "binding" and isinstance(reference, dict) and "content" in reference:
                content[role] = inline_replay_bytes(reference)
            else:
                content[role] = checked_file(reference).read_bytes()
        evidence = json.loads(content["review_evidence"])
        if not isinstance(evidence, dict) or not evidence:
            raise ContractError(f"{name}: reviewed replay evidence must be a nonempty object")
    return config


def task_validation_mode(task_dir: Path, manifest: dict[str, Any]) -> str:
    validation_mode = manifest.get("validation_mode", "oracle")
    if validation_mode not in ("oracle", "verifier_only"):
        raise ContractError(
            f"{task_dir.name}: unsupported validation/ci-cases.json validation_mode "
            f"{validation_mode!r}"
        )
    return validation_mode


def task_reward_type(task_dir: Path, manifest: dict[str, Any]) -> str:
    reward_type = manifest.get("reward_type", "binary")
    if type(reward_type) is not str or reward_type not in REWARD_TYPES:
        raise ContractError(
            f"{task_dir.name}: unsupported validation/ci-cases.json reward_type "
            f"{reward_type!r}; expected one of {', '.join(REWARD_TYPES)}"
        )
    return reward_type


def _parse_finite_reward(raw: Any, context: str, *, allow_string: bool = True) -> float:
    if isinstance(raw, bool):
        raise ContractError(f"{context} must not be a boolean: {raw!r}")
    if isinstance(raw, (int, float)):
        try:
            value = float(raw)
        except OverflowError as exc:
            raise ContractError(f"{context} must be finite (no overflow): {raw!r}") from exc
    elif allow_string and isinstance(raw, str):
        try:
            value = float(raw)
        except ValueError as exc:
            raise ContractError(f"{context} is not a valid float: {raw!r}") from exc
    else:
        raise ContractError(f"{context} is not numeric: {raw!r}")
    if not math.isfinite(value):
        raise ContractError(f"{context} must be finite (no NaN/Inf): {raw!r}")
    return 0.0 if value == 0.0 else value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


def _text(value: Any, label: str) -> str:
    _require(isinstance(value, str) and bool(value.strip()), f"{label} must be non-empty text")
    stripped = value.strip()
    _require(
        not re.fullmatch(r"<[^<>]+>", stripped)
        and stripped.upper() not in {"TODO", "TBD", "REPLACE_ME"},
        f"{label} contains an unfilled placeholder",
    )
    return value


def _project_config(config: dict[str, Any], slug: str, text: str) -> None:
    sections = [name for name in SECTION_ORDER if name and "." not in name]
    required_sections = [name for name in sections if name not in OPTIONAL_SECTIONS]
    allowed_root = set(KEY_ORDER[""]) | set(sections)
    _require(not config.keys() - allowed_root, f"unknown top-level keys: {sorted(config.keys() - allowed_root)}")
    _require(config.get("schema_version") == "1.4", "schema_version must be '1.4'")
    for section in required_sections:
        table = config.get(section)
        _require(isinstance(table, dict), f"[{section}] must be a table")
        allowed = set(KEY_ORDER[section])
        allowed -= {"authors", "docker_image", "environment_mode"}
        if section == "verifier":
            allowed.add("collect")
        _require(not table.keys() - allowed, f"unknown or forbidden [{section}] keys: {sorted(table.keys() - allowed)}")
    if "hardware_contract" in config:
        validate_hardware_contract(config, slug)

    _require(bool(re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)+", slug)), "task directory must use semantic lowercase kebab-case")
    _require(not re.search(r"(?:^|-)(?:pr|issue|candidate|instance)-[a-z0-9]+(?:-|$)", slug), "task directory must not contain a raw source ID")
    task = config["task"]
    _require(task.get("name") == f"ai-infra-bench/{slug}", f"[task].name must be ai-infra-bench/{slug}")
    _text(task.get("description"), "[task].description")
    keywords = task.get("keywords")
    _require(isinstance(keywords, list) and 1 <= len(keywords) <= 4, "keywords must contain the project and at most three topic tags")
    _require(all(isinstance(word, str) for word in keywords), "keywords must be strings")
    known_projects = project_keywords()
    _require(keywords[0] in known_projects, f"the first keyword must be the project ({' or '.join(known_projects)})")
    _require(len(set(keywords)) == len(keywords), "keywords must be unique")
    for word in keywords:
        _text(word, "keyword")
        _require(word == word.strip(), "keywords must not have surrounding whitespace")
        _require(not {"cpu", "gpu"} & set(re.findall(r"[a-z0-9]+", word.lower())), "keywords must not contain CPU/GPU tags")

    metadata = config["metadata"]
    _require(set(metadata) == set(KEY_ORDER["metadata"]), "metadata must contain domain, task_type, base_commit, and dependency_cutoff")
    _require(metadata.get("task_type") in TASK_TYPES, f"task_type must be one of {', '.join(TASK_TYPES)}")
    _require(isinstance(metadata.get("base_commit"), str) and bool(re.fullmatch(r"[0-9a-f]{40}", metadata["base_commit"])), "base_commit must be a full commit SHA")
    cutoff = metadata.get("dependency_cutoff")
    _require(isinstance(cutoff, str) and bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z", cutoff)), "dependency_cutoff must use YYYY-MM-DDTHH:MM:SSZ")
    try:
        datetime.fromisoformat(cutoff)
    except ValueError as exc:
        raise ContractError("dependency_cutoff must be a valid UTC date/time") from exc

    for section, fields in FIXED_CONFIG.items():
        for key, expected in fields.items():
            _require(config[section].get(key) == expected, f"[{section}].{key} must be {expected!r}")
    environment = config["environment"]
    _require(environment.get("os", "linux") == "linux", "environment.os must be linux")
    gpus = environment.get("gpus")
    _require(type(gpus) is int and gpus >= 0, "environment.gpus must be explicit and nonnegative")
    if gpus:
        supported_gpu_types = allowed_gpu_types()
        declared_gpu_types = environment.get("gpu_types")
        _require(
            isinstance(declared_gpu_types, list)
            and bool(declared_gpu_types)
            and all(item in supported_gpu_types for item in declared_gpu_types)
            and len(set(declared_gpu_types)) == len(declared_gpu_types),
            f"GPU tasks must declare unique gpu_types from {supported_gpu_types} "
            f"(set {RUNNER_CLASSES_OVERLAY_ENV} for local runner classes)",
        )
    else:
        _require("gpu_types" not in environment, "CPU tasks must omit gpu_types")
    _text(config["agent"].get("user"), "agent.user")
    _require(
        not _is_root_agent_user(config["agent"]["user"]) or slug in LEGACY_ROOT_AGENT_TASKS,
        f"{slug}: new tasks must use a non-root [agent].user "
        "(legacy root-agent allowlist tracked in #144)",
    )
    for section in ("environment", "agent", "verifier"):
        table = config[section]
        _require(table.get("network_mode", "no-network") == "no-network", f"[{section}] must preserve offline networking")
        if "user" in table:
            _text(table["user"], f"{section}.user")
        if "env" in table:
            _require(isinstance(table["env"], dict) and all(isinstance(k, str) and k and isinstance(v, str) for k, v in table["env"].items()), f"{section}.env must map names to strings")
        if "allowed_hosts" in table:
            _require(isinstance(table["allowed_hosts"], list) and all(isinstance(v, str) and v.strip() for v in table["allowed_hosts"]), f"{section}.allowed_hosts must be a list of host names")
    if "source" in config:
        _text(config["source"], "source")

    _require(config.get("artifacts") == [environment["workdir"]], "artifacts must archive the complete environment.workdir")
    hooks = config["verifier"].get("collect")
    _require(isinstance(hooks, list) and len(hooks) == 1 and isinstance(hooks[0], dict), "one standard verifier.collect hook is required")
    hook = hooks[0]
    _require(set(hook) == set(KEY_ORDER["verifier.collect"]), "collector must contain service, user, timeout_sec, and command")
    _require(hook["service"] == "main" and hook["timeout_sec"] == 300, "collector must use service main and timeout_sec = 300")
    _require(hook["user"] == config["agent"]["user"], "collector must run as the agent user")
    _require(hook["command"] == render_command(environment["workdir"], metadata["base_commit"]), "collector command is stale; run tools/sync_collect_hooks.py")
    _require(normalize_config(text) == text, "task.toml order/format is stale; run tools/normalize_task_configs.py")
    _require(updated_config(text) == text, "collector format is stale; run tools/sync_collect_hooks.py")


def _is_root_agent_user(user: str) -> bool:
    principal = user.strip().split(":", 1)[0].lower()
    return principal in {"root", "0"}


def _is_forbidden_artifact_path(rel_path: PurePath) -> bool:
    parts = rel_path.parts
    if any(part in FORBIDDEN_ARTIFACT_DIR_PARTS for part in parts):
        return True
    return bool(parts) and parts[-1].lower().endswith(".zip")


def _check_task_hygiene(task_dir: Path) -> None:
    violations: list[str] = []
    for root, dirnames, filenames in os.walk(task_dir, followlinks=False):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for name in sorted(dirnames):
            rel = (root_path / name).relative_to(task_dir)
            if _is_forbidden_artifact_path(rel):
                violations.append(rel.as_posix() + "/")
            else:
                kept_dirs.append(name)
        dirnames[:] = kept_dirs
        for name in sorted(filenames):
            rel = (root_path / name).relative_to(task_dir)
            if _is_forbidden_artifact_path(rel):
                violations.append(rel.as_posix())
    if violations:
        sample = ", ".join(sorted(violations)[:5])
        suffix = f" (+{len(violations) - 5} more)" if len(violations) > 5 else ""
        raise ContractError(
            f"{task_dir.name}: forbidden run/trajectory/zip artifact(s) under task directory "
            f"(store outside git, e.g. fork Release): {sample}{suffix}"
        )


def validate_repo_hygiene(repo_root: Path = REPO_ROOT) -> None:
    """Fail fast on tracked runs/, trajectories/, or *.zip archives anywhere in the repo."""
    tracked_paths: list[PurePath] | None = None
    if (repo_root / ".git").exists():
        try:
            result = subprocess.run(
                [
                    "git",
                    "-C",
                    str(repo_root),
                    "-c",
                    f"safe.directory={repo_root.resolve()}",
                    "ls-files",
                    "-z",
                ],
                check=False,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
            )
            if result.returncode == 0:
                tracked_paths = [
                    PurePosixPath(raw.decode("utf-8", errors="surrogateescape"))
                    for raw in result.stdout.split(b"\0")
                    if raw
                ]
        except OSError:
            tracked_paths = None

    violations: list[str] = []
    if tracked_paths is not None:
        for rel in tracked_paths:
            if _is_forbidden_artifact_path(rel):
                violations.append(rel.as_posix())
    else:
        for root, dirnames, filenames in os.walk(repo_root, followlinks=False):
            root_path = Path(root)
            kept_dirs: list[str] = []
            for name in sorted(dirnames):
                if name in {".git", "node_modules"}:
                    continue
                rel = (root_path / name).relative_to(repo_root)
                if _is_forbidden_artifact_path(rel):
                    violations.append(rel.as_posix() + "/")
                else:
                    kept_dirs.append(name)
            dirnames[:] = kept_dirs
            for name in sorted(filenames):
                rel = (root_path / name).relative_to(repo_root)
                if _is_forbidden_artifact_path(rel):
                    violations.append(rel.as_posix())

    if violations:
        sample = ", ".join(sorted(violations)[:5])
        suffix = f" (+{len(violations) - 5} more)" if len(violations) > 5 else ""
        raise ContractError(
            "repository contains forbidden run/trajectory/zip artifact(s) "
            f"(store outside git, e.g. fork Release): {sample}{suffix}"
        )


def validate_task(task_dir: Path) -> None:
    """Shared source-task checks for the CLI, Skill audit, and CI."""
    try:
        config, _ = task_contract(task_dir)
        _project_config(config, task_dir.name, (task_dir / "task.toml").read_text())
        _check_task_hygiene(task_dir)
        manifest = validation_manifest(task_dir)
        mode = task_validation_mode(task_dir, manifest)
        required = list(REQUIRED_FILES)
        if mode == "oracle":
            required += ["solution/oracle.patch", "solution/solve.sh"]
        missing = [name for name in required if not (task_dir / name).is_file()]
        _require(not missing, f"required task files are missing: {missing}")
        locks = [name for name in DEPENDENCY_LOCKS if (task_dir / name).is_file()]
        _require(len(locks) == 1, f"exactly one dependency lock is required ({' or '.join(DEPENDENCY_LOCKS)}), found {locks}")
        _text((task_dir / "instruction.md").read_text(), "instruction.md")

        environment = task_dir / "environment"
        image_path = environment / "image-manifest.json"
        image_text = image_path.read_text()
        image = json.loads(image_text)
        check_file_hashes(image, environment)
        _require(json.dumps(normalize_manifest(image), ensure_ascii=False, indent=2) + "\n" == image_text, "image manifest format is stale; run tools/normalize_image_manifests.py")
        lock = json.loads((environment / "lock/manifest.json").read_text())
        _require(isinstance(lock, dict), "lock manifest must be an object")
        for key in ("base_commit", "dependency_cutoff"):
            _require(lock.get(key) == config["metadata"][key], f"lock manifest has the wrong {key}")
        output = lock.get("output")
        _require(isinstance(output, dict), "lock manifest must record output.path and output.sha256")
        relative = output.get("path")
        _require(isinstance(relative, str) and relative and not Path(relative).is_absolute() and ".." not in Path(relative).parts and not any(c in relative for c in "\r\n\0"), "lock manifest output.path must be task-relative")
        path = task_dir / relative
        _require(path.resolve().is_relative_to(task_dir.resolve()) and path.is_file(), "lock manifest output is missing or escapes the task")
        _require(isinstance(output.get("sha256"), str) and bool(re.fullmatch(r"[0-9a-f]{64}", output["sha256"])), "lock manifest output.sha256 must be a SHA-256")
        _require(hashlib.sha256(path.read_bytes()).hexdigest() == output["sha256"], "lock manifest output hash is stale")
        check_embedded_requirements(
            environment / "Dockerfile",
            environment / "lock/requirements.txt",
        )

        # Keep the existing release-layout checks in the shared entry point.
        _require(manifest["schema_version"] == "ai_infra_bench_validation_cases.v2", "release tasks must use the v2 validation manifest")
        validation = task_dir / "validation"
        _require({p.name for p in validation.iterdir()} <= {"ci-cases.json", "patches", "tools"}, "validation may contain only ci-cases.json, patches, and tools")
        for path in validation.rglob("*"):
            _require("history" not in path.relative_to(validation).parts and path.suffix not in {".md", ".log", ".zip", ".gz"}, f"historical validation artifact must live outside the task: {path.name}")
            if path.is_file() and path.suffix == ".py":
                compile(path.read_text(), str(path), "exec")
    except ContractError:
        raise
    except (OSError, ValueError, SyntaxError) as exc:
        raise ContractError(f"{task_dir.name}: invalid task artifact: {exc}") from exc


def changed_tasks(base: str, head: str) -> list[Path]:
    changed = run("git", "diff", "--name-only", base, head).stdout.splitlines()
    selected: set[str] = set()
    for raw in changed:
        path = raw.strip("/")
        parts = path.split("/")
        if len(parts) >= 3 and parts[0] == "tasks":
            selected.add(parts[1])

    for name in sorted(selected):
        base_task = subprocess.run(
            ["git", "cat-file", "-e", f"{base}:tasks/{name}/task.toml"],
            cwd=REPO_ROOT,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        head_task = subprocess.run(
            ["git", "cat-file", "-e", f"{head}:tasks/{name}/task.toml"],
            cwd=REPO_ROOT,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        archived_head_task = subprocess.run(
            ["git", "cat-file", "-e", f"{head}:archived_tasks/{name}/task.toml"],
            cwd=REPO_ROOT,
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0
        if base_task and not head_task and not archived_head_task:
            raise ContractError(
                f"{name}: task deletion requires a separate approved removal process"
            )

    return [
        TASKS_DIR / name
        for name in sorted(selected)
        if (TASKS_DIR / name / "task.toml").is_file()
    ]


def matrix_entry(task_dir: Path, mode: str) -> dict[str, Any]:
    config, runner = task_contract(task_dir)
    validation_manifest(task_dir)
    gpus = config["environment"].get("gpus", 0)
    if mode == "manual":
        approval_environment = "manual-task-validation"
    elif gpus == 0:
        approval_environment = "automatic-task-validation"
    else:
        approval_environment = "task-validation"
    entry = {
        "task": task_dir.name,
        "gpus": gpus,
        "gpu_types": config["environment"].get("gpu_types", []),
        "runs_on": runner["github_labels"],
        "platform": runner["platform"],
        "data_proxy_url": runner.get("data_proxy_url", ""),
        "approval_environment": approval_environment,
        "timeout_minutes": 120 if gpus == 0 else 240,
    }
    if gpus > 0:
        entry["device_backend"] = runner.get("device_backend", "nvidia")
    return entry


def command_discover(args: argparse.Namespace) -> None:
    if args.mode == "pr":
        if not args.base or not args.head:
            raise ContractError("PR discovery requires --base and --head")
        selected = changed_tasks(args.base, args.head)
        mode = "pr"
    else:
        requested = [item.strip() for item in args.tasks.split(",") if item.strip()]
        if not requested or requested == ["all"]:
            selected = task_dirs()
        else:
            selected = [TASKS_DIR / item for item in requested]
            missing = [path.name for path in selected if not (path / "task.toml").is_file()]
            if missing:
                raise ContractError(f"unknown tasks: {missing}")
        mode = "manual"

    entries = [matrix_entry(path, mode) for path in selected]
    print(json.dumps(entries, separators=(",", ":")))


def environment_key(task_dir: Path, target_platform: str) -> str:
    environment = task_dir / "environment"
    if not environment.is_dir():
        raise ContractError(f"{task_dir.name}: environment directory is missing")
    digest = hashlib.sha256()
    digest.update(b"ai-infra-bench-environment-v2\0")
    digest.update(target_platform.encode())
    digest.update(b"\0")

    entries = []
    for path in environment.rglob("*"):
        rel = path.relative_to(environment)
        if (
            path.name in ENV_HASH_EXCLUDES
            or "__pycache__" in rel.parts
            or any(part.startswith(".") and part != ".dockerignore" for part in rel.parts)
        ):
            continue
        entries.append((rel.as_posix(), path))
    for rel, path in sorted(entries):
        metadata = path.lstat()
        digest.update(rel.encode())
        digest.update(b"\0")
        digest.update(f"{stat.S_IMODE(metadata.st_mode):04o}".encode())
        digest.update(b"\0")
        if path.is_symlink():
            digest.update(b"symlink\0")
            digest.update(os.readlink(path).encode())
        elif path.is_file():
            digest.update(b"file\0")
            digest.update(path.read_bytes())
        elif path.is_dir():
            digest.update(b"directory\0")
        else:
            raise ContractError(f"{task_dir.name}: unsupported environment entry {rel}")
        digest.update(b"\0")
    return digest.hexdigest()


def command_env_key(args: argparse.Namespace) -> None:
    task_dir = TASKS_DIR / args.task
    validate_task(task_dir)
    print(environment_key(task_dir, args.platform))


def inject_docker_image(task_file: Path, image: str) -> None:
    lines = task_file.read_text().splitlines()
    output: list[str] = []
    in_environment = False
    found_environment = False
    inserted = False
    for line in lines:
        if re.fullmatch(r"\[environment\]", line.strip()):
            in_environment = True
            found_environment = True
            output.append(line)
            output.append(f'docker_image = "{image}"')
            inserted = True
            continue
        if line.startswith("[") and line.endswith("]"):
            in_environment = False
        if in_environment and re.match(r"\s*docker_image\s*=", line):
            continue
        output.append(line)
    if not found_environment or not inserted:
        raise ContractError(f"{task_file}: missing [environment] section")
    task_file.write_text("\n".join(output) + "\n")


def prepare_case(task_dir: Path, image: str, case_name: str, output: Path) -> str:
    if output.exists():
        shutil.rmtree(output)
    shutil.copytree(task_dir, output)
    inject_docker_image(output / "task.toml", image)
    # Shared verifiers already see the candidate checkout. Separate verifiers
    # receive their candidate inputs through artifacts, so preserve that transfer.
    task_file = output / "task.toml"
    text = task_file.read_text()
    expected = tomllib.loads(text)
    if expected.get("artifacts") and expected.get("verifier", {}).get("environment_mode") != "separate":
        expected["artifacts"] = []
        updated = re.sub(r"(?m)^artifacts[ \t]*=.*$", "artifacts = []", text, count=1)
        if tomllib.loads(updated) != expected:
            raise ContractError(f"{task_file}: expected a normalized root artifacts field")
        task_file.write_text(updated)

    if case_name == "base":
        return "nop"
    if case_name == "oracle":
        return "oracle"

    manifest = validation_manifest(task_dir)
    case = next((item for item in manifest["cases"] if item["name"] == case_name), None)
    if case is None:
        raise ContractError(f"{task_dir.name}: unknown validation case {case_name}")

    solution = output / "solution"
    patch_source = task_dir / "validation" / case["patch"]
    apply_after = case.get("apply_after", "base")
    shutil.rmtree(solution, ignore_errors=True)
    solution.mkdir()

    script = ["#!/usr/bin/env bash", "set -euo pipefail"]
    if apply_after == "oracle":
        # The Golden Oracle solve.sh may reference its sibling files with
        # absolute paths rooted at /solution (e.g. `git apply /solution/fix.patch`).
        # We therefore keep the Oracle solution flat at the /solution root rather
        # than nesting it under /solution/oracle, rename its entrypoint to
        # oracle-solve.sh, and drive it from a generated wrapper. Nesting would
        # break those absolute paths and silently apply nothing (agent exits 128,
        # verifier sees base state) — a HARNESS_INVALID result, not a real signal.
        oracle_src = task_dir / "solution"
        # Fail-closed on any name that our wrapper reserves: the generated
        # wrapper (solve.sh), the renamed Oracle entrypoint (oracle-solve.sh),
        # and the control patch (ci-case.patch) must not already exist in the
        # Oracle solution, or the flat copy would clobber / be clobbered.
        reserved = {"solve.sh", "oracle-solve.sh", "ci-case.patch"}
        conflicts = sorted(
            child.name
            for child in oracle_src.iterdir()
            if child.name in (reserved - {"solve.sh"})
        )
        if conflicts:
            raise ContractError(
                f"{task_dir.name}: Oracle solution contains reserved name(s) "
                f"{conflicts} that collide with prepared apply_after=oracle layout"
            )
        oracle_entry = oracle_src / "solve.sh"
        if not oracle_entry.is_file():
            raise ContractError(
                f"{task_dir.name}: Oracle solution has no solve.sh entrypoint"
            )
        for child in oracle_src.iterdir():
            dest_name = "oracle-solve.sh" if child.name == "solve.sh" else child.name
            dest = solution / dest_name
            if child.is_dir():
                shutil.copytree(child, dest)
            else:
                shutil.copy2(child, dest)
        (solution / "oracle-solve.sh").chmod(0o755)
        script.append("bash /solution/oracle-solve.sh")

    shutil.copy2(patch_source, solution / "ci-case.patch")
    script.extend(
        [
            "git apply --check /solution/ci-case.patch",
            "git apply /solution/ci-case.patch",
        ]
    )
    solve = solution / "solve.sh"
    solve.write_text("\n".join(script) + "\n")
    solve.chmod(0o755)
    return "oracle"


def command_prepare_case(args: argparse.Namespace) -> None:
    task_dir = TASKS_DIR / args.task
    validate_task(task_dir)
    agent = prepare_case(task_dir, args.image, args.case, Path(args.output))
    print(agent)


def result_reward(result_path: Path) -> tuple[int, int, list[float]]:
    """Parse Harbor result.json and extract trial counts + per-trial rewards.

    Harbor 0.22.0+ schema (preferred):
        stats.evals[*].reward_stats.reward: dict[str, list[str]]
            reward value -> trial ID list mapping

    Legacy schema (fallback, only if reward_stats completely absent):
        stats.evals[*].metrics[*].reward: float (single reward per eval)

    Fail-closed on any structural anomaly, non-numeric reward, duplicate trial
    ID, or mismatch between reward_stats trial count and n_completed_trials.
    """
    result = json.loads(result_path.read_text())
    stats = result.get("stats", {})

    completed = stats.get("n_completed_trials")
    errored = stats.get("n_errored_trials")
    if not isinstance(completed, int) or not isinstance(errored, int):
        raise ContractError(
            f"result_reward: n_completed_trials={completed!r} or "
            f"n_errored_trials={errored!r} is not an integer"
        )

    evals = stats.get("evals", {})
    if not isinstance(evals, dict):
        raise ContractError(f"result_reward: stats.evals is not a dict: {type(evals)}")

    has_reward_stats = any(
        isinstance(ev, dict) and isinstance(ev.get("reward_stats"), dict)
        for ev in evals.values()
    )

    rewards: list[float] = []
    seen_trial_ids: set[str] = set()

    if has_reward_stats:
        for eval_name, evaluation in evals.items():
            if not isinstance(evaluation, dict):
                raise ContractError(
                    f"result_reward: evals[{eval_name!r}] is not a dict: "
                    f"{type(evaluation)}"
                )
            reward_stats = evaluation.get("reward_stats")
            if not isinstance(reward_stats, dict):
                raise ContractError(
                    f"result_reward: evals[{eval_name!r}].reward_stats is not a "
                    f"dict: {type(reward_stats)}"
                )
            reward_map = reward_stats.get("reward")
            if not isinstance(reward_map, dict):
                raise ContractError(
                    f"result_reward: evals[{eval_name!r}].reward_stats.reward is "
                    f"not a dict: {type(reward_map)}"
                )
            for reward_str, trial_ids in reward_map.items():
                reward_value = _parse_finite_reward(
                    reward_str,
                    f"result_reward: evals[{eval_name!r}].reward_stats.reward key",
                    allow_string=True,
                )
                if not isinstance(trial_ids, list):
                    raise ContractError(
                        f"result_reward: evals[{eval_name!r}].reward_stats."
                        f"reward[{reward_str!r}] is not a list: {type(trial_ids)}"
                    )
                for trial_id in trial_ids:
                    if not isinstance(trial_id, str):
                        raise ContractError(
                            f"result_reward: trial ID {trial_id!r} in "
                            f"evals[{eval_name!r}].reward_stats.reward"
                            f"[{reward_str!r}] is not a string"
                        )
                    if trial_id in seen_trial_ids:
                        raise ContractError(
                            f"result_reward: duplicate trial ID {trial_id!r} in "
                            f"reward_stats"
                        )
                    seen_trial_ids.add(trial_id)
                    rewards.append(reward_value)
        if len(rewards) != completed:
            raise ContractError(
                f"result_reward: reward_stats reports {len(rewards)} trials, but "
                f"n_completed_trials={completed}"
            )
    else:
        for eval_name, evaluation in evals.items():
            if not isinstance(evaluation, dict):
                raise ContractError(
                    f"result_reward: evals[{eval_name!r}] is not a dict: "
                    f"{type(evaluation)}"
                )
            metrics = evaluation.get("metrics", [])
            if not isinstance(metrics, list):
                raise ContractError(
                    f"result_reward: evals[{eval_name!r}].metrics is not a list: "
                    f"{type(metrics)}"
                )
            for metric in metrics:
                if not isinstance(metric, dict):
                    raise ContractError(
                        f"result_reward: metric in evals[{eval_name!r}].metrics is "
                        f"not a dict: {type(metric)}"
                    )
                if "reward" in metric:
                    reward_value = _parse_finite_reward(
                        metric["reward"],
                        f"result_reward: evals[{eval_name!r}].metrics[*].reward",
                        allow_string=False,
                    )
                    rewards.append(reward_value)

    return completed, errored, rewards


def print_verifier_failure_logs(job_dir: Path) -> None:
    root = job_dir.resolve()
    logs = [path for path in sorted(job_dir.glob("*/verifier/test-stdout.txt"))
            if not path.is_symlink() and path.resolve().is_relative_to(root)]
    if not logs:
        return
    # Verifier output is diagnostic text, never GitHub Actions commands.
    token = uuid.uuid4().hex if os.environ.get("GITHUB_ACTIONS") == "true" else None
    if token:
        print(f"::stop-commands::{token}")
    try:
        for path in logs:
            print(f"Verifier output (last 64 KiB): {path.relative_to(job_dir)}")
            try:
                with path.open("rb") as stream:
                    stream.seek(0, os.SEEK_END)
                    stream.seek(max(0, stream.tell() - 65536))
                    print(stream.read(65536).decode("utf-8", errors="replace"))
            except OSError as exc:
                print(f"Unable to read verifier output: {exc}")
    finally:
        if token:
            print(f"::{token}::")


def _load_json_no_duplicate_keys(raw_text: str, context: str) -> Any:
    def _reject_duplicates(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {}
        for key, value in pairs:
            if key in result:
                raise ContractError(f"{context}: duplicate JSON key {key!r}")
            result[key] = value
        return result

    return json.loads(raw_text, object_pairs_hook=_reject_duplicates)


def verify_reward_artifacts(
    job_dir: Path,
    reported_rewards: list[float],
    *,
    reward_type: str = "binary",
) -> None:
    """Verify host-readable permissions and parity for verifier reward.json / reward.txt."""
    if not job_dir.is_dir():
        return
    verifier_entries = sorted(job_dir.glob("*/verifier"))
    for verifier_dir in verifier_entries:
        if verifier_dir.is_symlink():
            raise ContractError(f"verifier directory must not be a symlink: {verifier_dir}")
        if not verifier_dir.is_dir():
            continue
        reward_json_path = verifier_dir / "reward.json"
        reward_txt_path = verifier_dir / "reward.txt"
        has_json = os.path.lexists(reward_json_path)
        has_txt = os.path.lexists(reward_txt_path)
        if not has_json and not has_txt:
            continue

        json_val: float | None = None
        txt_val: float | None = None

        for label, artifact, present in (
            ("reward.json", reward_json_path, has_json),
            ("reward.txt", reward_txt_path, has_txt),
        ):
            if not present:
                continue
            try:
                info = artifact.lstat()
            except OSError as exc:
                raise ContractError(f"unable to stat verifier {label}: {exc}") from exc
            if stat.S_ISLNK(info.st_mode):
                raise ContractError(f"verifier {label} must not be a symlink: {artifact}")
            if not stat.S_ISREG(info.st_mode):
                raise ContractError(f"verifier {label} must be a regular file: {artifact}")
            if info.st_nlink > 1:
                raise ContractError(
                    f"verifier {label} must not be hardlinked (nlink={info.st_nlink}): {artifact}"
                )
            mode = stat.S_IMODE(info.st_mode)
            if not (mode & stat.S_IROTH):
                raise ContractError(
                    f"verifier {label} must be host-readable (0644), got mode {mode:04o}: {artifact}"
                )
            if mode & (stat.S_IWOTH | stat.S_ISUID | stat.S_ISGID | stat.S_ISVTX):
                raise ContractError(
                    f"verifier {label} has unsafe permissions {mode:04o} (expected 0644): {artifact}"
                )

        if has_json:
            try:
                raw_json = reward_json_path.read_text(encoding="utf-8")
                payload = _load_json_no_duplicate_keys(raw_json, str(reward_json_path))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ContractError(f"unable to parse verifier reward.json: {exc}") from exc
            if not isinstance(payload, dict) or "reward" not in payload:
                raise ContractError(f"verifier reward.json must be an object with 'reward': {reward_json_path}")
            json_val = _parse_finite_reward(
                payload["reward"], f"{reward_json_path}: reward", allow_string=False
            )
            if reward_type == "rubric" and not (0.0 <= json_val <= 1.0):
                raise ContractError(
                    f"verifier rubric reward.json score must be in [0.0, 1.0], got {json_val!r}"
                )
            if "rubric" in payload:
                rubric = payload["rubric"]
                if not isinstance(rubric, dict) or not rubric:
                    raise ContractError("verifier reward.json 'rubric' must be a non-empty object")
                for sub_key, sub_val in rubric.items():
                    if not isinstance(sub_key, str) or not sub_key.strip():
                        raise ContractError("verifier reward.json rubric keys must be non-empty strings")
                    sub_score = _parse_finite_reward(
                        sub_val, f"{reward_json_path}: rubric[{sub_key!r}]", allow_string=False
                    )
                    if not (0.0 <= sub_score <= 1.0):
                        raise ContractError(
                            f"verifier reward.json rubric[{sub_key!r}] must be in [0.0, 1.0], got {sub_score!r}"
                        )

        if has_txt:
            try:
                raw_txt = reward_txt_path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError) as exc:
                raise ContractError(f"unable to read verifier reward.txt as UTF-8: {exc}") from exc
            if "_" in raw_txt:
                raise ContractError(
                    f"verifier reward.txt must not use underscore numeric separators: {raw_txt!r}"
                )
            txt_val = _parse_finite_reward(raw_txt, f"{reward_txt_path}", allow_string=True)
            if reward_type == "rubric" and not (0.0 <= txt_val <= 1.0):
                raise ContractError(
                    f"verifier rubric reward.txt score must be in [0.0, 1.0], got {txt_val!r}"
                )

        if json_val is not None and txt_val is not None:
            if not math.isclose(json_val, txt_val, rel_tol=0.0, abs_tol=1e-9):
                raise ContractError(
                    f"verifier reward parity mismatch in {verifier_dir}: "
                    f"reward.json={json_val!r} != reward.txt={txt_val!r}"
                )

        artifact_val = json_val if json_val is not None else txt_val
        if artifact_val is not None and len(reported_rewards) == 1:
            if not math.isclose(artifact_val, reported_rewards[0], rel_tol=0.0, abs_tol=1e-9):
                raise ContractError(
                    f"verifier reward artifact ({artifact_val!r}) does not match "
                    f"result.json reward ({reported_rewards[0]!r})"
                )


def command_check_result(args: argparse.Namespace) -> None:
    result_path = Path(args.result)
    # Harbor 0.22's OracleAgent records a nonzero solve.sh exit here without
    # raising a trial exception. The verifier can still grade unchanged Base
    # or a partially applied Oracle, so a matching reward is insufficient.
    for status in sorted(result_path.parent.glob("*/agent/exit-code.txt")):
        if any(path.is_symlink() for path in (status, status.parent, status.parent.parent)):
            raise ContractError(f"Oracle exit status must not follow symlinks: {status}")
        try:
            info = status.stat()
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= 32:
                raise ContractError(f"Invalid Oracle exit status: {status}")
            raw = status.read_text().strip()
        except (OSError, UnicodeError) as exc:
            raise ContractError(f"Unable to read Oracle exit status: {status}") from exc
        if not re.fullmatch(r"-?[0-9]+", raw):
            raise ContractError(f"Invalid Oracle exit status: {status}")
        if int(raw) != 0:
            raise ContractError(
                f"Oracle execution failed with exit code {raw}; "
                f"see {status.parent / 'oracle.txt'}"
            )
    completed, errored, rewards = result_reward(result_path)
    reward_type = getattr(args, "reward_type", "binary")
    if reward_type not in REWARD_TYPES:
        raise ContractError(f"unsupported reward_type: {reward_type!r}")
    verify_reward_artifacts(result_path.parent, rewards, reward_type=reward_type)
    raw_tolerance = getattr(args, "reward_tolerance", None)
    if reward_type == "binary":
        if raw_tolerance is not None:
            raise ContractError("--reward-tolerance is only valid with --reward-type float or rubric")
        raw_expected = args.expected_reward
        if isinstance(raw_expected, bool):
            raise ContractError(f"binary expected_reward must be 0 or 1, got {raw_expected!r}")
        if isinstance(raw_expected, int) and raw_expected in (0, 1):
            expected = float(raw_expected)
        elif isinstance(raw_expected, str) and raw_expected in ("0", "1"):
            expected = float(int(raw_expected))
        else:
            raise ContractError(f"binary expected_reward must be 0 or 1, got {raw_expected!r}")
        matched = completed == 1 and errored == 0 and rewards == [expected]
        summary: dict[str, Any] = {"completed": completed, "errored": errored, "rewards": rewards}
    else:
        expected = _parse_finite_reward(
            args.expected_reward, "--expected-reward", allow_string=True
        )
        if not (0.0 <= expected <= 1.0):
            raise ContractError(f"{reward_type} expected_reward must be in [0.0, 1.0]: {expected!r}")
        tolerance = (
            0.0
            if raw_tolerance is None
            else _parse_finite_reward(raw_tolerance, "--reward-tolerance", allow_string=True)
        )
        if tolerance < 0.0:
            raise ContractError(f"--reward-tolerance must be non-negative: {tolerance!r}")
        matched = (
            completed == 1
            and errored == 0
            and len(rewards) == 1
            and 0.0 <= rewards[0] <= 1.0
            and math.isclose(rewards[0], expected, rel_tol=0.0, abs_tol=tolerance)
        )
        summary = {
            "completed": completed,
            "errored": errored,
            "rewards": rewards,
            "reward_type": reward_type,
        }
    if not matched:
        print_verifier_failure_logs(Path(args.result).parent)
        raise ContractError(
            f"unexpected Harbor result: completed={completed}, errored={errored}, "
            f"rewards={rewards}, expected={[expected]}"
        )
    print(json.dumps(summary))


def _parse_npu_smi_devices(output: str) -> list[str]:
    """Parse compute NPU rows from `npu-smi info -m` (skips headers and MCU rows)."""
    devices: list[str] = []
    for line in output.splitlines():
        match = re.match(r"^\s*\d+\s+\d+\s+\d+\s+(.+?)\s*$", line)
        if match:
            devices.append(match.group(1))
    return devices


def command_hardware_check(args: argparse.Namespace) -> None:
    task_dir = TASKS_DIR / args.task
    config, runner = task_contract(task_dir)
    environment = config["environment"]
    required = environment.get("gpus", 0)
    gpu_types = environment.get("gpu_types", [])
    target_platform = runner["platform"]
    expected_arches = SUPPORTED_RUNNER_PLATFORMS[target_platform]
    machine = platform.machine().lower()
    if machine not in expected_arches:
        raise ContractError(
            f"{task_dir.name}: runner architecture is {machine}, "
            f"expected one of {expected_arches} for platform {target_platform}"
        )
    if required == 0:
        print(json.dumps({"architecture": machine, "gpus": 0}))
        return

    backend = runner.get("device_backend", "nvidia")
    if backend == "ascend":
        output = subprocess.run(
            ["npu-smi", "info", "-m"],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout
        devices = _parse_npu_smi_devices(output)
        if len(devices) < required:
            raise ContractError(
                f"{task_dir.name}: requires {required} Ascend NPU devices "
                f"for types {gpu_types or runner['gpu_types']}, found {len(devices)} ({devices})"
            )
        print(
            json.dumps(
                {
                    "architecture": machine,
                    "device_backend": "ascend",
                    "gpus": required,
                    "gpu_types": gpu_types,
                    "visible_devices": devices,
                }
            )
        )
        return

    query = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    ).stdout.splitlines()
    matching = [
        name for name in query
        if any(gpu_type_matches(name, supported) for supported in runner["gpu_types"])
        and (not gpu_types or any(gpu_type_matches(name, requested) for requested in gpu_types))
    ]
    if len(matching) < required:
        raise ContractError(
            f"{task_dir.name}: requires {required} GPUs with types {gpu_types or runner['gpu_types']}, "
            f"found {matching}"
        )
    print(
        json.dumps(
            {
                "architecture": machine,
                "gpus": required,
                "gpu_types": gpu_types,
                "visible_gpus": query,
            }
        )
    )


def command_runner_classes(args: argparse.Namespace) -> None:
    overlay_raw = os.environ.get(RUNNER_CLASSES_OVERLAY_ENV, "").strip() or None
    print(
        json.dumps(
            {
                "schema_version": "ai_infra_bench_runner_classes.v1",
                "overlay": overlay_raw,
                "accelerators": load_runner_classes(),
            },
            indent=2,
        )
    )


def command_cases(args: argparse.Namespace) -> None:
    task_dir = TASKS_DIR / args.task
    task_contract(task_dir)
    manifest = validation_manifest(task_dir)
    validation_mode = task_validation_mode(task_dir, manifest)
    reward_type = task_reward_type(task_dir, manifest)
    if reward_type in ("float", "rubric"):
        oracle_expected, oracle_tol = _validate_oracle_float_contract(
            task_dir, manifest, validation_mode, reward_type
        )
        cases: list[dict[str, Any]] = [
            {"name": "base", "expected_reward": 0.0, "reward_type": reward_type}
        ]
        if validation_mode == "oracle":
            oracle_case: dict[str, Any] = {
                "name": "oracle",
                "expected_reward": oracle_expected,
                "reward_type": reward_type,
            }
            if oracle_tol is not None:
                oracle_case["reward_tolerance"] = oracle_tol
            cases.append(oracle_case)
        for item in manifest["cases"]:
            entry: dict[str, Any] = {
                "name": item["name"],
                "expected_reward": float(item["expected_reward"]),
                "reward_type": reward_type,
            }
            if "reward_tolerance" in item:
                entry["reward_tolerance"] = float(item["reward_tolerance"])
            cases.append(entry)
    else:
        cases = [{"name": "base", "expected_reward": 0}]
        if validation_mode == "oracle":
            cases.append({"name": "oracle", "expected_reward": 1})
        cases.extend(
            {"name": item["name"], "expected_reward": item["expected_reward"]}
            for item in manifest["cases"]
        )
    selection = getattr(args, "filter", None)
    if selection is not None:
        names = selection.split(",")
        available = {case["name"] for case in cases}
        if not names or any(not name or name not in available for name in names) or len(names) != len(set(names)):
            raise ContractError("Case filter must contain distinct declared case names")
        cases = [case for case in cases if case["name"] in names]
    if "reviewed_replay" in manifest:
        for case in cases:
            case["reviewed_replay"] = True
    print(json.dumps(cases, separators=(",", ":")))


def command_run_reviewed_case(args: argparse.Namespace) -> None:
    task_dir = TASKS_DIR / args.task
    validate_task(task_dir)
    manifest = validation_manifest(task_dir)
    replay = reviewed_replay_config(task_dir, manifest)
    if replay is None or args.case not in replay["cases"]:
        raise ContractError("No explicit reviewed replay profile for this CI case")
    config = load_toml(task_dir / "task.toml")
    if config["environment"].get("gpus", 0):
        raise ContractError("Reviewed replay CI currently supports the Docker CPU path only")
    if task_reward_type(task_dir, manifest) != "binary":
        raise ContractError("Reviewed replay CI supports binary rewards only")
    if not re.fullmatch(r"sha256:[0-9a-f]{64}", args.image):
        raise ContractError("Reviewed replay requires an immutable local image ID")
    output = Path(args.output).absolute()
    selected = replay["cases"][args.case]
    validation = task_dir / "validation"
    command = [sys.executable, "-I", str(validation / replay["runner"]["path"]),
               "--task", str(task_dir), "--image", args.image, "--output", str(output),
               "--profile-id", "ci-" + hashlib.sha256(f"{args.task}/{args.case}".encode()).hexdigest()[:24],
               "--binding", str(validation / selected["binding"]["path"]),
               "--cpus", "limit", "--memory", "limit", "--no-artifacts", "--delete"]
    if args.override_cpus is not None:
        if args.override_cpus <= 0:
            raise ContractError("CPU override must be positive")
        command += ["--override-cpus", str(args.override_cpus)]
    if args.case in {"base", "oracle"}:
        command.append("--" + args.case)
        expected_reward = 0 if args.case == "base" else 1
    else:
        case = next(case for case in manifest["cases"] if case["name"] == args.case)
        command += ["--submission", str(validation / case["patch"])]
        if case.get("apply_after", "base") == "oracle":
            command.append("--after-oracle")
        expected_reward = case["expected_reward"]
    # Task-owned runners are explicit curator inputs, never candidate workspace
    # code. The existing Harbor reward checker remains authoritative in CI.
    with tempfile.TemporaryDirectory(prefix="reviewed-replay-inputs-") as temporary:
        for role in ("scenario", "review_evidence"):
            reference = selected[role]
            if "content" in reference:
                path = Path(temporary) / (role + ".json")
                path.write_bytes(inline_replay_bytes(reference))
            else:
                path = validation / reference["path"]
            command += ["--" + role.replace("_", "-"), str(path)]
        subprocess.run(command, cwd=REPO_ROOT, check=True)
    job_dir = output / "jobs" / "reviewed-replay"
    command_check_result(argparse.Namespace(result=str(job_dir / "result.json"),
                                           expected_reward=expected_reward))
    shutil.copy2(output / "task" / "task.toml", job_dir / "prepared-task.toml")


def command_image_check(args: argparse.Namespace) -> None:
    task_dir = TASKS_DIR / args.task
    config, _ = task_contract(task_dir)
    inspect = json.loads(
        subprocess.run(
            ["docker", "image", "inspect", args.image],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        ).stdout
    )[0]
    expected_head = config.get("metadata", {}).get("base_commit")
    workdir = config["environment"]["workdir"]
    audit_script = f"""
set -euo pipefail
for path in /tests /solution /validation; do
  test ! -e "$path"
done
cd {shlex.quote(workdir)}
# The image may run as root while its checkout belongs to the agent. Trust
# only this curator-declared checkout for these read-only audit commands.
git() {{ command git -c safe.directory={shlex.quote(workdir)} "$@"; }}
test "$(git rev-parse HEAD)" = {shlex.quote(str(expected_head))}
test -z "$(git remote)"
test -z "$(git rev-list --all --not {shlex.quote(str(expected_head))})"
test ! -e .git/logs
test -z "$(git status --porcelain)"
test -z "$(git fsck --full --no-reflogs --unreachable --no-progress 2>/dev/null)"
"""
    subprocess.run(
        [
            "docker",
            "run",
            "--rm",
            "--network=none",
            args.image,
            "bash",
            "-lc",
            audit_script,
        ],
        check=True,
    )

    print(
        json.dumps(
            {
                "image": args.image,
                "image_id": inspect.get("Id"),
                "base_commit": expected_head,
            }
        )
    )


def command_validate(args: argparse.Namespace) -> None:
    if not args.tasks:
        validate_repo_hygiene(REPO_ROOT)
    targets = task_dirs() if not args.tasks else [TASKS_DIR / item for item in args.tasks]
    for target in targets:
        validate_task(target)
        print(f"OK {target.name}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    discover = subparsers.add_parser("discover")
    discover.add_argument("--mode", choices=("manual", "pr"), required=True)
    discover.add_argument("--base")
    discover.add_argument("--head")
    discover.add_argument("--tasks", default="all")
    discover.set_defaults(func=command_discover)

    env_key = subparsers.add_parser("env-key")
    env_key.add_argument("--task", required=True)
    env_key.add_argument("--platform", required=True)
    env_key.set_defaults(func=command_env_key)

    prepare = subparsers.add_parser("prepare-case")
    prepare.add_argument("--task", required=True)
    prepare.add_argument("--image", required=True)
    prepare.add_argument("--case", required=True)
    prepare.add_argument("--output", required=True)
    prepare.set_defaults(func=command_prepare_case)

    check = subparsers.add_parser("check-result")
    check.add_argument("--result", required=True)
    check.add_argument("--expected-reward", required=True)
    check.add_argument("--reward-type", choices=REWARD_TYPES, default="binary")
    check.add_argument("--reward-tolerance", type=float, default=None)
    check.set_defaults(func=command_check_result)

    hardware = subparsers.add_parser("hardware-check")
    hardware.add_argument("--task", required=True)
    hardware.set_defaults(func=command_hardware_check)

    runner_classes_cmd = subparsers.add_parser("runner-classes")
    runner_classes_cmd.set_defaults(func=command_runner_classes)

    cases = subparsers.add_parser("cases")
    cases.add_argument("--task", required=True)
    cases.add_argument("--filter", help="Explicit comma-separated subset; default is every declared case")
    cases.set_defaults(func=command_cases)

    reviewed = subparsers.add_parser("run-reviewed-case")
    reviewed.add_argument("--task", required=True)
    reviewed.add_argument("--image", required=True)
    reviewed.add_argument("--case", required=True)
    reviewed.add_argument("--output", required=True)
    reviewed.add_argument("--override-cpus", type=int)
    reviewed.set_defaults(func=command_run_reviewed_case)

    image_check = subparsers.add_parser("image-check")
    image_check.add_argument("--task", required=True)
    image_check.add_argument("--image", required=True)
    image_check.set_defaults(func=command_image_check)

    validate = subparsers.add_parser("validate")
    validate.add_argument("tasks", nargs="*")
    validate.set_defaults(func=command_validate)
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        args.func(args)
    except (ContractError, FileNotFoundError, json.JSONDecodeError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(2)


if __name__ == "__main__":
    main()
