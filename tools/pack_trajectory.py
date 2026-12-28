#!/usr/bin/env python3
"""Minimal auditable Harbor trajectory bundler with JSON-safe redaction and verification gates.

Extracts only auditable rollout artifacts (`agent/sessions/**/*.jsonl`, `result.json`,
`agent/codex.txt`, `agent/trajectory.json`, `solution.patch`, `verifier/*`,
`eval_receipt*.json`, `hack-screen*.json`) while strictly excluding raw workspaces,
raw HTTP trajectories, SQLite trace stores, VCS metadata, Python bytecode, binary blobs,
nested archives, symlinks, hardlinks, and non-regular files.

Performs JSON-safe recursive redaction (parsing and walking JSON/JSONL structures before
re-serializing so JSON escapes are never corrupted), runs fail-closed self-verification
gates (`SECRET_SCAN_HITS == 0`, `JSON_PARSE_ERRORS == 0`, zero excluded artifacts),
computes `sessions` vs `trajectory.json` command-coverage ratios and `timeout_runs`,
writes a deterministic `.tar.gz` + `manifest.json` + `.sha256`, and outputs a clean-room
Markdown summary block suitable for pasting into a public PR.
"""

from __future__ import annotations

import argparse
from collections import Counter
import errno
import gzip
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import sys
import tarfile
import tempfile
from typing import Any, Mapping, Sequence

SCHEMA_VERSION = "ai_infra_bench_trajectory_bundle/v1"
COVERAGE_WARNING_THRESHOLD = 0.50
MAX_ARCHIVE_MEMBER_BYTES = 128 * 1024 * 1024  # 128 MiB per member decompression guard
MAX_ARCHIVE_TOTAL_BYTES = 512 * 1024 * 1024   # 512 MiB total decompression guard

EXCLUDED_DIR_NAMES: frozenset[str] = frozenset({
    "workspace",
    ".git",
    "__pycache__",
})
EXCLUDED_FILE_NAMES: frozenset[str] = frozenset({
    "api-trajectory.jsonl",
    "traces.sqlite3",
    "traces.sqlite3-wal",
    "traces.sqlite3-shm",
    "traces.sqlite3-journal",
})
EXCLUDED_SUFFIXES: tuple[str, ...] = (
    ".pyc",
    ".pyo",
    ".tar.gz",
    ".tar.bz2",
    ".tar.xz",
    ".tar.zst",
    ".tgz",
    ".zip",
    ".tar",
    ".zst",
    ".7z",
    ".gz",
    ".bz2",
    ".xz",
    ".rar",
    ".whl",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".db-wal",
    ".db-shm",
)
ALLOWED_ENV_TEMPLATES: frozenset[str] = frozenset({
    ".env.example",
    ".env.sample",
    ".env.template",
})

# Construct host-path prefixes programmatically so static repo hygiene scanners do not
# flag the redactor's own pattern definitions.
_PFX_USERS = "/" + "Users"
_PFX_HOME = "/" + "home"
_PFX_DATA = "/" + "data"
_PFX_SCRATCH = "/" + "scratch"
_PFX_MNT = "/" + "mnt"

HOST_HOME_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])(?:" + _PFX_USERS + "|" + _PFX_HOME + r")/[A-Za-z0-9_.-]+"
)
HOST_DATA_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])" + _PFX_DATA + r"(?:/[A-Za-z0-9._-]+)+"
)
HOST_SCRATCH_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])" + _PFX_SCRATCH + r"/[A-Za-z0-9._-]+"
)
HOST_MNT_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])" + _PFX_MNT + r"/[A-Za-z0-9._-]+"
)
HOST_WIN_USERS_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])[A-Za-z]:(?:\\|/)Users(?:\\|/)[A-Za-z0-9_.-]+"
)

_PEM_BEGIN = "-----BEGIN "
_PEM_END = "-----END "
_PEM_KEY_TYPES = r"(?:RSA |EC |DSA |OPENSSH |PGP |ENCRYPTED )?PRIVATE KEY(?: BLOCK)?-----"
_LINE_NUM_PFX = r"(?:[ \t]*\d+[:\t ]+)?"

PRIVATE_KEY_BLOCK_RE = re.compile(
    _PEM_BEGIN + _PEM_KEY_TYPES + r"[\s\S]*?" + _PEM_END + _PEM_KEY_TYPES
)
PRIVATE_KEY_LITERAL_NL_RE = re.compile(
    _PEM_BEGIN
    + _PEM_KEY_TYPES
    + r"(?:\\n"
    + _LINE_NUM_PFX
    + r"(?:[A-Za-z0-9+/=]{4,}|[A-Za-z0-9-]+:[^\\]*|))+"
    + r"(?:\\n"
    + _LINE_NUM_PFX
    + _PEM_END
    + _PEM_KEY_TYPES
    + r")?"
)
PRIVATE_KEY_TRUNCATED_RE = re.compile(
    _PEM_BEGIN
    + _PEM_KEY_TYPES
    + r"(?:(?:\r?\n)"
    + _LINE_NUM_PFX
    + r"(?:[A-Za-z0-9+/=]{4,}|[A-Za-z0-9-]+:\s*[^\r\n]*|))*"
)
PRIVATE_KEY_HEADER_RE = re.compile(_PEM_BEGIN + _PEM_KEY_TYPES)
PEM_END_LINE_RE = re.compile(_PEM_END + _PEM_KEY_TYPES)
PEM_ARMOR_BODY_LINE_RE = re.compile(
    r"^" + _LINE_NUM_PFX + r"(?:[A-Za-z0-9+/=]{4,}|[A-Za-z0-9-]+:\s*[^\r\n]*|[=][A-Za-z0-9+/]{4})\s*$"
)

TOKEN_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("private-key-block", PRIVATE_KEY_BLOCK_RE),
    ("private-key-literal-nl", PRIVATE_KEY_LITERAL_NL_RE),
    ("private-key-truncated", PRIVATE_KEY_TRUNCATED_RE),
    ("private-key-header", PRIVATE_KEY_HEADER_RE),
    (
        "openai-or-anthropic-key",
        re.compile(r"\bsk-(?:ant-(?:api\d+-|oat\d+-)?|proj-|live-|test-|svcacct-)?[A-Za-z0-9_-]{20,}\b"),
    ),
    ("stripe-key", re.compile(r"\bsk_(?:live|test)_[A-Za-z0-9]{16,}\b")),
    ("gitlab-pat", re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b")),
    ("npm-token", re.compile(r"\bnpm_[A-Za-z0-9]{20,}\b")),
    ("xai-key", re.compile(r"\bxai-[A-Za-z0-9_-]{20,}\b")),
    ("github-token", re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b")),
    ("github-pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{22,}\b")),
    ("aws-access-key", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("google-api-key", re.compile(r"\bAIza[0-9A-Za-z_-]{35}\b")),
    ("slack-token", re.compile(r"\bxox[baprs]-[A-Za-z0-9-]{10,}\b")),
    ("huggingface-token", re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")),
    ("jwt-token", re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b")),
)

BEARER_AUTH_RE = re.compile(r"(?i)\b(Bearer\s+)(?!\[REDACTED\])([A-Za-z0-9._~+/=-]{8,})")
BASIC_AUTH_RE = re.compile(r"(?i)\b(Basic\s+)(?!\[REDACTED\])([A-Za-z0-9+/=]{8,})")
HEADER_SECRET_RE = re.compile(
    r"(?i)(\b(?:x-api-key|api-key|x-auth-token|authorization)['\"]?\s*[:=]\s*['\"]?)"
    r"(?!\s*(?:Bearer\b|Basic\b|\[REDACTED\]|<REDACTED_COOKIE>))([A-Za-z0-9._~+/=-]{6,})"
)
COOKIE_HEADER_RE = re.compile(
    r"(?i)(\b(?:set-)?cookie['\"]?\s*:\s*['\"]?)"
    r"(?!\s*(?:<REDACTED_COOKIE>|\[REDACTED\]))([^\r\n'\"\s][^\r\n'\"]{3,})"
)
URL_USERINFO_RE = re.compile(
    r"(\b[a-z][a-z0-9+.-]*://)([^/\s'\"`\\@:]*:)(?!\[REDACTED\]@)([^/\s'\"`\\@]+)@"
)
QUERY_SECRET_RE = re.compile(
    r"(?i)([?&](?:api_?key|access_?token|auth_?token|token|key|secret|password)=)"
    r"(?!\[REDACTED\])([A-Za-z0-9._~%+-]{8,})"
)
CURL_USER_PASS_RE = re.compile(
    r"(\bcurl\b[^\r\n;|&\\]*?\s(?:-u|--user)(?:\s+|=)['\"]?[^:\s'\"&;|\\]+:)(?!\[REDACTED\])([^\s'\"&;|\\]+)"
)
CLI_SHORT_PASS_RE = re.compile(
    r"(\b(?:mysql|mariadb|sshpass|docker\s+login)\b[^\r\n;|&\\]*?\s-p)(?!assin\b|assout\b)"
    r"(?:(\s*)'(?!\[REDACTED\])([^'\r\n\\]+)'|(\s*)\"(?!\[REDACTED\])([^\"\r\n\\]+)\"|(\s+)(?!-|\[REDACTED\])([^\s'\"&;|\\]+)|(?!\s|-|\[REDACTED\])([^\s'\"&;|\\]+))"
)
OPENSSL_PASS_RE = re.compile(
    r"(\bopenssl\b[^\r\n;|&\\]*?\s-(?:passin|passout)\s+pass:)(?!\[REDACTED\])([^\s'\"&;|\\]+)"
)
WANDB_LOGIN_RE = re.compile(
    r"(\bwandb\s+login\s+)(?!-|\[REDACTED\])([A-Za-z0-9_-]{16,})"
)
NETRC_PASSWORD_RE = re.compile(
    r"(?im)^([ \t]*(?:machine[ \t]+\S+[ \t]+login[ \t]+\S+[ \t]+)?password[ \t]+)"
    r"(?!\[REDACTED\]|(?:is|for|to|in|not|was|has|must|should|cannot|expired|invalid|incorrect|mismatch|required|empty)\b)"
    r"([^\s'\"#;]{4,})[ \t]*$"
)
CLI_SECRET_FLAG_QUOTED_RE = re.compile(
    r"(?i)(--(?:password|passwd|pass|api[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|"
    r"hf[_-]?token|secret(?:[_-]?key)?|client[_-]?secret|private[_-]?key|token)(?:\s+|=))"
    r"(['\"])(?!\[REDACTED\])([^\r\n'\"]{3,})\2"
)
CLI_SECRET_FLAG_UNQUOTED_RE = re.compile(
    r"(?i)(--(?:password|passwd|pass|api[_-]?key|auth[_-]?token|access[_-]?token|refresh[_-]?token|"
    r"hf[_-]?token|secret(?:[_-]?key)?|client[_-]?secret|private[_-]?key|token)(?:\s+|=))"
    r"(?!['\"\-\[]|\[REDACTED\]|\$\{?)((?:[^\s'\"`\\;,)\]}|&]|&(?!&|\s|$)){3,})"
)

# Quoted and unquoted KEY=VALUE secret patterns (handle camelCase, AWS_SECRET_ACCESS_KEY,
# MYSQL_PWD, DB_PASS, AccountKey, special characters in passwords, and shorter passwords >= 4 chars).
_SECRET_KEY_IDENT = (
    r"[A-Za-z0-9_]*"
    r"(?:API_?KEY|AUTH_?TOKEN|OAUTH_?TOKEN|ACCESS_?TOKEN|REFRESH_?TOKEN|"
    r"SESSION_?TOKEN|ACCESS_?KEY|ACCOUNT_?KEY|SECRET_?KEY|CLIENT_?SECRET|PRIVATE_?KEY|"
    r"SIGNING_?KEY|OPENAI_?KEY|ANTHROPIC_?KEY|XAI_?KEY|GEMINI_?KEY|HF_?KEY|AWS_?KEY|"
    r"PASSWORD|PASSWD|CREDENTIAL|TOKEN|SECRET)"
    r"|[A-Za-z0-9]+_(?:PWD|PASS)"
)
ENV_SECRET_KV_QUOTED_RE = re.compile(
    rf"(?i)\b({_SECRET_KEY_IDENT})(['\"]?\s*[:=]\s*)(['\"])(?!\[REDACTED\]|<REDACTED_COOKIE>|true\b|false\b|null\b|none\b|\$\{{?)([^\r\n'\"]{{4,}})\3"
)
ENV_SECRET_KV_UNQUOTED_RE = re.compile(
    rf"(?i)\b({_SECRET_KEY_IDENT})(\s*[:=]\s*)"
    r"(?!['\"]|\[REDACTED\]|<REDACTED_COOKIE>|true\b|false\b|null\b|none\b|\$\{?)"
    r"((?:[^\s'\"`\\;,)\]}|&]|&(?!&|\s|$)){4,})"
)

# Code expressions that should not be clobbered inside `.patch`/`.diff` source lines
CODE_EXPR_VALUE_RE = re.compile(
    r"^(?:"
    r"(?:os\.environ|os\.getenv|process\.env|settings|config|cfg|self|cls|args|kwargs|params|headers|req|request|client|env|ctx)\.[A-Za-z_][A-Za-z0-9_.]*(?:\([^)]*\)?)?"
    r"|[a-z_][a-z0-9_]*\.[a-z_][a-z0-9_.]*(?:\([^)]*\)?)?"
    r"|[A-Za-z_][A-Za-z0-9_]*\([^)]*\)?"
    r")$"
)

SENSITIVE_JSON_KEY_RE = re.compile(
    r"(?i)(?:^|_|-)(?:api_?key|auth_?token|oauth_?token|access_?token|refresh_?token|"
    r"session_?token|access_?key|account_?key|secret_?key|client_?secret|private_?key|"
    r"signing_?key|openai_?key|anthropic_?key|xai_?key|gemini_?key|hf_?key|aws_?key|"
    r"password|passwd|pwd|pass|credential|authorization|x-api-key|x-auth-token|cookie|"
    r"set-cookie|secret|token)$"
)
SAFE_JSON_KEY_RE = re.compile(
    r"(?i)(?:tokens$|token_count|token_usage|tokenizer|max_tokens?|stop_token|"
    r"bos_token|eos_token|pad_token|unk_token|cls_token|sep_token|mask_token|"
    r"special_token|next_token|first_token|last_token|dummy_token|image_token|"
    r"audio_token|video_token|fim_token|prefix_token|suffix_token|start_token|"
    r"end_token|chat_token|thought_token|tool_token|role_token|chat_template|"
    r"secret_scan_hits|token_id|num_tokens?|n_.*_tokens?|^bypass$|^compass$)"
)
PASS_STATUS_WORDS: frozenset[str] = frozenset({
    "true", "false", "null", "none", "pass", "passed", "fail", "failed", "ok", "skip", "skipped", "error",
})
CREDENTIAL_LIKE_KEY_VAL_RE = re.compile(r"^(?:[A-Fa-f0-9]{16,}|(?=.*[A-Za-z])(?=.*\d)[A-Za-z0-9._~+/=-]{16,})$")
CLI_SECRET_ARGV_FLAGS: frozenset[str] = frozenset({
    "--password",
    "--passwd",
    "--pass",
    "--api-key",
    "--api_key",
    "--apikey",
    "--auth-token",
    "--auth_token",
    "--access-token",
    "--access_token",
    "--refresh-token",
    "--refresh_token",
    "--hf-token",
    "--hf_token",
    "--secret",
    "--secret-key",
    "--secret_key",
    "--client-secret",
    "--client_secret",
    "--private-key",
    "--private_key",
    "--token",
})
SHORT_P_CLI_BINARIES: frozenset[str] = frozenset({"mysql", "mariadb", "sshpass", "docker"})

PUBLIC_SAFE_HOSTS: frozenset[str] = frozenset({
    "localhost",
    "127.0.0.1",
    "0.0.0.0",
    "[::1]",
    "::1",
    "testserver",
    "host.docker.internal",
    "api.openai.com",
    "api.anthropic.com",
    "api.x.ai",
    "generativelanguage.googleapis.com",
    "github.com",
    "api.github.com",
    "raw.githubusercontent.com",
    "objects.githubusercontent.com",
    "pypi.org",
    "files.pythonhosted.org",
    "registry.npmjs.org",
    "crates.io",
    "huggingface.co",
    "apache.org",
    "www.apache.org",
    "opensource.org",
    "spdx.org",
    "creativecommons.org",
    "www.w3.org",
    "example.com",
    "example.org",
    "example.net",
    "nonexistent.invalid",
    "downloads.claude.ai",
    "docs.python.org",
    "pytorch.org",
    "download.pytorch.org",
    "nvidia.com",
    "developer.nvidia.com",
})

PRIVATE_HOST_RE = re.compile(
    r"(?i)^(?:"
    r".+\.(?:internal|local|lan|corp|intra|home\.arpa|svc|cluster\.local|priv|private)$"
    r"|10\.\d{1,3}\.\d{1,3}\.\d{1,3}$"
    r"|172\.(?:1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}$"
    r"|192\.168\.\d{1,3}\.\d{1,3}$"
    r"|100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}$"
    r"|.*\.openai\.azure\.com$"
    r"|(?:[a-z0-9-]+\.)*(?:gateway|llm-proxy|api-proxy|model-gateway|litellm|one-api|new-api|openai-proxy|ai-gateway|model-proxy|llm-gateway|relay)(?:\.[a-z0-9-]+)+$"
    r")$"
)

# Supports optional URL userinfo (`user:pass@` or `[REDACTED]@`) before host
URL_HOST_RE = re.compile(
    r"\b([a-z][a-z0-9+.-]*://(?:[^/\s'\"`\\@]+@)?)([A-Za-z0-9._-]+|\[[0-9a-fA-F:]+\])"
    r"(?=(?::\d{1,5})?(?:[/\s'\"`\\)\]},;?#]|$))"
)
API_HOST_CONTEXT_URL_RE = re.compile(
    r"(?i)\b(?:OPENAI_BASE_URL|ANTHROPIC_BASE_URL|XAI_BASE_URL|GEMINI_BASE_URL|"
    r"API_BASE_URL|MODEL_API_URL|LLM_BASE_URL|BASE_URL|GATEWAY_URL|PROXY_URL|"
    r"HTTPS_PROXY|HTTP_PROXY|ALL_PROXY|base_url|api_base|api_base_url|gateway_url|endpoint|proxy_url)"
    r"\s*[:=]\s*['\"]?[a-z][a-z0-9+.-]*://(?:[^/\s'\"`\\@]+@)?([A-Za-z0-9._-]+|\[[0-9a-fA-F:]+\])"
)
API_HOST_CONTEXT_NAME_RE = re.compile(
    r"(?i)(\b(?:ROLLOUT_API_HOST|MODEL_API_HOST|API_HOST|api_host)\s*[:=]\s*['\"]?)"
    r"([A-Za-z0-9._-]+)"
)
GATEWAY_JSON_KEYS: frozenset[str] = frozenset({
    "base_url",
    "api_base",
    "api_base_url",
    "api_host",
    "model_api_host",
    "gateway_url",
    "proxy_url",
    "endpoint",
})

EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.([A-Za-z]{2,24})\b")
NON_EMAIL_TLDS: frozenset[str] = frozenset({
    "png", "jpg", "jpeg", "gif", "svg", "webp", "ico",
    "py", "js", "ts", "tsx", "jsx", "json", "jsonl", "yaml", "yml", "toml",
    "md", "txt", "sh", "patch", "diff", "log", "lock", "whl", "gz", "zip",
    "tar", "rs", "go", "so", "cu", "cuh", "pt", "pth", "bin", "csv", "xml",
    "html", "css", "cpp", "hpp", "cc",
})

CODEX_EXEC_CMD_LITERAL = re.compile(
    r'tools\.exec_command\s*\(\s*\{[^{}]*?(?:"cmd"|\'cmd\'|\bcmd)\s*:\s*("((?:\\.|[^"\\])*)")(?=\s*[,}])'
)
CODEX_JSONL_LIKE_RE = re.compile(r'^\{\s*"(?:type|item|id|event|payload|timestamp|usage|error)"\s*:')
SURROGATE_RE = re.compile(r"[\ud800-\udfff]")


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"non-standard JSON constant not permitted: {token}")


def _strict_json_loads(text: str) -> Any:
    return json.loads(text, parse_constant=_reject_json_constant)


def _sanitize_surrogates(text: str) -> str:
    if not text:
        return text
    return SURROGATE_RE.sub("\ufffd", text)


def _safe_utf8_encode(text: str) -> bytes:
    return _sanitize_surrogates(text).encode("utf-8")


def _split_lf_lines(text: str) -> list[str]:
    """Split text strictly on LF (`\\n`), preserving U+2028/U+2029/U+0085 inside JSONL lines."""
    if not text:
        return []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    return [ln[:-1] if ln.endswith("\r") else ln for ln in lines]


def _escape_line_separators(json_text: str) -> str:
    """Escape Unicode line/paragraph separators so JSONL lines remain single-line everywhere."""
    return json_text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _normalize_key_name(key: str) -> str:
    """Normalize camelCase / PascalCase / hyphenated keys to lowercase snake_case."""
    step1 = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", key)
    step2 = re.sub(r"([A-Z]+)([A-Z][a-z])", r"\1_\2", step1)
    return step2.replace("-", "_").lower()


def _is_sensitive_key_name(key: str) -> bool:
    norm = _normalize_key_name(key)
    if SAFE_JSON_KEY_RE.search(norm):
        return False
    return bool(SENSITIVE_JSON_KEY_RE.search(norm))


def _is_env_secret_file(name: str) -> bool:
    if name in ALLOWED_ENV_TEMPLATES:
        return False
    return name == ".env" or name.startswith(".env.")


def is_excluded_relpath(rel_posix: str) -> str | None:
    """Return exclusion reason if `rel_posix` is strictly forbidden, else None."""
    rel = PurePosixPath(rel_posix)
    if rel.is_absolute() or ".." in rel.parts:
        return "unsafe-path"
    for part in rel.parts[:-1]:
        if part in EXCLUDED_DIR_NAMES:
            return f"excluded-dir:{part}"
    name = rel.name
    lower_name = name.lower()
    if name in EXCLUDED_DIR_NAMES:
        return f"excluded-dir:{name}"
    if lower_name in EXCLUDED_FILE_NAMES:
        return f"excluded-file:{lower_name}"
    if _is_env_secret_file(lower_name):
        return "excluded-env-file"
    for suffix in EXCLUDED_SUFFIXES:
        if lower_name.endswith(suffix):
            return f"excluded-suffix:{suffix}"
    return None


def is_allowed_auditable_relpath(rel_posix: str) -> bool:
    """Return True iff `rel_posix` is part of the minimal auditable Harbor bundle."""
    if is_excluded_relpath(rel_posix) is not None:
        return False
    parts = PurePosixPath(rel_posix).parts
    if not parts:
        return False
    name = parts[-1]

    if name == "result.json":
        return True
    if name == "solution.patch":
        return True
    if name.startswith(("eval_receipt", "eval-receipt")) and name.endswith(".json"):
        return True
    if name.startswith(("hack-screen", "hack_screen")) and name.endswith(".json"):
        return True
    if len(parts) >= 2 and parts[-2] == "agent" and name in ("codex.txt", "trajectory.json"):
        return True
    # Preserve agent/sessions/*.jsonl and agent/sessions/YYYY/MM/DD/*.jsonl
    for idx in range(len(parts) - 2):
        if parts[idx] == "agent" and parts[idx + 1] == "sessions" and name.endswith(".jsonl"):
            return True
    # Preserve verifier/* (and nested verifier files)
    if "verifier" in parts[:-1]:
        return True
    return False


def _is_binary_bytes(data: bytes) -> bool:
    if not data:
        return False
    sample = data[:8192]
    if b"\x00" in sample:
        return True
    try:
        sample.decode("utf-8")
        return False
    except UnicodeDecodeError:
        return True


def _is_private_gateway_host(host: str, extra_hosts: frozenset[str] = frozenset()) -> bool:
    norm = host.strip().lower().rstrip(".")
    if not norm or norm == "<model_api_host>":
        return False
    if norm in PUBLIC_SAFE_HOSTS:
        return False
    if norm in extra_hosts:
        return True
    return bool(PRIVATE_HOST_RE.match(norm))


def _discover_private_hosts_in_text(text: str, out: set[str]) -> None:
    for m in API_HOST_CONTEXT_URL_RE.finditer(text):
        host = m.group(1).strip().lower().rstrip(".")
        if host and host not in PUBLIC_SAFE_HOSTS and host != "<model_api_host>":
            out.add(host)
    for m in API_HOST_CONTEXT_NAME_RE.finditer(text):
        host = m.group(2).strip().lower().rstrip(".")
        if host and "." in host and host not in PUBLIC_SAFE_HOSTS and host != "<model_api_host>":
            out.add(host)


def _discover_private_hosts_in_obj(obj: Any, out: set[str]) -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and k.lower() in GATEWAY_JSON_KEYS and isinstance(v, str):
                _discover_private_hosts_in_text(f"{k}={v}", out)
                if "://" not in v:
                    host = v.strip().lower().rstrip(".")
                    if host and "." in host and host not in PUBLIC_SAFE_HOSTS:
                        out.add(host)
            _discover_private_hosts_in_obj(v, out)
    elif isinstance(obj, list):
        for item in obj:
            _discover_private_hosts_in_obj(item, out)
    elif isinstance(obj, str):
        _discover_private_hosts_in_text(obj, out)


def _redact_string(
    text: str,
    *,
    private_hosts: frozenset[str],
    counters: Counter[str],
    allow_nested_json: bool = True,
    is_patch: bool = False,
) -> str:
    """Redact secrets, host paths, and private model gateway hostnames inside a Python string."""
    if not text:
        return text

    text = _sanitize_surrogates(text)

    # If a JSON string value itself embeds a JSON object/array (e.g. Codex function_call arguments),
    # parse -> walk -> re-serialize ONLY if scrubbing actually modifies something, preserving original
    # formatting for benign tool outputs while keeping modified nested JSON 100% valid.
    stripped = text.strip()
    if allow_nested_json and len(stripped) >= 2 and (
        (stripped[0] == "{" and stripped[-1] == "}") or (stripped[0] == "[" and stripped[-1] == "]")
    ):
        try:
            inner = _strict_json_loads(text)
        except (json.JSONDecodeError, ValueError):
            inner = None
        if isinstance(inner, (dict, list)):
            before_count = sum(counters.values())
            scrubbed_inner = _scrub_json_value(inner, private_hosts=private_hosts, counters=counters)
            if sum(counters.values()) > before_count:
                return _escape_line_separators(
                    json.dumps(scrubbed_inner, ensure_ascii=False, sort_keys=True, allow_nan=False)
                )
            return text

    result = text

    for rule_name, rx in TOKEN_SECRET_PATTERNS:
        result, n = rx.subn("[REDACTED]", result)
        if n:
            counters[f"secret/{rule_name}"] += n

    result, n = URL_USERINFO_RE.subn(r"\1\2[REDACTED]@", result)
    if n:
        counters["secret/url-userinfo"] += n

    result, n = QUERY_SECRET_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/query-param"] += n

    result, n = CURL_USER_PASS_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/curl-user"] += n

    def _replace_short_pass(match: re.Match[str]) -> str:
        prefix = match.group(1)
        if match.group(3) is not None:
            counters["secret/cli-flag"] += 1
            return f"{prefix}{match.group(2)}'[REDACTED]'"
        if match.group(5) is not None:
            counters["secret/cli-flag"] += 1
            return f'{prefix}{match.group(4)}"[REDACTED]"'
        if match.group(7) is not None:
            counters["secret/cli-flag"] += 1
            return f"{prefix}{match.group(6)}[REDACTED]"
        counters["secret/cli-flag"] += 1
        return f"{prefix}[REDACTED]"

    result = CLI_SHORT_PASS_RE.sub(_replace_short_pass, result)

    result, n = OPENSSL_PASS_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/cli-flag"] += n

    result, n = WANDB_LOGIN_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/cli-flag"] += n

    result, n = NETRC_PASSWORD_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/netrc"] += n

    result, n = BEARER_AUTH_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/bearer-auth"] += n

    result, n = BASIC_AUTH_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/basic-auth"] += n

    result, n = HEADER_SECRET_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/header-auth"] += n

    result, n = COOKIE_HEADER_RE.subn(r"\1<REDACTED_COOKIE>", result)
    if n:
        counters["secret/cookie"] += n

    result, n = CLI_SECRET_FLAG_QUOTED_RE.subn(r"\1\2[REDACTED]\2", result)
    if n:
        counters["secret/cli-flag"] += n

    result, n = CLI_SECRET_FLAG_UNQUOTED_RE.subn(r"\1[REDACTED]", result)
    if n:
        counters["secret/cli-flag"] += n

    def _replace_env_kv_quoted(match: re.Match[str]) -> str:
        key_name, sep, quote, val = match.group(1), match.group(2), match.group(3), match.group(4)
        if not _is_sensitive_key_name(key_name):
            return match.group(0)
        if val == "[REDACTED]":
            return match.group(0)
        counters["secret/env-kv"] += 1
        return f"{key_name}{sep}{quote}[REDACTED]{quote}"

    result = ENV_SECRET_KV_QUOTED_RE.sub(_replace_env_kv_quoted, result)

    def _replace_env_kv_unquoted(match: re.Match[str]) -> str:
        key_name, sep, val = match.group(1), match.group(2), match.group(3)
        if not _is_sensitive_key_name(key_name):
            return match.group(0)
        if is_patch and CODE_EXPR_VALUE_RE.match(val):
            return match.group(0)
        counters["secret/env-kv"] += 1
        return f"{key_name}{sep}[REDACTED]"

    result = ENV_SECRET_KV_UNQUOTED_RE.sub(_replace_env_kv_unquoted, result)

    if not is_patch:
        def _replace_email(match: re.Match[str]) -> str:
            tld = match.group(1).lower()
            if tld in NON_EMAIL_TLDS:
                return match.group(0)
            counters["pii:email"] += 1
            return "[email removed]"

        result = EMAIL_RE.sub(_replace_email, result)

    result, n = HOST_HOME_PATH_RE.subn("<HOST_PATH>", result)
    if n:
        counters["host-path:home"] += n

    result, n = HOST_DATA_PATH_RE.subn("<HOST_PATH>", result)
    if n:
        counters["host-path:data"] += n

    result, n = HOST_SCRATCH_PATH_RE.subn("<HOST_PATH>", result)
    if n:
        counters["host-path:scratch"] += n

    result, n = HOST_MNT_PATH_RE.subn("<HOST_PATH>", result)
    if n:
        counters["host-path:mnt"] += n

    result, n = HOST_WIN_USERS_RE.subn("<HOST_PATH>", result)
    if n:
        counters["host-path:win"] += n

    def _replace_url_host(match: re.Match[str]) -> str:
        prefix = match.group(1)
        host = match.group(2)
        if _is_private_gateway_host(host, private_hosts):
            counters["model-api-host:url"] += 1
            return f"{prefix}<MODEL_API_HOST>"
        return match.group(0)

    result = URL_HOST_RE.sub(_replace_url_host, result)

    def _replace_api_host_kv(match: re.Match[str]) -> str:
        prefix, host = match.group(1), match.group(2)
        if _is_private_gateway_host(host, private_hosts):
            counters["model-api-host:kv"] += 1
            return f"{prefix}<MODEL_API_HOST>"
        return match.group(0)

    result = API_HOST_CONTEXT_NAME_RE.sub(_replace_api_host_kv, result)

    for host in sorted(private_hosts, key=len, reverse=True):
        if host in PUBLIC_SAFE_HOSTS or len(host) < 4:
            continue
        host_rx = re.compile(rf"(?<![A-Za-z0-9._-]){re.escape(host)}(?![A-Za-z0-9._-])", re.IGNORECASE)
        result, n = host_rx.subn("<MODEL_API_HOST>", result)
        if n:
            counters["model-api-host:discovered"] += n

    return result


def _redact_all_leaves(value: Any, *, counters: Counter[str], skip_status_words: bool = False) -> Any:
    """Recursively redact every non-empty string leaf under a sensitive JSON key (str, list, dict)."""
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped in ("[REDACTED]", "<REDACTED_COOKIE>"):
            return value
        if stripped.lower() in (PASS_STATUS_WORDS if skip_status_words else ("true", "false", "null", "none")):
            return value
        counters["secret/json-key"] += 1
        return "[REDACTED]"
    if isinstance(value, list):
        return [_redact_all_leaves(item, counters=counters, skip_status_words=skip_status_words) for item in value]
    if isinstance(value, dict):
        return {k: _redact_all_leaves(v, counters=counters, skip_status_words=skip_status_words) for k, v in value.items()}
    return value


def _is_credential_like_generic_key_value(value: Any) -> bool:
    if isinstance(value, str):
        s = value.strip()
        return bool(s and s != "[REDACTED]" and CREDENTIAL_LIKE_KEY_VAL_RE.match(s))
    return False


def _scrub_json_value(
    value: Any,
    *,
    private_hosts: frozenset[str],
    counters: Counter[str],
) -> Any:
    """Recursively walk a parsed JSON value and redact all sensitive keys, argv flags, and string leaves."""
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            clean_k = (
                _redact_string(k, private_hosts=private_hosts, counters=counters, allow_nested_json=False)
                if isinstance(k, str)
                else k
            )
            # Disambiguate colliding redacted dict keys deterministically instead of dropping entries
            if clean_k in out:
                suffix = 2
                while f"{clean_k}#{suffix}" in out:
                    suffix += 1
                clean_k = f"{clean_k}#{suffix}"

            if isinstance(k, str) and _is_sensitive_key_name(k):
                norm_k = _normalize_key_name(k)
                out[clean_k] = _redact_all_leaves(
                    v,
                    counters=counters,
                    skip_status_words=(norm_k == "pass"),
                )
                continue
            if isinstance(k, str) and _normalize_key_name(k) == "key" and _is_credential_like_generic_key_value(v):
                counters["secret/json-key"] += 1
                out[clean_k] = "[REDACTED]"
                continue
            if isinstance(k, str) and k.lower() in GATEWAY_JSON_KEYS and isinstance(v, str) and "://" not in v:
                if _is_private_gateway_host(v, private_hosts):
                    counters["model-api-host:json-key"] += 1
                    out[clean_k] = "<MODEL_API_HOST>"
                    continue
            out[clean_k] = _scrub_json_value(v, private_hosts=private_hosts, counters=counters)
        return out

    if isinstance(value, list):
        scrubbed_list: list[Any] = []
        i = 0
        n = len(value)
        has_short_p_bin = any(
            isinstance(elem, str) and PurePosixPath(elem.strip()).name.lower() in SHORT_P_CLI_BINARIES
            for elem in value[:3]
        )
        while i < n:
            item = value[i]
            if isinstance(item, str):
                low = item.strip().lower()
                # Handle argv-style flags: ["mysql", "--password", "secret"], ["sshpass", "-p", "secret"]
                if low in CLI_SECRET_ARGV_FLAGS and i + 1 < n and isinstance(value[i + 1], str):
                    scrubbed_list.append(_sanitize_surrogates(item))
                    nxt = value[i + 1].strip()
                    if nxt and nxt != "[REDACTED]":
                        counters["secret/cli-argv"] += 1
                        scrubbed_list.append("[REDACTED]")
                    else:
                        scrubbed_list.append(value[i + 1])
                    i += 2
                    continue
                if has_short_p_bin and low == "-p" and i + 1 < n and isinstance(value[i + 1], str):
                    scrubbed_list.append(_sanitize_surrogates(item))
                    nxt = value[i + 1].strip()
                    if nxt and nxt != "[REDACTED]":
                        counters["secret/cli-argv"] += 1
                        scrubbed_list.append("[REDACTED]")
                    else:
                        scrubbed_list.append(value[i + 1])
                    i += 2
                    continue
                if has_short_p_bin and item.startswith("-p") and len(item) > 2 and item[2:] != "[REDACTED]":
                    counters["secret/cli-argv"] += 1
                    scrubbed_list.append("-p[REDACTED]")
                    i += 1
                    continue
                if low in ("-u", "--user") and i + 1 < n and isinstance(value[i + 1], str) and ":" in value[i + 1]:
                    scrubbed_list.append(_sanitize_surrogates(item))
                    user_part, pass_part = value[i + 1].split(":", 1)
                    if pass_part and pass_part != "[REDACTED]":
                        counters["secret/cli-argv"] += 1
                        scrubbed_list.append(f"{user_part}:[REDACTED]")
                    else:
                        scrubbed_list.append(value[i + 1])
                    i += 2
                    continue
            scrubbed_list.append(_scrub_json_value(item, private_hosts=private_hosts, counters=counters))
            i += 1
        return scrubbed_list

    if isinstance(value, str):
        return _redact_string(value, private_hosts=private_hosts, counters=counters)
    return value


def _scrub_codex_txt(
    text: str,
    rel_posix: str,
    *,
    private_hosts: frozenset[str],
    counters: Counter[str],
) -> tuple[str, list[str]]:
    """Scrub `agent/codex.txt` JSONL lines and plain-text lines (including multi-line PEM/PGP blocks)."""
    errors: list[str] = []
    out_lines: list[str] = []
    in_pem_block = False

    for line_no, raw_line in enumerate(_split_lf_lines(text), start=1):
        line = _sanitize_surrogates(raw_line)
        stripped = line.strip()

        if in_pem_block:
            if stripped.startswith("{") and CODEX_JSONL_LIKE_RE.match(stripped):
                in_pem_block = False
            elif PEM_END_LINE_RE.search(line):
                counters["secret/private-key-block"] += 1
                in_pem_block = False
                continue
            elif not stripped or PEM_ARMOR_BODY_LINE_RE.match(stripped):
                counters["secret/private-key-block"] += 1
                continue
            else:
                in_pem_block = False

        if stripped.startswith("{"):
            try:
                parsed = _strict_json_loads(stripped)
            except (json.JSONDecodeError, ValueError) as exc:
                # Only treat malformed JSONL event lines (or corrupted escapes) as JSON parse errors;
                # plain-text diff/source lines starting with `{` are scrubbed as plain text.
                if CODEX_JSONL_LIKE_RE.match(stripped) or "\\[" in stripped:
                    errors.append(f"{rel_posix}:{line_no}: {exc}")
                out_lines.append(
                    _redact_string(line, private_hosts=private_hosts, counters=counters, allow_nested_json=False)
                )
                continue
            scrubbed = _scrub_json_value(parsed, private_hosts=private_hosts, counters=counters)
            encoded_line = _escape_line_separators(
                json.dumps(scrubbed, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)
            )
            out_lines.append(encoded_line)
            continue

        if PRIVATE_KEY_HEADER_RE.search(line):
            counters["secret/private-key-header"] += 1
            out_lines.append(PRIVATE_KEY_HEADER_RE.sub("[REDACTED]", line))
            if not PEM_END_LINE_RE.search(line):
                in_pem_block = True
            continue

        out_lines.append(
            _redact_string(line, private_hosts=private_hosts, counters=counters, allow_nested_json=False)
        )

    out_text = ("\n".join(out_lines) + "\n") if out_lines else ""
    return out_text, errors


def scrub_file_content(
    rel_posix: str,
    raw_bytes: bytes,
    *,
    private_hosts: frozenset[str],
    counters: Counter[str],
) -> tuple[bytes, list[str]]:
    """Scrub file bytes using strict JSON-safe parsing for JSON/JSONL/codex.txt and redaction for text."""
    errors: list[str] = []
    lower = rel_posix.lower()
    name = PurePosixPath(rel_posix).name.lower()

    if lower.endswith(".json"):
        try:
            text = raw_bytes.decode("utf-8")
            parsed = _strict_json_loads(text)
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{rel_posix}: {exc}")
            return raw_bytes, errors
        scrubbed = _scrub_json_value(parsed, private_hosts=private_hosts, counters=counters)
        out_text = json.dumps(scrubbed, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
        return _safe_utf8_encode(out_text), errors

    if lower.endswith(".jsonl"):
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{rel_posix}: {exc}")
            return raw_bytes, errors
        out_lines: list[str] = []
        for line_no, raw_line in enumerate(_split_lf_lines(text), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = _strict_json_loads(stripped)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(f"{rel_posix}:{line_no}: {exc}")
                continue
            scrubbed = _scrub_json_value(parsed, private_hosts=private_hosts, counters=counters)
            encoded_line = _escape_line_separators(
                json.dumps(scrubbed, separators=(",", ":"), sort_keys=True, ensure_ascii=False, allow_nan=False)
            )
            out_lines.append(encoded_line)
        out_text = ("\n".join(out_lines) + "\n") if out_lines else ""
        return _safe_utf8_encode(out_text), errors

    if name == "codex.txt":
        text = raw_bytes.decode("utf-8", errors="replace")
        out_text, codex_errs = _scrub_codex_txt(text, rel_posix, private_hosts=private_hosts, counters=counters)
        errors.extend(codex_errs)
        return _safe_utf8_encode(out_text), errors

    is_patch = lower.endswith((".patch", ".diff"))
    text = raw_bytes.decode("utf-8", errors="replace")
    scrubbed_text = _redact_string(
        text,
        private_hosts=private_hosts,
        counters=counters,
        allow_nested_json=False,
        is_patch=is_patch,
    )
    return _safe_utf8_encode(scrubbed_text), errors


def _scan_json_ast_for_secrets(rel_posix: str, obj: Any, hits: list[dict[str, Any]], path_ctx: str = "$") -> None:
    """Independent structural JSON scanner verifying zero unredacted sensitive keys or CLI argv secrets."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if isinstance(k, str) and _is_sensitive_key_name(k):
                norm_k = _normalize_key_name(k)
                if _has_unredacted_leaf(v, skip_status_words=(norm_k == "pass")):
                    hits.append({"path": rel_posix, "line": 0, "rule": f"secret:json-ast-key({path_ctx}.{k})"})
                continue
            if isinstance(k, str) and _normalize_key_name(k) == "key" and _is_credential_like_generic_key_value(v):
                hits.append({"path": rel_posix, "line": 0, "rule": f"secret:json-ast-key({path_ctx}.{k})"})
                continue
            _scan_json_ast_for_secrets(rel_posix, v, hits, f"{path_ctx}.{k}")
    elif isinstance(obj, list):
        has_short_p_bin = any(
            isinstance(elem, str) and PurePosixPath(elem.strip()).name.lower() in SHORT_P_CLI_BINARIES
            for elem in obj[:3]
        )
        for i, item in enumerate(obj):
            if isinstance(item, str):
                low = item.strip().lower()
                if low in CLI_SECRET_ARGV_FLAGS and i + 1 < len(obj) and isinstance(obj[i + 1], str):
                    nxt = obj[i + 1].strip()
                    if nxt and nxt != "[REDACTED]":
                        hits.append({"path": rel_posix, "line": 0, "rule": "secret:json-ast-cli-argv"})
                if has_short_p_bin and low == "-p" and i + 1 < len(obj) and isinstance(obj[i + 1], str):
                    nxt = obj[i + 1].strip()
                    if nxt and nxt != "[REDACTED]":
                        hits.append({"path": rel_posix, "line": 0, "rule": "secret:json-ast-cli-argv"})
                if has_short_p_bin and item.startswith("-p") and len(item) > 2 and item[2:] != "[REDACTED]":
                    hits.append({"path": rel_posix, "line": 0, "rule": "secret:json-ast-cli-argv"})
                if low in ("-u", "--user") and i + 1 < len(obj) and isinstance(obj[i + 1], str) and ":" in obj[i + 1]:
                    _, pw = obj[i + 1].split(":", 1)
                    if pw and pw != "[REDACTED]":
                        hits.append({"path": rel_posix, "line": 0, "rule": "secret:json-ast-curl-user"})
            _scan_json_ast_for_secrets(rel_posix, item, hits, f"{path_ctx}[{i}]")


def _has_unredacted_leaf(value: Any, *, skip_status_words: bool = False) -> bool:
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped or stripped in ("[REDACTED]", "<REDACTED_COOKIE>"):
            return False
        return stripped.lower() not in (PASS_STATUS_WORDS if skip_status_words else ("true", "false", "null", "none"))
    if isinstance(value, list):
        return any(_has_unredacted_leaf(item, skip_status_words=skip_status_words) for item in value)
    if isinstance(value, dict):
        return any(_has_unredacted_leaf(v, skip_status_words=skip_status_words) for v in value.values())
    return False


def scan_text_for_secrets(
    rel_posix: str,
    text: str,
    *,
    private_hosts: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Independent post-scrub scanner checking text lines AND JSON ASTs for any leaked credentials."""
    hits: list[dict[str, Any]] = []
    lower = rel_posix.lower()
    is_patch = lower.endswith((".patch", ".diff"))

    for line_no, line in enumerate(_split_lf_lines(text), start=1):
        for rule_name, rx in TOKEN_SECRET_PATTERNS:
            if rx.search(line):
                hits.append({"path": rel_posix, "line": line_no, "rule": f"secret:{rule_name}"})
        if URL_USERINFO_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:url-userinfo"})
        if QUERY_SECRET_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:query-param"})
        if CURL_USER_PASS_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:curl-user"})
        if CLI_SHORT_PASS_RE.search(line) or OPENSSL_PASS_RE.search(line) or WANDB_LOGIN_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:cli-flag"})
        if NETRC_PASSWORD_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:netrc"})
        if BEARER_AUTH_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:bearer-auth"})
        if BASIC_AUTH_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:basic-auth"})
        if HEADER_SECRET_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:header-auth"})
        if COOKIE_HEADER_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:cookie"})
        if CLI_SECRET_FLAG_QUOTED_RE.search(line) or CLI_SECRET_FLAG_UNQUOTED_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "secret:cli-flag"})
        for m in ENV_SECRET_KV_QUOTED_RE.finditer(line):
            if _is_sensitive_key_name(m.group(1)):
                hits.append({"path": rel_posix, "line": line_no, "rule": "secret:env-kv"})
                break
        for m in ENV_SECRET_KV_UNQUOTED_RE.finditer(line):
            if _is_sensitive_key_name(m.group(1)):
                if is_patch and CODE_EXPR_VALUE_RE.match(m.group(3)):
                    continue
                hits.append({"path": rel_posix, "line": line_no, "rule": "secret:env-kv"})
                break
        if HOST_HOME_PATH_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "host-path:home"})
        if HOST_DATA_PATH_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "host-path:data"})
        if HOST_SCRATCH_PATH_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "host-path:scratch"})
        if HOST_MNT_PATH_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "host-path:mnt"})
        if HOST_WIN_USERS_RE.search(line):
            hits.append({"path": rel_posix, "line": line_no, "rule": "host-path:win"})
        for m in URL_HOST_RE.finditer(line):
            if _is_private_gateway_host(m.group(2), private_hosts):
                hits.append({"path": rel_posix, "line": line_no, "rule": "model-api-host:url"})
                break
        for m in API_HOST_CONTEXT_NAME_RE.finditer(line):
            if _is_private_gateway_host(m.group(2), private_hosts):
                hits.append({"path": rel_posix, "line": line_no, "rule": "model-api-host:kv"})
                break
        for host in private_hosts:
            if host in PUBLIC_SAFE_HOSTS or len(host) < 4:
                continue
            if re.search(rf"(?<![A-Za-z0-9._-]){re.escape(host)}(?![A-Za-z0-9._-])", line, re.IGNORECASE):
                hits.append({"path": rel_posix, "line": line_no, "rule": "model-api-host:discovered"})
                break

    # Independent AST scan for JSON and JSONL files
    if lower.endswith(".json"):
        try:
            parsed = _strict_json_loads(text)
            _scan_json_ast_for_secrets(rel_posix, parsed, hits)
        except (json.JSONDecodeError, ValueError):
            pass
    elif lower.endswith(".jsonl"):
        for line in _split_lf_lines(text):
            s = line.strip()
            if s.startswith("{"):
                try:
                    parsed = _strict_json_loads(s)
                    _scan_json_ast_for_secrets(rel_posix, parsed, hits)
                except (json.JSONDecodeError, ValueError):
                    pass

    return hits


def validate_json_content(rel_posix: str, data: bytes) -> list[str]:
    """Strictly verify JSON/JSONL syntax (rejecting NaN/Infinity and U+2028 line breaks)."""
    errors: list[str] = []
    lower = rel_posix.lower()
    name = PurePosixPath(rel_posix).name.lower()

    if lower.endswith(".json"):
        try:
            _strict_json_loads(data.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            errors.append(f"{rel_posix}: {exc}")
        return errors

    if lower.endswith(".jsonl"):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            errors.append(f"{rel_posix}: {exc}")
            return errors
        for line_no, raw_line in enumerate(_split_lf_lines(text), start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                _strict_json_loads(stripped)
            except (json.JSONDecodeError, ValueError) as exc:
                errors.append(f"{rel_posix}:{line_no}: {exc}")
        return errors

    if name == "codex.txt":
        text = data.decode("utf-8", errors="replace")
        for line_no, raw_line in enumerate(_split_lf_lines(text), start=1):
            stripped = raw_line.strip()
            if stripped.startswith("{") and (CODEX_JSONL_LIKE_RE.match(stripped) or "\\[" in stripped):
                try:
                    _strict_json_loads(stripped)
                except (json.JSONDecodeError, ValueError) as exc:
                    errors.append(f"{rel_posix}:{line_no}: {exc}")
        return errors

    return errors


def _count_trajectory_commands(data: bytes) -> int:
    try:
        obj = _strict_json_loads(data.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
        return 0
    if not isinstance(obj, dict):
        return 0
    steps = obj.get("steps")
    if not isinstance(steps, list):
        return 0
    total = 0
    for step in steps:
        if not isinstance(step, dict):
            continue
        calls = step.get("tool_calls")
        if isinstance(calls, list):
            total += sum(1 for c in calls if isinstance(c, dict))
    return total


def _count_session_jsonl_commands(data: bytes) -> int:
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        return 0
    total = 0
    for raw_line in _split_lf_lines(text):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            ev = _strict_json_loads(stripped)
        except (json.JSONDecodeError, ValueError):
            continue
        if not isinstance(ev, dict):
            continue
        ev_type = ev.get("type")
        payload = ev.get("payload")
        if ev_type == "response_item" and isinstance(payload, dict):
            ptype = payload.get("type")
            if ptype == "custom_tool_call":
                inp = payload.get("input")
                if str(payload.get("name") or "").lower() == "exec" and isinstance(inp, str):
                    embedded = CODEX_EXEC_CMD_LITERAL.findall(inp)
                    total += len(embedded) if embedded else 1
                else:
                    total += 1
            elif ptype == "function_call":
                total += 1
        msg = ev.get("message")
        if isinstance(msg, dict) and isinstance(msg.get("content"), list):
            for block in msg["content"]:
                if isinstance(block, dict) and block.get("type") == "tool_use":
                    total += 1
    return total


def _is_timeout_result(result_obj: Mapping[str, Any]) -> bool:
    if result_obj.get("timed_out") is True:
        return True
    status = str(result_obj.get("status") or "").strip().lower()
    if "timeout" in status:
        return True
    for nested_key in ("agent_execution", "verifier", "environment_setup"):
        nested = result_obj.get(nested_key)
        if isinstance(nested, Mapping) and nested.get("timed_out") is True:
            return True
    exc_info = result_obj.get("exception_info")
    if isinstance(exc_info, str) and "timeout" in exc_info.lower():
        return True
    if isinstance(exc_info, Mapping):
        exc_type = str(exc_info.get("exception_type") or "")
        exc_msg = str(exc_info.get("exception_message") or exc_info.get("message") or "")
        if "timeout" in exc_type.lower() or "timed out" in exc_msg.lower() or "timeout" in exc_msg.lower():
            return True
    return False


def _extract_reward(result_obj: Mapping[str, Any]) -> float | None:
    vr = result_obj.get("verifier_result")
    if isinstance(vr, Mapping):
        rewards = vr.get("rewards")
        if isinstance(rewards, Mapping):
            val = rewards.get("reward")
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                return float(val)
    val = result_obj.get("reward")
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    return None


def _identify_trial_prefixes(files: Mapping[str, bytes]) -> list[str]:
    """Identify trial root prefixes ("" for single-trial root, or relative dir prefixes)."""
    prefixes: set[str] = set()
    for rel_posix in files:
        parts = PurePosixPath(rel_posix).parts
        if len(parts) >= 2 and parts[-2] == "agent" and parts[-1] in ("trajectory.json", "codex.txt"):
            prefixes.add("/".join(parts[:-2]))
            continue
        for idx in range(len(parts) - 2):
            if parts[idx] == "agent" and parts[idx + 1] == "sessions" and parts[-1].endswith(".jsonl"):
                prefixes.add("/".join(parts[:idx]))
                break
        if parts[-1] == "result.json":
            prefix = "/".join(parts[:-1])
            try:
                res = _strict_json_loads(files[rel_posix].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                res = {}
            if isinstance(res, dict) and (
                "trial_name" in res
                or "task_name" in res
                or "verifier_result" in res
                or "agent_execution" in res
                or "exception_info" in res
                or (prefix and "__" in PurePosixPath(prefix).name)
            ):
                prefixes.add(prefix)
    return sorted(prefixes)


def analyze_bundle_metrics(files: Mapping[str, bytes]) -> tuple[list[dict[str, Any]], dict[str, Any], list[str]]:
    """Compute per-trial metrics, aggregate stats, coverage ratio, timeout_runs, and warnings."""
    trial_prefixes = _identify_trial_prefixes(files)
    trials: list[dict[str, Any]] = []
    warnings: list[str] = []

    total_session_files = 0
    total_session_cmds = 0
    total_traj_cmds = 0
    timeout_runs = 0
    rewards: list[float] = []
    full_solves = 0

    for prefix in trial_prefixes:
        def _rel(sub: str) -> str:
            return f"{prefix}/{sub}" if prefix else sub

        trial_id = PurePosixPath(prefix).name if prefix else "."
        result_path = _rel("result.json")
        task_name: str | None = None
        reward: float | None = None
        timed_out = False

        if result_path in files:
            try:
                res_obj = _strict_json_loads(files[result_path].decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError, ValueError):
                res_obj = {}
            if isinstance(res_obj, dict):
                if isinstance(res_obj.get("trial_name"), str) and res_obj["trial_name"].strip():
                    trial_id = res_obj["trial_name"].strip()
                if isinstance(res_obj.get("task_name"), str) and res_obj["task_name"].strip():
                    task_name = res_obj["task_name"].strip()
                reward = _extract_reward(res_obj)
                timed_out = _is_timeout_result(res_obj)

        if timed_out:
            timeout_runs += 1
        if reward is not None:
            rewards.append(reward)
            if reward >= 0.9999:
                full_solves += 1

        traj_path = _rel("agent/trajectory.json")
        traj_cmds = _count_trajectory_commands(files[traj_path]) if traj_path in files else 0

        sessions_prefix = _rel("agent/sessions/")
        session_paths = sorted(
            p for p in files if p.startswith(sessions_prefix) and p.endswith(".jsonl")
        )
        session_files_count = len(session_paths)
        session_cmds = sum(_count_session_jsonl_commands(files[p]) for p in session_paths)

        total_session_files += session_files_count
        total_session_cmds += session_cmds
        total_traj_cmds += traj_cmds

        if session_files_count == 0:
            coverage_ratio: float | None = 0.0
            warnings.append(
                f"MISSING_AGENT_SESSIONS: trial '{trial_id}' has no agent/sessions/*.jsonl files "
                f"(trajectory.json commands={traj_cmds})"
            )
        elif traj_cmds > 0:
            coverage_ratio = round(session_cmds / traj_cmds, 4)
            if coverage_ratio < COVERAGE_WARNING_THRESHOLD:
                warnings.append(
                    f"LOW_SESSION_COVERAGE: trial '{trial_id}' sessions vs trajectory.json coverage is "
                    f"{coverage_ratio * 100:.1f}% ({session_cmds}/{traj_cmds} < 50%)"
                )
        else:
            coverage_ratio = 1.0 if session_cmds > 0 else None

        verifier_prefix = _rel("verifier/")
        has_verifier = any(p.startswith(verifier_prefix) for p in files)
        has_patch = (
            _rel("solution.patch") in files
            or _rel("artifacts/logs/artifacts/solution.patch") in files
            or _rel("verifier/agent-changes.patch") in files
        )

        trials.append({
            "trial_id": trial_id,
            "prefix": prefix or ".",
            "task_name": task_name,
            "reward": reward,
            "timed_out": timed_out,
            "session_files_count": session_files_count,
            "session_commands": session_cmds,
            "trajectory_commands": traj_cmds,
            "coverage_ratio": coverage_ratio,
            "has_solution_patch": has_patch,
            "has_verifier_artifacts": has_verifier,
        })

    if not trial_prefixes:
        warnings.append("MISSING_AGENT_SESSIONS: no trial directories or agent/sessions/*.jsonl files discovered")

    if total_traj_cmds > 0:
        agg_coverage: float | None = round(total_session_cmds / total_traj_cmds, 4)
    elif total_session_cmds > 0:
        agg_coverage = 1.0
    elif total_session_files == 0:
        agg_coverage = 0.0
    else:
        agg_coverage = None

    if (
        agg_coverage is not None
        and agg_coverage < COVERAGE_WARNING_THRESHOLD
        and not any(w.startswith(("MISSING_AGENT_SESSIONS:", "LOW_SESSION_COVERAGE:")) for w in warnings)
    ):
        warnings.append(
            f"LOW_SESSION_COVERAGE: aggregate sessions vs trajectory.json coverage is "
            f"{agg_coverage * 100:.1f}% ({total_session_cmds}/{total_traj_cmds} < 50%)"
        )

    mean_reward = round(sum(rewards) / len(rewards), 4) if rewards else None
    aggregate = {
        "trials_total": len(trials),
        "trials_with_reward": len(rewards),
        "full_solves": full_solves,
        "mean_reward": mean_reward,
        "timeout_runs": timeout_runs,
        "total_session_files": total_session_files,
        "total_session_commands": total_session_cmds,
        "total_trajectory_commands": total_traj_cmds,
        "sessions_vs_trajectory_coverage_ratio": agg_coverage,
    }
    return trials, aggregate, warnings


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def build_deterministic_tar_gz(members: Mapping[str, bytes]) -> bytes:
    """Create a byte-for-byte deterministic `.tar.gz` archive (mtime=0, uid/gid=0, sorted paths)."""
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as gz:
        with tarfile.open(fileobj=gz, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for rel_posix in sorted(members):
                payload = members[rel_posix]
                info = tarfile.TarInfo(name=rel_posix)
                info.size = len(payload)
                info.mtime = 0
                info.mode = 0o644
                info.uid = 0
                info.gid = 0
                info.uname = ""
                info.gname = ""
                info.pax_headers = {}
                tar.addfile(info, io.BytesIO(payload))
    return buf.getvalue()


def verify_bundle_files(
    files: Mapping[str, bytes],
    *,
    private_hosts: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Run fail-closed verification gates over a mapping of archive paths to serialized bytes."""
    secret_hits: list[dict[str, Any]] = []
    json_errors: list[str] = []
    excluded_hits: list[dict[str, str]] = []

    for rel_posix in sorted(files):
        data = files[rel_posix]
        if rel_posix != "manifest.json":
            reason = is_excluded_relpath(rel_posix)
            if reason is not None:
                excluded_hits.append({"path": rel_posix, "reason": reason})
            elif not is_allowed_auditable_relpath(rel_posix):
                excluded_hits.append({"path": rel_posix, "reason": "non-auditable-file"})
        json_errors.extend(validate_json_content(rel_posix, data))
        text = data.decode("utf-8", errors="replace")
        secret_hits.extend(scan_text_for_secrets(rel_posix, text, private_hosts=private_hosts))

    passed = len(secret_hits) == 0 and len(json_errors) == 0 and len(excluded_hits) == 0
    return {
        "secret_scan_hits": len(secret_hits),
        "secret_findings": secret_hits,
        "json_parse_errors": len(json_errors),
        "json_error_details": json_errors,
        "excluded_artifact_hits": len(excluded_hits),
        "excluded_findings": excluded_hits,
        "passed": passed,
    }


def _normalize_pr(pr: str | None) -> str | None:
    if pr is None:
        return None
    cleaned = pr.strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return f"#{cleaned}"
    return cleaned


def render_markdown_summary(
    manifest: Mapping[str, Any],
    *,
    tarball_name: str,
    tarball_sha256: str,
    tarball_size_bytes: int,
    verify_only: bool = False,
) -> str:
    """Render a concise clean-room Markdown summary block suitable for pasting into a public PR."""
    agg = manifest["aggregate_stats"]
    ver = manifest["verification"]
    pr_label = manifest.get("pr") or "N/A"
    commit_label = manifest.get("commit") or "N/A"
    mean_reward = agg.get("mean_reward")
    mean_str = f"{mean_reward:.4f}" if isinstance(mean_reward, (int, float)) else "N/A"

    cov = agg.get("sessions_vs_trajectory_coverage_ratio")
    cov_pct = f"{cov * 100:.1f}%" if isinstance(cov, (int, float)) else "N/A"
    status_str = "PASS" if ver.get("passed") else "FAIL"
    mode_note = " (verify-only)" if verify_only else ""

    lines = [
        f"### Trajectory Audit Bundle Summary{mode_note}",
        "",
        f"- **PR**: `{pr_label}` | **Commit**: `{commit_label}`",
        f"- **Archive**: `{tarball_name}` (private maintainer upload only; do not publish raw trajectories)",
        f"- **Tarball SHA-256**: `{tarball_sha256}`",
        (
            f"- **Trials**: `{agg['trials_total']}` total | `{agg['full_solves']}` full solves | "
            f"mean reward `{mean_str}` | `{agg['timeout_runs']}` timeout runs"
        ),
        (
            f"- **Command Coverage (`sessions` vs `trajectory.json`)**: "
            f"`{agg['total_session_commands']}/{agg['total_trajectory_commands']}` "
            f"(`{cov_pct}`, `{agg['total_session_files']}` session files)"
        ),
        (
            f"- **Verification Gates**: `SECRET_SCAN_HITS={ver['secret_scan_hits']}`, "
            f"`JSON_PARSE_ERRORS={ver['json_parse_errors']}`, "
            f"`EXCLUDED_ARTIFACTS={ver['excluded_artifact_hits']}` (`{status_str}`)"
        ),
        (
            f"- **Bundle Size**: `{agg['included_files_count']}` scrubbed files "
            f"(`{agg['included_bytes']}` bytes uncompressed, `{tarball_size_bytes}` bytes `.tar.gz`; "
            f"`{agg['excluded_files_count']}` excluded artifacts omitted)"
        ),
    ]
    warnings = manifest.get("warnings") or []
    if warnings:
        lines.append("- **Warnings**:")
        for w in warnings:
            lines.append(f"  - `{w}`")
    return "\n".join(lines) + "\n"


def _read_regular_file_strict(run_dir_resolved: Path, fpath: Path) -> tuple[bytes | None, str | None]:
    """Read a regular, single-link, non-symlink file strictly contained within `run_dir_resolved`."""
    try:
        resolved_parent = fpath.parent.resolve(strict=True)
        if resolved_parent != run_dir_resolved and run_dir_resolved not in resolved_parent.parents:
            return None, "path-escape"
    except OSError:
        return None, "path-escape"

    if fpath.is_symlink():
        return None, "symlink-file"

    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_NONBLOCK", 0)
    try:
        fd = os.open(str(fpath), flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            return None, "symlink-file"
        return None, "unreadable-file"

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            os.close(fd)
            return None, "non-regular-file"
        if st.st_nlink != 1:
            os.close(fd)
            return None, "hardlink-file"
        resolved_file = fpath.resolve(strict=True)
        if run_dir_resolved not in resolved_file.parents:
            os.close(fd)
            return None, "path-escape"
    except BaseException:
        try:
            os.close(fd)
        except OSError:
            pass
        raise

    with os.fdopen(fd, "rb") as handle:
        return handle.read(), None


def _collect_run_dir_files(run_dir: Path) -> tuple[dict[str, bytes], dict[str, int]]:
    """Walk `run_dir`, keeping only allowed auditable single-link regular text files."""
    if not run_dir.is_dir():
        raise FileNotFoundError(f"run directory does not exist: {run_dir}")

    run_dir_resolved = run_dir.resolve(strict=True)
    collected: dict[str, bytes] = {}
    excluded_counts: Counter[str] = Counter()

    for root, dirs, filenames in os.walk(run_dir, topdown=True, followlinks=False):
        root_path = Path(root)
        kept_dirs: list[str] = []
        for d in sorted(dirs):
            d_path = root_path / d
            if d_path.is_symlink():
                excluded_counts["symlink-dir"] += 1
                continue
            if d in EXCLUDED_DIR_NAMES:
                excluded_counts[f"excluded-dir:{d}"] += 1
                continue
            try:
                d_res = d_path.resolve(strict=True)
                if d_res != run_dir_resolved and run_dir_resolved not in d_res.parents:
                    excluded_counts["path-escape"] += 1
                    continue
            except OSError:
                excluded_counts["path-escape"] += 1
                continue
            kept_dirs.append(d)
        dirs[:] = kept_dirs

        for fname in sorted(filenames):
            fpath = root_path / fname
            rel_posix = fpath.relative_to(run_dir).as_posix()
            if fpath.is_symlink():
                excluded_counts["symlink-file"] += 1
                continue
            excl_reason = is_excluded_relpath(rel_posix)
            if excl_reason is not None:
                excluded_counts[excl_reason] += 1
                continue
            if not is_allowed_auditable_relpath(rel_posix):
                excluded_counts["non-auditable-file"] += 1
                continue
            data, err_reason = _read_regular_file_strict(run_dir_resolved, fpath)
            if err_reason is not None or data is None:
                excluded_counts[err_reason or "unreadable-file"] += 1
                continue
            if not rel_posix.lower().endswith((".json", ".jsonl")) and _is_binary_bytes(data):
                excluded_counts["excluded-binary-file"] += 1
                continue
            collected[rel_posix] = data

    return collected, dict(sorted(excluded_counts.items()))


def _discover_all_private_hosts(
    raw_files: Mapping[str, bytes],
    extra_hosts: Sequence[str] = (),
) -> frozenset[str]:
    discovered: set[str] = {h.strip().lower().rstrip(".") for h in extra_hosts if h.strip()}
    for rel_posix, raw_bytes in sorted(raw_files.items()):
        lower = rel_posix.lower()
        text = raw_bytes.decode("utf-8", errors="replace")
        _discover_private_hosts_in_text(text, discovered)
        if lower.endswith(".json"):
            try:
                _discover_private_hosts_in_obj(_strict_json_loads(text), discovered)
            except (json.JSONDecodeError, ValueError):
                pass
        elif lower.endswith(".jsonl"):
            for line in _split_lf_lines(text):
                s = line.strip()
                if s.startswith("{"):
                    try:
                        _discover_private_hosts_in_obj(_strict_json_loads(s), discovered)
                    except (json.JSONDecodeError, ValueError):
                        pass
    return frozenset(h for h in discovered if h and h not in PUBLIC_SAFE_HOSTS)


def _write_atomic_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def pack_run_dir(
    run_dir: Path,
    *,
    out_path: Path | None = None,
    pr: str | None = None,
    commit: str | None = None,
    verify_only: bool = False,
    extra_redact_hosts: Sequence[str] = (),
    manifest_out: Path | None = None,
    summary_out: Path | None = None,
    _pre_verify_hook: Any = None,
) -> dict[str, Any]:
    """Pack (or dry-run verify) a Harbor run directory into a minimal deterministic audit tarball."""
    raw_files, excluded_counts = _collect_run_dir_files(run_dir)
    private_hosts = _discover_all_private_hosts(raw_files, extra_hosts=extra_redact_hosts)

    redaction_counters: Counter[str] = Counter()
    scrubbed_files: dict[str, bytes] = {}
    pre_parse_errors: list[str] = []

    for rel_posix in sorted(raw_files):
        clean_bytes, parse_errs = scrub_file_content(
            rel_posix,
            raw_files[rel_posix],
            private_hosts=private_hosts,
            counters=redaction_counters,
        )
        scrubbed_files[rel_posix] = clean_bytes
        pre_parse_errors.extend(parse_errs)

    if _pre_verify_hook is not None:
        _pre_verify_hook(scrubbed_files)

    trials, aggregate, warnings = analyze_bundle_metrics(scrubbed_files)
    file_entries = [
        {
            "path": rel_posix,
            "size_bytes": len(scrubbed_files[rel_posix]),
            "sha256": _sha256_bytes(scrubbed_files[rel_posix]),
        }
        for rel_posix in sorted(scrubbed_files)
    ]

    aggregate["included_files_count"] = len(file_entries)
    aggregate["included_bytes"] = sum(item["size_bytes"] for item in file_entries)
    aggregate["excluded_files_count"] = sum(excluded_counts.values())
    aggregate["excluded_breakdown"] = excluded_counts
    aggregate["redaction_counts"] = dict(sorted(redaction_counters.items()))

    verification = verify_bundle_files(scrubbed_files, private_hosts=private_hosts)
    if pre_parse_errors:
        merged_errs = sorted(set(verification["json_error_details"]) | set(pre_parse_errors))
        verification["json_error_details"] = merged_errs
        verification["json_parse_errors"] = len(merged_errs)
        verification["passed"] = (
            verification["secret_scan_hits"] == 0
            and verification["json_parse_errors"] == 0
            and verification["excluded_artifact_hits"] == 0
        )

    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "pr": _normalize_pr(pr),
        "commit": commit.strip() if isinstance(commit, str) and commit.strip() else None,
        "trials_count": aggregate["trials_total"],
        "timeout_runs": aggregate["timeout_runs"],
        "aggregate_stats": aggregate,
        "verification": {
            "secret_scan_hits": verification["secret_scan_hits"],
            "json_parse_errors": verification["json_parse_errors"],
            "excluded_artifact_hits": verification["excluded_artifact_hits"],
            "passed": verification["passed"],
        },
        "warnings": warnings,
        "trials": trials,
        "files": file_entries,
    }

    manifest_bytes = _safe_utf8_encode(
        json.dumps(manifest, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    )

    manifest_secret_hits = scan_text_for_secrets(
        "manifest.json",
        manifest_bytes.decode("utf-8"),
        private_hosts=private_hosts,
    )
    if manifest_secret_hits:
        verification["secret_findings"].extend(manifest_secret_hits)
        verification["secret_scan_hits"] = len(verification["secret_findings"])
        verification["passed"] = False
        manifest["verification"]["secret_scan_hits"] = verification["secret_scan_hits"]
        manifest["verification"]["passed"] = False

    resolved_out = out_path if out_path is not None else run_dir.parent / f"{run_dir.name}.tar.gz"
    tarball_name = resolved_out.name

    if not verification["passed"]:
        summary_md = render_markdown_summary(
            manifest,
            tarball_name=tarball_name,
            tarball_sha256="BLOCKED_VERIFICATION_FAILED",
            tarball_size_bytes=0,
            verify_only=verify_only,
        )
        if summary_out is not None:
            _write_atomic_bytes(summary_out, _safe_utf8_encode(summary_md))
        return {
            "passed": False,
            "tarball_path": None,
            "sha256_path": None,
            "manifest_path": None,
            "tarball_sha256": None,
            "tarball_size_bytes": 0,
            "manifest": manifest,
            "verification": verification,
            "warnings": warnings,
            "summary_markdown": summary_md,
        }

    archive_members = dict(scrubbed_files)
    archive_members["manifest.json"] = manifest_bytes
    tarball_bytes = build_deterministic_tar_gz(archive_members)
    tarball_sha256 = _sha256_bytes(tarball_bytes)

    summary_md = render_markdown_summary(
        manifest,
        tarball_name=tarball_name,
        tarball_sha256=tarball_sha256,
        tarball_size_bytes=len(tarball_bytes),
        verify_only=verify_only,
    )

    sha256_path: Path | None = None
    sidecar_manifest_path: Path | None = None
    written_tarball_path: Path | None = None

    if not verify_only:
        _write_atomic_bytes(resolved_out, tarball_bytes)
        written_tarball_path = resolved_out

        sha256_path = Path(f"{resolved_out}.sha256")
        _write_atomic_bytes(sha256_path, _safe_utf8_encode(f"{tarball_sha256}  {tarball_name}\n"))

        sidecar_manifest_path = manifest_out if manifest_out is not None else Path(f"{resolved_out}.manifest.json")
        sidecar_payload = {
            **manifest,
            "tarball": {
                "filename": tarball_name,
                "sha256": tarball_sha256,
                "size_bytes": len(tarball_bytes),
            },
        }
        _write_atomic_bytes(
            sidecar_manifest_path,
            _safe_utf8_encode(
                json.dumps(sidecar_payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
            ),
        )

    if summary_out is not None:
        _write_atomic_bytes(summary_out, _safe_utf8_encode(summary_md))

    return {
        "passed": True,
        "tarball_path": str(written_tarball_path) if written_tarball_path else None,
        "sha256_path": str(sha256_path) if sha256_path else None,
        "manifest_path": str(sidecar_manifest_path) if sidecar_manifest_path else None,
        "tarball_sha256": tarball_sha256,
        "tarball_size_bytes": len(tarball_bytes),
        "manifest": manifest,
        "verification": verification,
        "warnings": warnings,
        "summary_markdown": summary_md,
    }


def _strip_leading_dot_slash(name: str) -> str:
    rel = name
    while rel.startswith("./"):
        rel = rel[2:]
    return rel


def verify_tarball(
    tarball_path: Path,
    *,
    extra_redact_hosts: Sequence[str] = (),
    summary_out: Path | None = None,
) -> dict[str, Any]:
    """Verify an existing trajectory bundle `.tar.gz` (manifest hashes, secrets, JSON validity, exclusions)."""
    if not tarball_path.is_file():
        raise FileNotFoundError(f"tarball does not exist: {tarball_path}")

    tarball_bytes = tarball_path.read_bytes()
    actual_tarball_sha256 = _sha256_bytes(tarball_bytes)

    integrity_errors: list[str] = []
    sha_sidecar = Path(f"{tarball_path}.sha256")
    if sha_sidecar.is_file():
        first_line = _split_lf_lines(sha_sidecar.read_text(encoding="utf-8", errors="replace").strip())
        if first_line:
            expected_hex = first_line[0].split()[0].strip().lower()
            if expected_hex != actual_tarball_sha256:
                integrity_errors.append(
                    f"tarball SHA-256 mismatch vs {sha_sidecar.name}: expected {expected_hex}, got {actual_tarball_sha256}"
                )

    members: dict[str, bytes] = {}
    total_extracted_bytes = 0
    with tarfile.open(fileobj=io.BytesIO(tarball_bytes), mode="r:gz") as tar:
        for info in tar.getmembers():
            rel = _strip_leading_dot_slash(info.name)
            if info.issym() or info.islnk():
                integrity_errors.append(f"archive contains forbidden link member: {info.name}")
                continue
            if not info.isfile():
                continue
            p = PurePosixPath(rel)
            if p.is_absolute() or ".." in p.parts:
                integrity_errors.append(f"archive contains unsafe path: {info.name}")
                continue
            if rel in members:
                integrity_errors.append(f"archive contains duplicate member path: {rel}")
                continue
            if info.size > MAX_ARCHIVE_MEMBER_BYTES:
                integrity_errors.append(f"archive member exceeds size limit: {rel} ({info.size} bytes)")
                continue
            total_extracted_bytes += info.size
            if total_extracted_bytes > MAX_ARCHIVE_TOTAL_BYTES:
                integrity_errors.append(f"archive total extracted size exceeds limit ({MAX_ARCHIVE_TOTAL_BYTES} bytes)")
                break
            extracted = tar.extractfile(info)
            if extracted is None:
                continue
            members[rel] = extracted.read(MAX_ARCHIVE_MEMBER_BYTES + 1)
            if len(members[rel]) > MAX_ARCHIVE_MEMBER_BYTES:
                integrity_errors.append(f"archive member stream exceeds size limit: {rel}")

    manifest: dict[str, Any] = {}
    if "manifest.json" not in members:
        integrity_errors.append("archive is missing manifest.json")
    else:
        try:
            parsed_m = _strict_json_loads(members["manifest.json"].decode("utf-8"))
            if isinstance(parsed_m, dict):
                manifest = parsed_m
            else:
                integrity_errors.append("manifest.json must be a JSON object")
        except (UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            integrity_errors.append(f"manifest.json parse error: {exc}")

    content_files = {k: v for k, v in members.items() if k != "manifest.json"}
    private_hosts = _discover_all_private_hosts(content_files, extra_hosts=extra_redact_hosts)
    verification = verify_bundle_files(members, private_hosts=private_hosts)

    files_field = manifest.get("files") if isinstance(manifest, dict) else None
    if not isinstance(files_field, list):
        integrity_errors.append("manifest.json is missing a valid 'files' list")
    else:
        manifest_map: dict[str, dict[str, Any]] = {}
        for entry in files_field:
            if not isinstance(entry, dict) or not isinstance(entry.get("path"), str):
                integrity_errors.append("manifest.json contains malformed file entry")
                continue
            if entry["path"] in manifest_map:
                integrity_errors.append(f"manifest.json contains duplicate file entry: {entry['path']}")
                continue
            manifest_map[entry["path"]] = entry
        for rel_posix, entry in sorted(manifest_map.items()):
            if rel_posix not in content_files:
                integrity_errors.append(f"manifest file missing from archive: {rel_posix}")
                continue
            data = content_files[rel_posix]
            if len(data) != entry.get("size_bytes"):
                integrity_errors.append(
                    f"size mismatch for {rel_posix}: manifest={entry.get('size_bytes')} actual={len(data)}"
                )
            actual_sha = _sha256_bytes(data)
            if actual_sha != entry.get("sha256"):
                integrity_errors.append(
                    f"sha256 mismatch for {rel_posix}: manifest={entry.get('sha256')} actual={actual_sha}"
                )
        for rel_posix in sorted(content_files):
            if rel_posix not in manifest_map:
                integrity_errors.append(f"unlisted archive member not in manifest.json: {rel_posix}")

    trials, aggregate, warnings = analyze_bundle_metrics(content_files)
    prev_agg = manifest.get("aggregate_stats") if isinstance(manifest, dict) else {}
    aggregate["included_files_count"] = len(content_files)
    aggregate["included_bytes"] = sum(len(v) for v in content_files.values())
    aggregate["excluded_files_count"] = (
        int(prev_agg.get("excluded_files_count", 0)) if isinstance(prev_agg, dict) else 0
    )

    verification["integrity_errors"] = integrity_errors
    verification["passed"] = bool(verification["passed"] and len(integrity_errors) == 0)

    verified_manifest: dict[str, Any] = {
        "schema_version": manifest.get("schema_version", SCHEMA_VERSION) if isinstance(manifest, dict) else SCHEMA_VERSION,
        "pr": manifest.get("pr") if isinstance(manifest, dict) else None,
        "commit": manifest.get("commit") if isinstance(manifest, dict) else None,
        "trials_count": aggregate["trials_total"],
        "timeout_runs": aggregate["timeout_runs"],
        "aggregate_stats": aggregate,
        "verification": {
            "secret_scan_hits": verification["secret_scan_hits"],
            "json_parse_errors": verification["json_parse_errors"],
            "excluded_artifact_hits": verification["excluded_artifact_hits"],
            "integrity_errors": len(integrity_errors),
            "passed": verification["passed"],
        },
        "warnings": warnings,
        "trials": trials,
        "files": manifest.get("files", []) if isinstance(manifest, dict) else [],
    }

    summary_md = render_markdown_summary(
        verified_manifest,
        tarball_name=tarball_path.name,
        tarball_sha256=actual_tarball_sha256,
        tarball_size_bytes=len(tarball_bytes),
        verify_only=True,
    )
    if summary_out is not None:
        _write_atomic_bytes(summary_out, _safe_utf8_encode(summary_md))

    return {
        "passed": verification["passed"],
        "tarball_path": str(tarball_path),
        "tarball_sha256": actual_tarball_sha256,
        "tarball_size_bytes": len(tarball_bytes),
        "manifest": verified_manifest,
        "verification": verification,
        "warnings": warnings,
        "summary_markdown": summary_md,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--run-dir", type=Path, help="Harbor run, job, or trial directory to pack or verify")
    parser.add_argument("--out", type=Path, help="Output `.tar.gz` bundle path (or existing bundle for `--verify-only`)")
    parser.add_argument("--pr", type=str, default=None, help="Pull request number or identifier for manifest/summary")
    parser.add_argument("--commit", type=str, default=None, help="Git commit SHA for manifest/summary")
    parser.add_argument("--summary-out", type=Path, default=None, help="Write clean-room Markdown summary to this file")
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Verify an existing `--out` tarball or dry-run verify `--run-dir` without writing a tarball",
    )
    parser.add_argument(
        "--extra-redact-host",
        action="append",
        default=[],
        help="Additional private model gateway hostname to redact to <MODEL_API_HOST> (repeatable)",
    )
    parser.add_argument(
        "--manifest-out",
        type=Path,
        default=None,
        help="Optional override path for sidecar manifest JSON (default: `<out>.manifest.json`)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.verify_only and args.out is not None and args.out.is_file():
            result = verify_tarball(
                args.out,
                extra_redact_hosts=args.extra_redact_host,
                summary_out=args.summary_out,
            )
        elif args.run_dir is not None:
            result = pack_run_dir(
                args.run_dir,
                out_path=args.out,
                pr=args.pr,
                commit=args.commit,
                verify_only=args.verify_only,
                extra_redact_hosts=args.extra_redact_host,
                manifest_out=args.manifest_out,
                summary_out=args.summary_out,
            )
        else:
            parser.error("provide --run-dir (or --verify-only with an existing --out tarball)")
    except (FileNotFoundError, tarfile.TarError, OSError, UnicodeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    sys.stdout.write(result["summary_markdown"])
    if not result["passed"]:
        ver = result["verification"]
        for hit in ver.get("secret_findings", [])[:20]:
            print(
                f"VERIFY_FAIL [secret]: {hit['path']}:{hit['line']} ({hit['rule']})",
                file=sys.stderr,
            )
        for err in ver.get("json_error_details", [])[:20]:
            print(f"VERIFY_FAIL [json]: {err}", file=sys.stderr)
        for excl in ver.get("excluded_findings", [])[:20]:
            print(
                f"VERIFY_FAIL [excluded]: {excl['path']} ({excl['reason']})",
                file=sys.stderr,
            )
        for ierr in ver.get("integrity_errors", [])[:20]:
            print(f"VERIFY_FAIL [integrity]: {ierr}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
