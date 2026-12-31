"""Unit tests for tools/pack_trajectory.py."""

from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import pack_trajectory as packer


def _make_fake_secrets() -> dict[str, str]:
    """Construct synthetic secret-like fixtures without embedding raw secret literals in source."""
    return {
        "openai": "sk-" + "proj-" + "AbCdEf0123456789XyZwVuTsRqPo",
        "github": "ghp" + "_" + "1234567890abcdefABCDEF1234567890abcd",
        "aws": "AKIA" + "IOSFODNN7EXAMPLE",
        "bearer": "tok_" + "9876543210abcdef_secret",
        "env_val": "super_secret_provider_val_99",
        "pem": (
            "-----BEGIN " + "RSA PRIVATE KEY-----\n"
            "MIIEowIBAAKCAQEAnFakeTestKeyMaterialOnly\n"
            "-----END " + "RSA PRIVATE KEY-----"
        ),
        "home_mac": "/" + "Users" + "/alice/work/project",
        "home_linux": "/" + "home" + "/bob/runs/job1",
        "data_host": "/" + "data" + "/eval-runs/pr284/trial1",
        "gateway_internal": "llm-gateway.corp.internal",
        "gateway_custom": "router-7.acme-private.example",
    }


def _build_sample_run(root: Path, *, include_sessions: bool = True, timed_out: bool = False) -> Path:
    """Create a realistic Harbor run directory with both auditable and excluded artifacts."""
    secrets = _make_fake_secrets()
    run_dir = root / "run-pr-284"
    trial_dir = run_dir / "demo-task__trial01"
    agent_dir = trial_dir / "agent"
    verifier_dir = trial_dir / "verifier"
    patch_dir = trial_dir / "artifacts" / "logs" / "artifacts"
    agent_dir.mkdir(parents=True)
    verifier_dir.mkdir(parents=True)
    patch_dir.mkdir(parents=True)

    result_payload: dict = {
        "trial_name": "demo-task__trial01",
        "task_name": "ai-infra-bench/demo-task",
        "verifier_result": {"rewards": {"reward": 0.0 if timed_out else 1.0}},
        "exception_info": (
            {"exception_type": "AgentTimeoutError", "exception_message": "Agent timed out after 3600s"}
            if timed_out
            else None
        ),
        "config": {
            "base_url": f"https://{secrets['gateway_custom']}/v1",
            "host_work_dir": secrets["home_mac"],
            "api_key": secrets["openai"],
            "eos_token": "<|endoftext|>",
        },
        "agent_result": {
            "n_input_tokens": 12000,
            "n_output_tokens": 800,
        },
    }
    (trial_dir / "result.json").write_text(json.dumps(result_payload), encoding="utf-8")

    # Trajectory JSON with tricky escapes, emails, secrets, host paths, and private gateways
    traj_payload = {
        "steps": [
            {
                "step_id": 1,
                "message": (
                    f'Author "dev@corp.example" ran from {secrets["home_linux"]} '
                    f'with path \\server\\share\\file and [bracketed] text.\n'
                    f'OPENAI_BASE_URL=https://{secrets["gateway_internal"]}:8443/v1 '
                    f'Authorization: Bearer {secrets["bearer"]} '
                    f'OPENAI_API_KEY={secrets["openai"]} '
                    f'CUSTOM_API_KEY={secrets["env_val"]}'
                ),
                "tool_calls": [
                    {
                        "function_name": "exec_command",
                        "arguments": {
                            "cmd": f"pytest /workspace/repo/data/sample.json && echo {secrets['data_host']}"
                        },
                    },
                    {
                        "function_name": "exec_command",
                        "arguments": {
                            "cmd": f"curl -H 'Authorization: Bearer {secrets['bearer']}' https://{secrets['gateway_custom']}/v1/models"
                        },
                    },
                ],
            }
        ],
        "final_metrics": {"total_prompt_tokens": 12000, "total_completion_tokens": 800},
    }
    (agent_dir / "trajectory.json").write_text(json.dumps(traj_payload), encoding="utf-8")

    # codex.txt with JSONL + plain-text banner line
    codex_lines = [
        f"Connecting to https://{secrets['gateway_internal']}/v1 from {secrets['home_mac']}",
        json.dumps({
            "type": "item.completed",
            "item": {
                "id": "item_1",
                "type": "command_execution",
                "command": f"/bin/bash -lc 'echo {secrets['github']} && echo {secrets['aws']}'",
                "aggregated_output": f"key={secrets['pem']}\npublic=https://api.openai.com/v1\nlocal=http://localhost:8000/health\n",
                "exit_code": 0,
            },
        }),
    ]
    (agent_dir / "codex.txt").write_text("\n".join(codex_lines) + "\n", encoding="utf-8")

    if include_sessions:
        sess_dir = agent_dir / "sessions" / "2026" / "12" / "28"
        sess_dir.mkdir(parents=True)
        sess_events = [
            {
                "type": "response_item",
                "payload": {
                    "type": "function_call",
                    "call_id": "call_1",
                    "name": "exec_command",
                    "arguments": json.dumps({
                        "cmd": f'echo "quoted \\"dev@corp.example\\"" {secrets["home_mac"]} https://{secrets["gateway_custom"]}/v1'
                    }),
                },
            },
            {
                "type": "response_item",
                "payload": {
                    "type": "custom_tool_call",
                    "call_id": "call_2",
                    "name": "exec",
                    "input": f'tools.exec_command({{cmd:"pytest /workspace/repo/data/sample.json"}})',
                },
            },
        ]
        (sess_dir / "rollout-001.jsonl").write_text(
            "\n".join(json.dumps(ev) for ev in sess_events) + "\n",
            encoding="utf-8",
        )

    (patch_dir / "solution.patch").write_text(
        f"diff --git a/app.py b/app.py\n+# host ref {secrets['home_linux']} contact ops@private.example\n+print('ok')\n",
        encoding="utf-8",
    )
    (verifier_dir / "reward.txt").write_text("0\n" if timed_out else "1\n", encoding="utf-8")
    (verifier_dir / "reward.json").write_text(
        json.dumps({"reward": 0.0 if timed_out else 1.0, "runner_home": secrets["home_mac"]}),
        encoding="utf-8",
    )
    (verifier_dir / "test-stdout.txt").write_text(
        f"Ran tests in /workspace/repo/data/sample.json (host {secrets['data_host']})\n",
        encoding="utf-8",
    )
    (run_dir / "eval_receipt_v2.json").write_text(
        json.dumps({"schema_version": "eval_receipt/v2", "trial_dir": secrets["data_host"]}),
        encoding="utf-8",
    )
    (run_dir / "hack-screen-summary.json").write_text(
        json.dumps({"status": "clean", "total_hits": 0}),
        encoding="utf-8",
    )

    # Strictly excluded artifacts that must NEVER enter the archive
    (trial_dir / "workspace" / "repo").mkdir(parents=True)
    (trial_dir / "workspace" / "repo" / "secret.py").write_text(f"KEY = '{secrets['openai']}'\n", encoding="utf-8")
    (trial_dir / "artifacts" / "workspace").mkdir(parents=True)
    (trial_dir / "artifacts" / "workspace" / "blob.bin").write_bytes(b"\x00\x01\x02" * 64)
    (agent_dir / "api-trajectory.jsonl").write_text('{"raw_http": true}\n', encoding="utf-8")
    (trial_dir / "traces.sqlite3").write_bytes(b"SQLite format 3\x00")
    (trial_dir / ".git").mkdir(parents=True)
    (trial_dir / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    (verifier_dir / "__pycache__").mkdir(parents=True)
    (verifier_dir / "__pycache__" / "check.cpython-312.pyc").write_bytes(b"\x00\x01")
    (verifier_dir / "stray.pyc").write_bytes(b"\x00\x02")
    (verifier_dir / "nested.tar.gz").write_bytes(b"\x1f\x8b\x08\x00")
    (verifier_dir / "nested.zip").write_bytes(b"PK\x03\x04")
    (trial_dir / "unlisted_notes.log").write_text("should not be included\n", encoding="utf-8")

    return run_dir


def _read_tar_members(tarball_path: Path) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    with tarfile.open(tarball_path, "r:gz") as tar:
        for info in tar.getmembers():
            if info.isfile():
                extracted = tar.extractfile(info)
                assert extracted is not None
                members[info.name] = extracted.read()
    return members


class PackTrajectoryTests(unittest.TestCase):
    def test_json_safe_redaction_preserves_escapes_and_excludes_forbidden_artifacts(self):
        secrets = _make_fake_secrets()
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            run_dir = _build_sample_run(tmp, include_sessions=True, timed_out=False)
            out_tar = tmp / "out" / "pr284-audit.tar.gz"
            summary_path = tmp / "out" / "summary.md"

            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = packer.main([
                    "--run-dir", str(run_dir),
                    "--out", str(out_tar),
                    "--pr", "284",
                    "--commit", "73be5ad",
                    "--summary-out", str(summary_path),
                ])

            self.assertEqual(rc, 0, f"stderr={buf_err.getvalue()}\nstdout={buf_out.getvalue()}")
            self.assertTrue(out_tar.is_file())
            self.assertTrue(Path(f"{out_tar}.sha256").is_file())
            self.assertTrue(Path(f"{out_tar}.manifest.json").is_file())
            self.assertTrue(summary_path.is_file())

            members = _read_tar_members(out_tar)
            expected_included = {
                "manifest.json",
                "eval_receipt_v2.json",
                "hack-screen-summary.json",
                "demo-task__trial01/result.json",
                "demo-task__trial01/agent/trajectory.json",
                "demo-task__trial01/agent/codex.txt",
                "demo-task__trial01/agent/sessions/2026/12/28/rollout-001.jsonl",
                "demo-task__trial01/artifacts/logs/artifacts/solution.patch",
                "demo-task__trial01/verifier/reward.txt",
                "demo-task__trial01/verifier/reward.json",
                "demo-task__trial01/verifier/test-stdout.txt",
            }
            self.assertEqual(set(members.keys()), expected_included)

            # Strictly verify none of the forbidden paths or raw secrets survived anywhere
            for rel_name, data in members.items():
                text = data.decode("utf-8")
                self.assertNotIn("\\[email removed]", text, f"corrupted JSON escape in {rel_name}")
                for secret_key, secret_val in secrets.items():
                    self.assertNotIn(secret_val, text, f"leaked {secret_key} in {rel_name}")

            # Verify JSON & JSONL re-parse cleanly with nested JSON escapes intact
            traj = json.loads(members["demo-task__trial01/agent/trajectory.json"].decode("utf-8"))
            msg = traj["steps"][0]["message"]
            self.assertIn('"[email removed]"', msg)
            self.assertIn("\\server\\share\\file", msg)
            self.assertIn("[bracketed]", msg)
            self.assertIn("<HOST_PATH>", msg)
            self.assertIn("https://<MODEL_API_HOST>:8443/v1", msg)
            self.assertIn("Bearer [REDACTED]", msg)
            # Container /workspace/repo/data/ path must NOT be mangled as host /data/
            cmd0 = traj["steps"][0]["tool_calls"][0]["arguments"]["cmd"]
            self.assertIn("/workspace/repo/data/sample.json", cmd0)
            self.assertIn("<HOST_PATH>", cmd0)

            # Verify nested JSON string in session function_call remains valid JSON
            sess_lines = members["demo-task__trial01/agent/sessions/2026/12/28/rollout-001.jsonl"].decode("utf-8").splitlines()
            self.assertEqual(len(sess_lines), 2)
            ev0 = json.loads(sess_lines[0])
            nested_args = json.loads(ev0["payload"]["arguments"])
            self.assertIn('\\"[email removed]\\"', nested_args["cmd"])
            self.assertIn("<HOST_PATH>", nested_args["cmd"])
            self.assertIn("https://<MODEL_API_HOST>/v1", nested_args["cmd"])

            # Verify safe public URLs and ML tokenizer keys were NOT corrupted
            codex_text = members["demo-task__trial01/agent/codex.txt"].decode("utf-8")
            self.assertIn("https://api.openai.com/v1", codex_text)
            self.assertIn("http://localhost:8000/health", codex_text)
            result_obj = json.loads(members["demo-task__trial01/result.json"].decode("utf-8"))
            self.assertEqual(result_obj["config"]["api_key"], "[REDACTED]")
            self.assertEqual(result_obj["config"]["eos_token"], "<|endoftext|>")
            self.assertEqual(result_obj["agent_result"]["n_input_tokens"], 12000)

            # Verify manifest stats & clean-room Markdown summary
            manifest = json.loads(members["manifest.json"].decode("utf-8"))
            self.assertEqual(manifest["pr"], "#284")
            self.assertEqual(manifest["commit"], "73be5ad")
            self.assertEqual(manifest["timeout_runs"], 0)
            self.assertEqual(manifest["warnings"], [])
            self.assertEqual(manifest["verification"]["secret_scan_hits"], 0)
            self.assertEqual(manifest["verification"]["json_parse_errors"], 0)
            self.assertEqual(manifest["aggregate_stats"]["sessions_vs_trajectory_coverage_ratio"], 1.0)

            summary_text = summary_path.read_text(encoding="utf-8")
            self.assertEqual(summary_text, buf_out.getvalue())
            self.assertIn("#284", summary_text)
            self.assertIn("73be5ad", summary_text)
            self.assertIn("SECRET_SCAN_HITS=0", summary_text)
            self.assertIn("JSON_PARSE_ERRORS=0", summary_text)
            self.assertIn("private maintainer upload", summary_text)
            for secret_val in secrets.values():
                self.assertNotIn(secret_val, summary_text)

    def test_secret_scan_and_json_parse_fail_closed_without_writing_tarball(self):
        secrets = _make_fake_secrets()
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            run_dir = _build_sample_run(tmp, include_sessions=True)
            out_tar = tmp / "blocked.tar.gz"

            # 1. Inject residual secret right before verification gate -> must fail closed and write NO tarball
            def inject_secret(scrubbed: dict[str, bytes]) -> None:
                scrubbed["demo-task__trial01/verifier/test-stdout.txt"] = (
                    f"leaked token {secrets['openai']}\n".encode("utf-8")
                )

            res = packer.pack_run_dir(
                run_dir,
                out_path=out_tar,
                _pre_verify_hook=inject_secret,
            )
            self.assertFalse(res["passed"])
            self.assertGreater(res["verification"]["secret_scan_hits"], 0)
            self.assertIsNone(res["tarball_path"])
            self.assertFalse(out_tar.exists())
            self.assertFalse(Path(f"{out_tar}.sha256").exists())

            # 2. Malformed JSONL in agent/sessions/ -> must fail closed with JSON_PARSE_ERRORS > 0
            bad_jsonl = run_dir / "demo-task__trial01" / "agent" / "sessions" / "2026" / "12" / "28" / "broken.jsonl"
            bad_jsonl.write_text('{"valid": true}\n{"broken": \\[email removed]}\n', encoding="utf-8")
            buf_out = io.StringIO()
            buf_err = io.StringIO()
            with redirect_stdout(buf_out), redirect_stderr(buf_err):
                rc = packer.main(["--run-dir", str(run_dir), "--out", str(out_tar)])
            self.assertEqual(rc, 1)
            self.assertIn("VERIFY_FAIL [json]", buf_err.getvalue())
            self.assertFalse(out_tar.exists())

    def test_missing_sessions_low_coverage_warning_and_timeout_count(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            # Case A: Missing agent/sessions/ and timed-out trial
            run_missing = _build_sample_run(tmp / "case_missing", include_sessions=False, timed_out=True)
            res_missing = packer.pack_run_dir(run_missing, out_path=tmp / "missing.tar.gz")
            self.assertTrue(res_missing["passed"])
            self.assertEqual(res_missing["manifest"]["timeout_runs"], 1)
            self.assertEqual(res_missing["manifest"]["aggregate_stats"]["sessions_vs_trajectory_coverage_ratio"], 0.0)
            self.assertTrue(
                any(w.startswith("MISSING_AGENT_SESSIONS:") for w in res_missing["warnings"]),
                res_missing["warnings"],
            )
            self.assertIn("MISSING_AGENT_SESSIONS:", res_missing["summary_markdown"])

            # Case B: Present agent/sessions/ with < 50% command coverage (1 session cmd vs 4 trajectory cmds = 25%)
            run_low = _build_sample_run(tmp / "case_low", include_sessions=True, timed_out=False)
            trial_dir = run_low / "demo-task__trial01"
            (trial_dir / "agent" / "trajectory.json").write_text(
                json.dumps({
                    "steps": [
                        {
                            "step_id": i,
                            "tool_calls": [{"function_name": "exec_command", "arguments": {"cmd": f"echo {i}"}}],
                        }
                        for i in range(4)
                    ]
                }),
                encoding="utf-8",
            )
            sess_file = trial_dir / "agent" / "sessions" / "2026" / "12" / "28" / "rollout-001.jsonl"
            sess_file.write_text(
                json.dumps({
                    "type": "response_item",
                    "payload": {"type": "function_call", "call_id": "c1", "name": "exec_command", "arguments": "{}"},
                }) + "\n",
                encoding="utf-8",
            )
            res_low = packer.pack_run_dir(run_low, out_path=tmp / "low.tar.gz")
            self.assertTrue(res_low["passed"])
            self.assertEqual(res_low["manifest"]["aggregate_stats"]["sessions_vs_trajectory_coverage_ratio"], 0.25)
            self.assertTrue(
                any(w.startswith("LOW_SESSION_COVERAGE:") for w in res_low["warnings"]),
                res_low["warnings"],
            )
            self.assertIn("LOW_SESSION_COVERAGE:", res_low["summary_markdown"])

    def test_deterministic_manifest_and_tarball_sha256_across_runs(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            run_dir = _build_sample_run(tmp, include_sessions=True)
            tar1 = tmp / "a" / "bundle.tar.gz"
            tar2 = tmp / "b" / "bundle.tar.gz"

            res1 = packer.pack_run_dir(run_dir, out_path=tar1, pr="284", commit="abc1234")
            # Perturb filesystem mtimes between runs to verify archive determinism
            for p in run_dir.rglob("*"):
                if p.is_file():
                    os.utime(p, (1700000000, 1700000123))
            res2 = packer.pack_run_dir(run_dir, out_path=tar2, pr="284", commit="abc1234")

            self.assertTrue(res1["passed"] and res2["passed"])
            self.assertEqual(res1["tarball_sha256"], res2["tarball_sha256"])
            self.assertEqual(tar1.read_bytes(), tar2.read_bytes())

            actual_sha = hashlib.sha256(tar1.read_bytes()).hexdigest()
            self.assertEqual(res1["tarball_sha256"], actual_sha)
            sidecar_text = Path(f"{tar1}.sha256").read_text(encoding="utf-8").strip()
            self.assertEqual(sidecar_text, f"{actual_sha}  bundle.tar.gz")

    def test_verify_only_mode_for_run_dir_and_existing_or_tampered_tarball(self):
        secrets = _make_fake_secrets()
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            run_dir = _build_sample_run(tmp, include_sessions=True)
            dry_out = tmp / "never-written.tar.gz"

            # 1. --verify-only on --run-dir must NOT write --out or sidecars
            buf_out = io.StringIO()
            with redirect_stdout(buf_out):
                rc_dry = packer.main([
                    "--run-dir", str(run_dir),
                    "--out", str(dry_out),
                    "--verify-only",
                ])
            self.assertEqual(rc_dry, 0)
            self.assertIn("(verify-only)", buf_out.getvalue())
            self.assertFalse(dry_out.exists())
            self.assertFalse(Path(f"{dry_out}.sha256").exists())

            # 2. Pack a real tarball, then verify it via --verify-only --out <tarball>
            real_out = tmp / "real.tar.gz"
            with redirect_stdout(io.StringIO()):
                rc_pack = packer.main(["--run-dir", str(run_dir), "--out", str(real_out), "--pr", "284"])
            self.assertEqual(rc_pack, 0)

            buf_verify = io.StringIO()
            with redirect_stdout(buf_verify):
                rc_verify = packer.main(["--verify-only", "--out", str(real_out)])
            self.assertEqual(rc_verify, 0)
            self.assertIn("PASS", buf_verify.getvalue())

            # 3. Tamper .sha256 sidecar -> --verify-only must fail closed (exit 1)
            sha_path = Path(f"{real_out}.sha256")
            sha_path.write_text("0" * 64 + "  real.tar.gz\n", encoding="utf-8")
            buf_err = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(buf_err):
                rc_bad_sha = packer.main(["--verify-only", "--out", str(real_out)])
            self.assertEqual(rc_bad_sha, 1)
            self.assertIn("VERIFY_FAIL [integrity]", buf_err.getvalue())

            # 4. Craft a tarball containing an unredacted secret & excluded workspace file -> must fail closed
            tampered_tar = tmp / "tampered.tar.gz"
            bad_members = {
                "demo-task__trial01/workspace/leak.txt": b"nope\n",
                "demo-task__trial01/result.json": json.dumps({"api_key": secrets["openai"]}).encode("utf-8"),
            }
            bad_manifest = {
                "schema_version": packer.SCHEMA_VERSION,
                "files": [
                    {
                        "path": k,
                        "size_bytes": len(v),
                        "sha256": hashlib.sha256(v).hexdigest(),
                    }
                    for k, v in sorted(bad_members.items())
                ],
                "aggregate_stats": {},
            }
            bad_members["manifest.json"] = json.dumps(bad_manifest).encode("utf-8")
            tampered_tar.write_bytes(packer.build_deterministic_tar_gz(bad_members))

            buf_err2 = io.StringIO()
            with redirect_stdout(io.StringIO()), redirect_stderr(buf_err2):
                rc_tampered = packer.main(["--verify-only", "--out", str(tampered_tar)])
            self.assertEqual(rc_tampered, 1)
            self.assertIn("VERIFY_FAIL [secret]", buf_err2.getvalue())
            self.assertIn("VERIFY_FAIL [excluded]", buf_err2.getvalue())

    def test_flat_sessions_symlinks_and_extra_redact_host(self):
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            run_dir = tmp / "flat-trial"
            (run_dir / "agent" / "sessions").mkdir(parents=True)
            (run_dir / "verifier").mkdir(parents=True)

            (run_dir / "result.json").write_text(
                json.dumps({"trial_name": "flat-trial", "verifier_result": {"rewards": {"reward": 0.75}}}),
                encoding="utf-8",
            )
            (run_dir / "agent" / "trajectory.json").write_text(
                json.dumps({
                    "steps": [
                        {
                            "step_id": 1,
                            "tool_calls": [
                                {"function_name": "Bash", "arguments": {"command": "echo https://custom-llm.edge.test/v1"}}
                            ],
                        }
                    ]
                }),
                encoding="utf-8",
            )
            (run_dir / "agent" / "sessions" / "claude-main.jsonl").write_text(
                json.dumps({
                    "type": "assistant",
                    "message": {
                        "content": [
                            {
                                "type": "tool_use",
                                "id": "tu_1",
                                "name": "Bash",
                                "input": {"command": "echo https://custom-llm.edge.test/v1"},
                            }
                        ]
                    },
                }) + "\n",
                encoding="utf-8",
            )
            (run_dir / "solution.patch").write_text("diff --git a/x.py b/x.py\n+x = 1\n", encoding="utf-8")
            (run_dir / "verifier" / "reward.txt").write_text("0.75\n", encoding="utf-8")

            outside_secret = tmp / "outside.txt"
            outside_secret.write_text("do not follow symlink\n", encoding="utf-8")
            os.symlink(outside_secret, run_dir / "verifier" / "linked.txt")

            out_tar = tmp / "flat.tar.gz"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = packer.main([
                    "--run-dir", str(run_dir),
                    "--out", str(out_tar),
                    "--extra-redact-host", "custom-llm.edge.test",
                ])
            self.assertEqual(rc, 0)
            members = _read_tar_members(out_tar)
            self.assertNotIn("verifier/linked.txt", members)
            self.assertIn("agent/sessions/claude-main.jsonl", members)
            self.assertIn("solution.patch", members)
            self.assertNotIn("custom-llm.edge.test", members["agent/trajectory.json"].decode("utf-8"))
            self.assertIn("https://<MODEL_API_HOST>/v1", members["agent/trajectory.json"].decode("utf-8"))

    def test_expanded_credentials_pem_userinfo_cli_flags_and_nested_keys_redacted(self):
        """Verify broad credential classes are redacted and pass the independent post-scrub scanner."""
        aws_secret = "wJalrXUtnFEMI/" + "K7MDENG/bPxRfiCY" + "zEXAMPLEKEY"
        stripe_live = "sk_" + "live_" + "51AbCdEfGhIjKlMnOpQrStUv"
        gitlab_pat = "glpat" + "-" + "AbCdEfGh1234567890xy"
        npm_tok = "npm" + "_" + "AbCdEfGhIjKlMnOpQrStUvWx"
        hf_tok = "hf" + "_" + "AbCdEfGhIjKlMnOpQrStUvWx"
        slack_b = "xoxb" + "-" + "1234567890-abcdef123456"
        google_k = "AIza" + "SyDaGmWKa4JsXZ-HjGw7ISLn_3namBGewQe"
        pw_special = "p@ss!W0rd#2026"
        pw_amp = "Tr0ub4dor&3xyzSECRET"
        pw_short = "hunter2"
        url_pw = "r3disPassSecret"
        cookie_val = "sessionid=abc987654321xyz"
        set_cookie_val = "auth_session=zyx987654321; HttpOnly; Secure"
        trunc_pem_body = "MIIEowIBAAKCAQEAnTruncatedKeyMaterialLineOne"
        pgp_body = "lQOYBGX1234567890PgpSecretBodyLineOne"
        codex_pem_body = "MIIEowIBAAKCAQEACodexPlainLineKeyMaterial"
        codex_short_body = "YWJjZGVm=="
        lit_nl_pem_body = "MIIEowIBAAKCAQEALiteralNewlineKeyBody"
        cat_n_pem_body = "MIIEowIBAAKCAQEACatNumberedKeyBody"
        wandb_hex = "0123456789abcdef0123456789abcdef"
        query_key_val = "qKeySecret987654321"
        account_key_val = "AzAccountKeySecret1234567890=="
        generic_hex_key = "deadbeef0123456789abcdef01234567"

        all_sensitive_values = [
            aws_secret,
            stripe_live,
            gitlab_pat,
            npm_tok,
            hf_tok,
            slack_b,
            google_k,
            pw_special,
            pw_amp,
            pw_short,
            url_pw,
            cookie_val,
            set_cookie_val,
            trunc_pem_body,
            pgp_body,
            codex_pem_body,
            codex_short_body,
            lit_nl_pem_body,
            cat_n_pem_body,
            wandb_hex,
            query_key_val,
            account_key_val,
            generic_hex_key,
            "10.20.30.40",
            "10.1.2.3",
            "list_secret_alpha",
            "nested_cred_beta",
            "argv_mysql_pass",
            "argv_api_secret",
            "curl_basic_pass",
            "camel_api_key_val",
            "camel_user_pass_val",
            "sshpass_secret_1",
            "docker_pass_2",
            "mysql_inline_pw",
            "openssl_pass_3",
            "netrc_pw_4",
            "mysql_env_pw_5",
            "db_pass_val_6",
            "hf_flag_val_7",
            "json_pwd_val",
            "json_pass_val",
        ]

        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            run_dir = tmp / "cred-run"
            trial_dir = run_dir / "demo__creds"
            (trial_dir / "agent" / "sessions").mkdir(parents=True)
            (trial_dir / "verifier").mkdir(parents=True)

            (trial_dir / "result.json").write_text(
                json.dumps({
                    "trial_name": "demo__creds",
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "aws_secret_access_key": aws_secret,
                    "openaiApiKey": "camel_api_key_val",
                    "userPassword": "camel_user_pass_val",
                    "password": ["list_secret_alpha"],
                    "credential": {"value": "nested_cred_beta"},
                    "pwd": "json_pwd_val",
                    "pass": "json_pass_val",
                    "key": generic_hex_key,
                    "normal_meta": {"key": "reward", "pass": "passed"},
                    "max_token": 1234567890,
                    "argv_demo": ["mysql", "--password", "argv_mysql_pass", "--api_key", "argv_api_secret"],
                    "ssh_argv": ["sshpass", "-p", "sshpass_secret_1", "ssh", "example.com"],
                    "curl_argv": ["curl", "-u", "admin:curl_basic_pass", "https://api.openai.com/v1"],
                }),
                encoding="utf-8",
            )
            (trial_dir / "agent" / "trajectory.json").write_text(
                json.dumps({
                    "steps": [
                        {
                            "step_id": 1,
                            "message": (
                                f"export AWS_SECRET_ACCESS_KEY={aws_secret} MYSQL_PWD=mysql_env_pw_5 DB_PASS=db_pass_val_6\n"
                                f"AccountKey={account_key_val}\n"
                                f"DB_PASSWORD='{pw_special}' DB_PASSWORD={pw_amp} PASSWORD={pw_short}\n"
                                f"curl -u admin:curl_basic_pass https://admin:{url_pw}@10.20.30.40:8443/r.git?key={query_key_val}\n"
                                f"redis://:{url_pw}@10.1.2.3:6379/0\n"
                                f"mysql -pmysql_inline_pw && docker login -p docker_pass_2\n"
                                f"openssl rsa -passin pass:openssl_pass_3 && wandb login {wandb_hex}\n"
                                f"machine example.com login alice password netrc_pw_4\n"
                                f"Cookie: {cookie_val}\n"
                                f"Set-Cookie: {set_cookie_val}\n"
                                f"tokens: {stripe_live} {gitlab_pat} {npm_tok} {hf_tok} {slack_b} {google_k}\n"
                                f"-----BEGIN " + "RSA PRIVATE KEY-----\n" + trunc_pem_body + "\n"
                                f"-----BEGIN " + "PGP PRIVATE KEY BLOCK-----\n" + pgp_body + "\n"
                                f"-----END " + "PGP PRIVATE KEY BLOCK-----\n"
                                f"-----BEGIN " + "RSA PRIVATE KEY-----\\n" + lit_nl_pem_body
                            ),
                            "tool_calls": [
                                {"function_name": "exec_command", "arguments": {"cmd": "tool --api-key argv_api_secret --hf-token hf_flag_val_7"}}
                            ],
                        }
                    ]
                }),
                encoding="utf-8",
            )
            (trial_dir / "agent" / "sessions" / "s1.jsonl").write_text(
                json.dumps({
                    "type": "response_item",
                    "payload": {
                        "type": "function_call",
                        "call_id": "c1",
                        "name": "exec_command",
                        "arguments": json.dumps({"cmd": "echo ok"}),
                    },
                }) + "\n",
                encoding="utf-8",
            )
            (trial_dir / "agent" / "codex.txt").write_text(
                "{\n"
                f"Cookie: {cookie_val}\n"
                f"Set-Cookie: {set_cookie_val}\n"
                "     1\t-----BEGIN " + "RSA PRIVATE KEY-----\n"
                "     2\t" + cat_n_pem_body + "\n"
                "     3\t" + codex_short_body + "\n"
                "     4\t-----END " + "RSA PRIVATE KEY-----\n"
                "-----BEGIN " + "RSA PRIVATE KEY-----\n"
                + codex_pem_body + "\n"
                + "-----END " + "RSA PRIVATE KEY-----\n",
                encoding="utf-8",
            )
            (trial_dir / "solution.patch").write_text(
                "diff --git a/app.py b/app.py\n"
                "+api_key=settings.default_key_name\n"
                "+AUTH_TOKEN = os.environ.get('X')\n"
                f"+LEAK = '{stripe_live}'\n",
                encoding="utf-8",
            )
            (trial_dir / "verifier" / "reward.txt").write_text("1\n", encoding="utf-8")

            out_tar = tmp / "creds.tar.gz"
            res = packer.pack_run_dir(run_dir, out_path=out_tar)
            self.assertTrue(res["passed"], res["verification"])
            self.assertEqual(res["verification"]["secret_scan_hits"], 0)
            self.assertEqual(res["verification"]["json_parse_errors"], 0)

            members = _read_tar_members(out_tar)
            for rel, raw in members.items():
                text = raw.decode("utf-8")
                for secret_val in all_sensitive_values:
                    self.assertNotIn(secret_val, text, f"leaked {secret_val!r} in {rel}")

            # Verify Cookie / Set-Cookie headers redacted cleanly without self-flagging
            codex_out = members["demo__creds/agent/codex.txt"].decode("utf-8")
            self.assertIn("Cookie: <REDACTED_COOKIE>", codex_out)
            self.assertIn("Set-Cookie: <REDACTED_COOKIE>", codex_out)

            # Verify code expressions in solution.patch stay intact while real secret is redacted
            patch_text = members["demo__creds/solution.patch"].decode("utf-8")
            self.assertIn("api_key=settings.default_key_name", patch_text)
            self.assertIn("AUTH_TOKEN = os.environ.get('X')", patch_text)
            self.assertIn("[REDACTED]", patch_text)

            # Verify benign metadata fields stay intact alongside redacted credential keys
            res_obj = json.loads(members["demo__creds/result.json"].decode("utf-8"))
            self.assertEqual(res_obj["max_token"], 1234567890)
            self.assertEqual(res_obj["normal_meta"]["key"], "reward")
            self.assertEqual(res_obj["normal_meta"]["pass"], "passed")
            self.assertEqual(res_obj["password"], ["[REDACTED]"])
            self.assertEqual(res_obj["credential"], {"value": "[REDACTED]"})
            self.assertEqual(res_obj["pwd"], "[REDACTED]")
            self.assertEqual(res_obj["pass"], "[REDACTED]")
            self.assertEqual(res_obj["key"], "[REDACTED]")

    def test_hardlinks_and_non_regular_files_excluded_fail_closed(self):
        """Verify hardlinks pointing outside run_dir and binary/archive files under verifier are excluded."""
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            outside = tmp / "outside_secret.txt"
            outside.write_text("TOP_SECRET_OUTSIDE_CONTENT\n", encoding="utf-8")

            run_dir = _build_sample_run(tmp / "run_root", include_sessions=True)
            verifier_dir = run_dir / "demo-task__trial01" / "verifier"
            os.link(outside, verifier_dir / "hard.txt")
            (verifier_dir / "ws.tar.zst").write_bytes(b"\x28\xb5\x2f\xfd" * 8)
            (verifier_dir / "state.sqlite").write_bytes(b"SQLite format 3\x00")
            (verifier_dir / "blob.bin").write_bytes(b"\x00\xff\xfe\xfd")

            out_tar = tmp / "safe.tar.gz"
            res = packer.pack_run_dir(run_dir, out_path=out_tar)
            self.assertTrue(res["passed"], res["verification"])
            members = _read_tar_members(out_tar)
            self.assertNotIn("demo-task__trial01/verifier/hard.txt", members)
            self.assertNotIn("demo-task__trial01/verifier/ws.tar.zst", members)
            self.assertNotIn("demo-task__trial01/verifier/state.sqlite", members)
            self.assertNotIn("demo-task__trial01/verifier/blob.bin", members)
            for data in members.values():
                self.assertNotIn(b"TOP_SECRET_OUTSIDE_CONTENT", data)
            breakdown = res["manifest"]["aggregate_stats"]["excluded_breakdown"]
            self.assertGreaterEqual(breakdown.get("hardlink-file", 0), 1)
            self.assertGreaterEqual(breakdown.get("excluded-binary-file", 0), 1)

    def test_unicode_line_separators_surrogates_nan_colliding_keys_and_verify_tarball_hardening(self):
        """Verify U+2028 handling, lone surrogates, NaN/Infinity rejection, key collision preservation, and duplicate member checks."""
        with tempfile.TemporaryDirectory() as raw_tmp:
            tmp = Path(raw_tmp)
            # 1. U+2028 inside JSONL, lone surrogate, and colliding redacted dict keys pack cleanly without crash
            run_u = tmp / "run_unicode"
            t_dir = run_u / "task__u1"
            (t_dir / "agent" / "sessions").mkdir(parents=True)
            (t_dir / "verifier").mkdir(parents=True)
            (t_dir / "result.json").write_text(
                json.dumps({
                    "trial_name": "task__u1",
                    "verifier_result": {"rewards": {"reward": 1.0}},
                    "colliding": {"a@b.co": 1, "c@d.co": 2},
                }),
                encoding="utf-8",
            )
            (t_dir / "agent" / "trajectory.json").write_text(
                '{"steps":[{"step_id":1,"message":"surrogate \\ud800 ok","tool_calls":[]}]}\n',
                encoding="utf-8",
            )
            (t_dir / "agent" / "sessions" / "u.jsonl").write_text(
                '{"type":"response_item","payload":{"type":"function_call","name":"exec","arguments":"{\\"txt\\":\\"a\\u2028b\\"}"}}\n',
                encoding="utf-8",
            )
            (t_dir / "verifier" / "reward.txt").write_text("1\n", encoding="utf-8")

            out_u = tmp / "u.tar.gz"
            res_u = packer.pack_run_dir(run_u, out_path=out_u)
            self.assertTrue(res_u["passed"], res_u["verification"])
            members_u = _read_tar_members(out_u)
            res_obj = json.loads(members_u["task__u1/result.json"].decode("utf-8"))
            self.assertEqual(len(res_obj["colliding"]), 2)

            # 2. NaN / Infinity in JSON MUST fail closed with JSON_PARSE_ERRORS > 0
            (t_dir / "result.json").write_text('{"reward": NaN, "big": 1e400}\n', encoding="utf-8")
            res_nan = packer.pack_run_dir(run_u, out_path=tmp / "nan.tar.gz")
            self.assertFalse(res_nan["passed"])
            self.assertGreater(res_nan["verification"]["json_parse_errors"], 0)

            # 3. Duplicate member names in tarball (first has secret, second clean) MUST fail verify_tarball
            dup_tar = tmp / "dup.tar.gz"
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf, mode="w:gz") as tar:
                for payload in (b"PASSWORD=supersecret\n", b"clean\n"):
                    info = tarfile.TarInfo(name="task__u1/verifier/a.txt")
                    info.size = len(payload)
                    tar.addfile(info, io.BytesIO(payload))
                m_bytes = json.dumps({"files": [{"path": "task__u1/verifier/a.txt", "size_bytes": 6, "sha256": hashlib.sha256(b"clean\n").hexdigest()}]}).encode("utf-8")
                m_info = tarfile.TarInfo(name="manifest.json")
                m_info.size = len(m_bytes)
                tar.addfile(m_info, io.BytesIO(m_bytes))
            dup_tar.write_bytes(buf.getvalue())

            ver_dup = packer.verify_tarball(dup_tar)
            self.assertFalse(ver_dup["passed"])
            self.assertTrue(any("duplicate" in e for e in ver_dup["verification"]["integrity_errors"]))

            # 4. Manifest without a valid 'files' list MUST fail verify_tarball
            bad_m_tar = tmp / "bad_manifest.tar.gz"
            bad_m_tar.write_bytes(packer.build_deterministic_tar_gz({
                "manifest.json": b'{"files": "not-a-list"}\n',
                "task__u1/verifier/reward.txt": b"1\n",
            }))
            ver_bad_m = packer.verify_tarball(bad_m_tar)
            self.assertFalse(ver_bad_m["passed"])
            self.assertTrue(any("files" in e for e in ver_bad_m["verification"]["integrity_errors"]))


if __name__ == "__main__":
    unittest.main()
