"""Exercise image routing through the real validation script without Docker/GPUs."""

import itertools
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import textwrap
import unittest


GITHUB_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(GITHUB_DIR.parent / "tools"))
from sync_collect_hooks import updated_config
REGISTRY = "ghcr.io/test-owner/ai-infra-bench-task-envs"
DIGEST = "sha256:" + "a" * 64

# Keep task discovery, hashing, case preparation, image checks and result parsing
# real. Replace only host hardware checks, GPU allocation, Docker and Harbor.
FAKE_COMMAND = r'''
import json
import os
from pathlib import Path
import sys
import tomllib

name, args = Path(sys.argv[0]).name, sys.argv[1:]
if name == "python3":
    if args[:2] == [".github/scripts/task_ci.py", "hardware-check"]:
        sys.exit(0)
    if args and Path(args[0]).name == "gpu_pool.py":
        name, args = "gpu_pool", args[1:]
    else:
        os.execv(sys.executable, [sys.executable, *args])

with open(os.environ["MOCK_LOG"], "a") as stream:
    stream.write(json.dumps([name, *args]) + "\n")

if name == "gpu_pool":
    command = args[args.index("--") + 1:]
    os.execvp(command[0], command)
elif name == "docker":
    ready = Path(os.environ["MOCK_IMAGE_READY"])
    if args[0] == "pull":
        if os.environ["MOCK_CACHE_HIT"] != "true":
            sys.exit(1)
        ready.touch()
    elif args[:2] == ["image", "inspect"]:
        if not ready.exists() and os.environ["MOCK_CACHE_HIT"] != "true":
            sys.exit(1)
        if "--format" in args:
            print(os.environ["MOCK_DIGEST"] if args[args.index("--format") + 1] == "{{.Id}}"
                  else os.environ["MOCK_REGISTRY"] + "@" + os.environ["MOCK_DIGEST"])
        else:
            print(json.dumps([{"Id": "sha256:local-image"}]))
    elif args[:2] == ["buildx", "build"]:
        expected_proxy = os.environ["MOCK_EXPECT_PROXY"]
        for key in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
            if os.environ.get(key) != expected_proxy:
                raise AssertionError((key, os.environ.get(key), expected_proxy))
        attempt_path = Path(os.environ["MOCK_BUILD_ATTEMPT"])
        attempt = int(attempt_path.read_text()) + 1 if attempt_path.exists() else 1
        attempt_path.write_text(str(attempt))
        if attempt <= int(os.environ["MOCK_BUILD_FAILURES"]):
            print(os.environ["MOCK_BUILD_ERROR"], file=sys.stderr)
            sys.exit(1)
        ready.touch()
    elif args[:3] == ["buildx", "imagetools", "inspect"]:
        print(json.dumps(os.environ["MOCK_DIGEST"]))
    elif args[0] not in ("push", "run"):
        raise AssertionError(args)
elif name == "harbor":
    task_dir = Path(args[args.index("--path") + 1])
    config = tomllib.loads((task_dir / "task.toml").read_text())
    assert config["artifacts"] == [], "CI must not download full checkout snapshots"
    with open(os.environ["MOCK_LOG"], "a") as stream:
        stream.write(json.dumps(["prepared_image", config["environment"]["docker_image"]]) + "\n")
    if os.environ["MOCK_HARBOR_FAIL"] == "true":
        sys.exit(1)
    job = Path(args[args.index("--jobs-dir") + 1]) / args[args.index("--job-name") + 1]
    job.mkdir(parents=True)
    reward = "0.0" if args[args.index("--agent") + 1] == "nop" else "1.0"
    (job / "result.json").write_text(json.dumps({"stats": {
        "n_completed_trials": 1, "n_errored_trials": 0,
        "evals": {"test": {"reward_stats": {"reward": {reward: ["trial"]}}}},
    }}))
elif name == "sleep":
    pass
else:
    raise AssertionError(name)
'''


FAKE_REVIEWED_RUNNER = r'''
# Only the Docker/profile materializer is substituted. Generic manifest validation,
# shell dispatch, resource arguments and final Harbor result checks remain real.
import json, os, shutil, subprocess, sys
from pathlib import Path
args = sys.argv[1:]
def value(flag): return args[args.index(flag)+1]
output=Path(value('--output')); output.mkdir(parents=True)
task=output/'task'; shutil.copytree(value('--task'),task)
assert '--no-artifacts' in args and '--delete' in args
config=(task/'task.toml').read_text().replace('artifacts = ["/workspace/repo"]','artifacts = []')
config=config.replace('[environment]\n','[environment]\ndocker_image = '+json.dumps(value('--image'))+'\n')
(task/'task.toml').write_text(config)
command=['harbor','run','--path',str(task),'--agent','nop' if '--base' in args else 'oracle',
         '--env','docker','--jobs-dir',str(output/'jobs'),'--job-name','reviewed-replay',
         '--n-concurrent','1','--cpus',value('--cpus'),'--memory',value('--memory'),'--delete']
if '--override-cpus' in args: command += ['--override-cpus',value('--override-cpus')]
subprocess.run(command,check=True)
'''


class ValidationImageTests(unittest.TestCase):
    def run_validation(
        self, *, gpus, cache_hit, publish, harbor_fail=False,
        build_failures=0, build_error="", expect_failure=False,
        reviewed=False, local_image=False, case_filter=None,
    ):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scripts = root / ".github/scripts"
            scripts.mkdir(parents=True)
            for name in ("task_ci.py", "run_task_validation.sh"):
                shutil.copy2(GITHUB_DIR / "scripts" / name, scripts / name)
            helpers = root / "tools"
            helpers.mkdir()
            for name in ("normalize_image_manifests.py", "normalize_task_configs.py", "sync_collect_hooks.py"):
                shutil.copy2(GITHUB_DIR.parent / "tools" / name, helpers / name)
            shutil.copy2(GITHUB_DIR / "runner-classes.json", scripts.parent)
            shutil.copy2(GITHUB_DIR / "projects.json", scripts.parent)
            task = root / "tasks/example-task"
            (task / "environment/lock").mkdir(parents=True)
            base = "a" * 40
            cutoff = "2026-01-01T00:00:00Z"
            lock = {"base_commit": base, "dependency_cutoff": cutoff, "output": {
                "path": "environment/lock/requirements.txt", "sha256": hashlib.sha256(b"").hexdigest(),
            }}
            inputs = {"Dockerfile": "FROM scratch\n", "lock/requirements.txt": "",
                      "lock/manifest.json": json.dumps(lock) + "\n"}
            for relative, content in inputs.items():
                (task / "environment" / relative).write_text(content)
            (task / "environment/image-manifest.json").write_text(json.dumps({
                "image_id": "sha256:" + "a" * 64,
                "files": {name: hashlib.sha256(content.encode()).hexdigest() for name, content in inputs.items()},
            }, indent=2) + "\n")
            (task / "validation").mkdir()
            manifest = {
                "schema_version": "ai_infra_bench_validation_cases.v2", "cases": [],
            }
            if reviewed:
                (task / 'validation/tools').mkdir()
                def reference(name, content):
                    (task / 'validation/tools' / name).write_text(content)
                    return {'path':'tools/'+name,'sha256':hashlib.sha256(content.encode()).hexdigest()}
                profile={'binding':reference('binding.py','# explicitly reviewed interface\n'),
                         'scenario':reference('scenario.py','# explicitly reviewed scenario\n'),
                         'review_evidence':reference('review.json','{"source":"test fixture"}\n')}
                manifest['reviewed_replay']={'runner':reference('replay.py',FAKE_REVIEWED_RUNNER),
                                             'cases':{'base':profile,'oracle':profile}}
            (task / "validation/ci-cases.json").write_text(json.dumps(manifest))
            (task / "instruction.md").write_text("Implement the example behavior.\n")
            for folder, files in {"solution": {"solve.sh": "exit 0\n", "oracle.patch": "test patch\n"},
                                  "tests": {"test.sh": "exit 0\n"}}.items():
                (task / folder).mkdir()
                for name, content in files.items():
                    (task / folder / name).write_text(content)
            config = (
                'schema_version = "1.4"\nartifacts = ["/workspace/repo"]\n'
                '[task]\nname = "ai-infra-bench/example-task"\nversion = "1.0.0"\n'
                'description = "Implement the example behavior."\nkeywords = ["vllm", "example"]\n'
                '[metadata]\ndomain = "inference"\ntask_type = "bugfix"\n'
                f'base_commit = "{base}"\ndependency_cutoff = "{cutoff}"\n'
                f'[environment]\ngpus = {gpus}\nworkdir = "/workspace/repo"\n'
                'cpus = 8\nmemory_mb = 16384\nstorage_mb = 51200\n'
            )
            if gpus:
                config += 'gpu_types = ["A100"]\n'
            config += (
                'network_mode = "no-network"\nbuild_timeout_sec = 10800\n'
                '[agent]\nuser = "agent"\ntimeout_sec = 36000\n'
                '[verifier]\ntimeout_sec = 7200\n'
            )
            config = updated_config(config)
            (task / "task.toml").write_text(config)

            # Both PR and manual discovery must expose the GPU count used by
            # workflow conditions, independently of the approval environment.
            for mode in ("pr", "manual"):
                result = subprocess.run([
                    sys.executable, "-c",
                    "from pathlib import Path; import json, task_ci; "
                    f"print(json.dumps(task_ci.matrix_entry(Path('tasks/example-task'), '{mode}')))",
                ], cwd=root, env=dict(os.environ, PYTHONPATH=str(scripts)),
                    check=True, capture_output=True, text=True)
                self.assertEqual(json.loads(result.stdout)["gpus"], gpus)
                expected_proxy = "http://127.0.0.1:7892" if gpus else ""
                self.assertEqual(json.loads(result.stdout)["data_proxy_url"], expected_proxy)

            bin_dir = root / "bin"
            bin_dir.mkdir()
            for name in ("python3", "docker", "harbor", "sleep"):
                executable = bin_dir / name
                executable.write_text(f"#!{sys.executable}\n" + textwrap.dedent(FAKE_COMMAND))
                executable.chmod(0o755)
            env = dict(os.environ)
            # GPU execution must also work outside GitHub without registry vars.
            for key in ("GHCR_REPOSITORY", "GITHUB_REPOSITORY_OWNER", "AI_INFRA_CASE_FILTER", "AI_INFRA_LOCAL_IMAGE"):
                env.pop(key, None)
            env.update({
                "PATH": f"{bin_dir}:{os.environ['PATH']}",
                "http_proxy": "http://127.0.0.1:7892",
                "https_proxy": "http://127.0.0.1:7892",
                "TASK_NAME": "example-task", "TARGET_PLATFORM": "linux/amd64",
                "PUBLISH_IMAGE": str(publish).lower(),
                "HARBOR_JOBS_DIR": str(root / "jobs"), "RUNNER_TEMP": str(root),
                "AI_INFRA_GPU_POOL_CONFIG": str(root / "pool.json"),
                "MOCK_LOG": str(root / "commands.jsonl"),
                "MOCK_IMAGE_READY": str(root / "image-ready"),
                "MOCK_BUILD_ATTEMPT": str(root / "build-attempt"),
                "MOCK_BUILD_FAILURES": str(build_failures),
                "MOCK_BUILD_ERROR": build_error,
                "MOCK_EXPECT_PROXY": "http://127.0.0.1:7892",
                "MOCK_CACHE_HIT": str(cache_hit).lower(),
                "MOCK_HARBOR_FAIL": str(harbor_fail).lower(),
                "MOCK_REGISTRY": REGISTRY, "MOCK_DIGEST": DIGEST,
            })
            if not gpus:
                # GitHub owner names may contain capitals; registry paths may not.
                env["GITHUB_REPOSITORY_OWNER"] = "Test-Owner"
            if local_image:
                env['AI_INFRA_LOCAL_IMAGE']=DIGEST
                (root/'image-ready').touch()
            if case_filter is not None:
                env['AI_INFRA_CASE_FILTER']=case_filter
            result = subprocess.run(
                ["bash", str(scripts / "run_task_validation.sh")],
                cwd=root, env=env, capture_output=True, text=True, timeout=20,
            )
            commands = [json.loads(line) for line in (root / "commands.jsonl").read_text().splitlines()]
            summary = root / "jobs/example-task/ci-summary.json"
            if harbor_fail or expect_failure:
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse(summary.exists())
                return None, commands
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertEqual((task / "task.toml").read_text(), config)
            self.assertEqual(list(root.glob("ai-infra-case.*")), [])
            summary = json.loads(summary.read_text())
            self.assertEqual(summary["cache_hit"], cache_hit if not gpus and not local_image else False)
            builds = [cmd for cmd in commands if cmd[:3] == ["docker", "buildx", "build"]]
            expected_builds = 0 if local_image or (not gpus and cache_hit) else build_failures + 1
            self.assertEqual(len(builds), expected_builds)
            if builds:
                self.assertEqual(builds[0][builds[0].index("--tag") + 1], summary["image"])
                self.assertIn("--load", builds[0])
            harbor = [cmd for cmd in commands if cmd[0] == "harbor"]
            self.assertEqual(len(harbor), len(case_filter.split(',')) if case_filter else 2)
            expected_env = "ci_gpu_docker:LeasedGpuDockerEnvironment" if gpus else "docker"
            self.assertTrue(all(cmd[cmd.index("--env") + 1] == expected_env for cmd in harbor))
            self.assertTrue(all(cmd[cmd.index("--cpus") + 1] == "limit" for cmd in harbor))
            self.assertTrue(all(cmd[cmd.index("--memory") + 1] == "limit" for cmd in harbor))
            if gpus:
                self.assertTrue(all("--override-cpus" not in cmd for cmd in harbor))
            else:
                self.assertTrue(all(cmd[cmd.index("--override-cpus") + 1] == "4" for cmd in harbor))
            self.assertEqual(sum(cmd[0] == "gpu_pool" for cmd in commands), 2 if gpus else 0)
            return summary, commands

    def test_reviewed_profiles_use_real_ci_dispatch_and_explicit_local_subset(self):
        summary, commands = self.run_validation(gpus=0,cache_hit=False,publish=False,
            reviewed=True,local_image=True,case_filter='oracle')
        self.assertTrue(summary['partial_selection'])
        self.assertEqual(summary['local_runtime_image'],DIGEST)
        self.assertEqual(summary['cases'],[{'name':'oracle','expected_reward':1,'reviewed_replay':True}])
        self.assertFalse(any(cmd[:2] in (['docker','pull'],['docker','push'],['docker','buildx']) for cmd in commands))
        self.assertEqual([cmd[1] for cmd in commands if cmd[0]=='prepared_image'],[DIGEST])

    def test_reviewed_full_known_inventory_preserves_publication_checks(self):
        summary, commands = self.run_validation(gpus=0,cache_hit=False,publish=True,reviewed=True)
        self.assertFalse(summary['partial_selection'])
        self.assertEqual([case['name'] for case in summary['cases']],['base','oracle'])
        self.assertTrue(summary['published'])

    def test_local_image_is_never_published(self):
        summary, commands = self.run_validation(gpus=0,cache_hit=False,publish=True,reviewed=True,local_image=True)
        self.assertFalse(summary['published'])
        self.assertFalse(any(cmd[:2]==['docker','push'] for cmd in commands))

    def test_gpu_uses_local_images_even_when_publication_is_requested(self):
        for gpus, cache_hit, publish in itertools.product((1, 2, 4), (False, True), (False, True)):
            with self.subTest(gpus=gpus, cache_hit=cache_hit, publish=publish):
                summary, commands = self.run_validation(gpus=gpus, cache_hit=cache_hit, publish=publish)
                expected_image = f"ai-infra-bench-task-envs:example-task-{summary['environment_key']}"
                self.assertEqual(summary["image"], expected_image)
                self.assertFalse(summary["published"])
                self.assertEqual(summary["registry_digest"], "")
                self.assertFalse(any(cmd[:2] in (["docker", "pull"], ["docker", "push"]) for cmd in commands))
                self.assertFalse(any(cmd[:3] == ["docker", "buildx", "imagetools"] for cmd in commands))
                self.assertNotIn("ghcr.io", json.dumps(commands))
                # The single inspect is the mandatory post-build image check;
                # there must be no pre-build cache lookup for GPU images.
                self.assertEqual(sum(cmd[:3] == ["docker", "image", "inspect"] for cmd in commands), 1)
                self.assertEqual([cmd[1] for cmd in commands if cmd[0] == "prepared_image"], [summary["image"]] * 2)

    def test_cpu_retains_registry_cache_and_publication(self):
        for cache_hit, publish in itertools.product((False, True), repeat=2):
            with self.subTest(cache_hit=cache_hit, publish=publish):
                summary, commands = self.run_validation(gpus=0, cache_hit=cache_hit, publish=publish)
                image = f"{REGISTRY}:example-task-{summary['environment_key']}"
                self.assertEqual(summary["image"], image)
                self.assertIn(["docker", "pull", image], commands)
                should_publish = publish and not cache_hit
                self.assertEqual(summary["published"], should_publish)
                self.assertEqual(["docker", "push", image] in commands, should_publish)
                self.assertEqual(summary["registry_digest"], DIGEST if cache_hit or should_publish else "")
                runtime_image = f"{REGISTRY}@{DIGEST}" if cache_hit else image
                self.assertEqual([cmd[1] for cmd in commands if cmd[0] == "prepared_image"], [runtime_image] * 2)

    def test_failed_validation_never_publishes(self):
        for gpus in (0, 1):
            with self.subTest(gpus=gpus):
                _, commands = self.run_validation(gpus=gpus, cache_hit=False, publish=True, harbor_fail=True)
                self.assertFalse(any(cmd[:2] == ["docker", "push"] for cmd in commands))

    def test_gpu_cache_miss_builds_locally(self):
        summary, commands = self.run_validation(
            gpus=2, cache_hit=False, publish=False,
        )
        self.assertTrue(summary["image"].startswith("ai-infra-bench-task-envs:example-task-"))
        self.assertEqual(len([cmd for cmd in commands if cmd[:3] == ["docker", "buildx", "build"]]), 1)
        self.assertFalse(any(cmd[:2] == ["docker", "pull"] for cmd in commands))

    def test_build_retries_transient_network_failures(self):
        errors = (
            "error: RPC failed; curl 56 GnuTLS recv error (-110)",
            "OpenSSL SSL_read: SSL_ERROR_SYSCALL, errno 0",
            "SSL routines::unexpected eof while reading",
        )
        for error in errors:
            with self.subTest(error=error):
                _, commands = self.run_validation(
                    gpus=1, cache_hit=False, publish=False,
                    build_failures=2, build_error=error,
                )
                builds = [
                    cmd for cmd in commands
                    if cmd[:3] == ["docker", "buildx", "build"]
                ]
                self.assertEqual(len(builds), 3)

    def test_build_does_not_retry_non_network_failures(self):
        _, commands = self.run_validation(
            gpus=1, cache_hit=False, publish=False, build_failures=1,
            build_error="compiler error", expect_failure=True,
        )
        builds = [cmd for cmd in commands if cmd[:3] == ["docker", "buildx", "build"]]
        self.assertEqual(len(builds), 1)


if __name__ == "__main__":
    unittest.main()
