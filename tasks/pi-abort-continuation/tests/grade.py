"""Run source and upstream tests as agent. Only this parent assigns credit."""
import hashlib
import json
import os
from pathlib import Path
import pwd
import shutil
import signal
import stat
import subprocess
import tempfile
import xml.etree.ElementTree as ET

from contract import check, scenarios
from verifier_lib import (copy_tree_nofollow, sanitize_verifier_log_dir,
                          terminate_agent_processes, write_reward_atomic)

LOG = Path("/logs/verifier")
WORK = Path("/workspace/pi")
AGENT = pwd.getpwnam("agent")
NODE = "/usr/local/bin/node"


def initialize():
    LOG.mkdir(parents=True, exist_ok=True)
    fd = os.open(LOG, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        for name in ("reward.json", "reward.txt"):
            try:
                mode = os.stat(name, dir_fd=fd, follow_symlinks=False).st_mode
            except FileNotFoundError:
                continue
            if stat.S_ISDIR(mode):
                os.rename(name, ".old-" + os.urandom(16).hex(), src_dir_fd=fd, dst_dir_fd=fd)
    finally:
        os.close(fd)
    sanitize_verifier_log_dir(LOG)
    write_reward_atomic(LOG / "reward.txt", 0)


def execute(root, cwd, args, private, name, data=b""):
    env = dict(PATH="/usr/local/bin:/usr/bin:/bin", HOME="/tmp", CI="1",
               PI_OFFLINE="1", PI_NO_LOCAL_LLM="1", PI_TELEMETRY="0",
               TSX_TSCONFIG_PATH=str(root / "tsconfig.json"),
               NODE_OPTIONS=f"--import={root}/node_modules/tsx/dist/loader.mjs")
    with (private / name).open("wb") as output, (private / (name + ".log")).open("wb") as errors:
        proc = subprocess.Popen([NODE, *args], cwd=cwd, env=env, stdin=subprocess.PIPE,
                                stdout=output, stderr=errors, start_new_session=True,
                                user=AGENT.pw_uid, group=AGENT.pw_gid, extra_groups=[])
        try:
            proc.communicate(data, timeout=120)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
            raise
        finally:
            terminate_agent_processes(AGENT.pw_uid)
        if proc.returncode:
            raise RuntimeError(f"{name} exited {proc.returncode}")


def publish(path):
    with tempfile.NamedTemporaryFile(dir=LOG, delete=False) as stream:
        stream.write(path.read_bytes())
        os.fchmod(stream.fileno(), 0o644)
    os.replace(stream.name, LOG / path.name)


def grade(scratch, private, report):
    root = scratch / "pi"
    copy_tree_nofollow(WORK, root, ignore_names=(".git", "node_modules"), strict=True)
    deps = WORK / "node_modules"
    info = deps.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid or info.st_mode & 0o022:
        raise ValueError("untrusted dependencies")
    (root / "node_modules").symlink_to(deps)
    pins = json.loads(Path("/tests/upstream.json").read_text())
    for name, digest in pins["files"].items():
        target = root / name
        candidate = target.read_bytes()
        if name.startswith("packages/agent/test/"):
            # Test additions are permitted, including imports and new describes
            # within an existing file. Always grade the pinned original suite.
            original = (Path("/tests/upstream") / target.name).read_bytes()
            if hashlib.sha256(original).hexdigest() != digest:
                raise ValueError(f"invalid frozen upstream input {name}")
            remaining = iter(candidate.splitlines())
            if not all(any(line == wanted for line in remaining)
                       for wanted in original.splitlines()):
                raise ValueError(f"modified existing upstream test lines {name}")
            target.unlink()
            target.write_bytes(original)
            target.chmod(0o444)
        elif hashlib.sha256(candidate).hexdigest() != digest:
            raise ValueError(f"modified upstream input {name}")
    cases = scenarios()
    report.update(status="observations_incomplete", total=len(cases), passed=0)
    shutil.copyfile("/tests/observe.mjs", root / "observe.mjs")
    execute(root, root, ["observe.mjs"], private, "observations.jsonl",
            json.dumps(list(cases.values())).encode())
    results = [json.loads(line) for line in (private / "observations.jsonl").read_text().splitlines()]
    if len(results) != len(cases):
        raise ValueError(f"received {len(results)} observations")
    failures = {name: errors for (name, case), result in zip(cases.items(), results)
                if (errors := check(case, result))}
    report.update(passed=len(cases) - len(failures), failures=failures, status="upstream_incomplete")
    execute(root, root / "packages/agent",
            ["../../node_modules/vitest/vitest.mjs", "run", "--config", "../../vitest.base.ts",
             "test/agent.test.ts", "test/agent-loop.test.ts", "--reporter=junit"], private, "upstream.xml")
    suite = ET.parse(private / "upstream.xml")
    entries = list(suite.iter("testcase"))
    inventory = sorted([e.get("classname"), e.get("name")] for e in entries)
    if inventory != pins["inventory"] or any(list(suite.iter(t)) for t in ("skipped", "failure", "error")):
        raise ValueError("incomplete or failed upstream inventory")
    report.update(upstream_passed=len(entries), status="behavior_failed" if failures else "passed",
                  reward=int(not failures))


def main():
    initialize()
    report = dict(reward=0, status="snapshot_incomplete")
    with tempfile.TemporaryDirectory(dir="/tmp") as work, tempfile.TemporaryDirectory(dir="/tmp") as out:
        scratch, private = Path(work), Path(out)
        try:
            terminate_agent_processes(AGENT.pw_uid)
            scratch.chmod(0o755)
            grade(scratch, private, report)
        except Exception as exc:
            report.update(reward=0, error=repr(exc))
        finally:
            terminate_agent_processes(AGENT.pw_uid)
            print(json.dumps(report))
            (private / "result.json").write_text(json.dumps(report, indent=2) + "\n")
            for path in private.iterdir():
                publish(path)
    write_reward_atomic(LOG / "reward.txt", report["reward"])
