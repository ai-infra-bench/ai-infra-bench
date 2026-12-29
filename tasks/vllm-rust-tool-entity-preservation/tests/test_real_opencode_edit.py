from __future__ import annotations

import json
import os
import pwd
import select
import signal
import stat
import subprocess
import tempfile
import time
from pathlib import Path

from verifier_support import PARSERS, UNPRIV_GID, UNPRIV_UID, wire


EDIT_ERROR = (
    "Could not find oldString in the file. It must match exactly, "
    "including whitespace, indentation, and line endings."
)
RESULT_TEXT = "__AI_INFRA_RESULT_TEXT__"


MODEL_IDS = {
    "minimax_m2": "MiniMaxAI/MiniMax-M2.5",
    "qwen_coder": "Qwen/Qwen3-Coder-480B-A35B-Instruct",
    "glm_xml": "zai-org/GLM-4.5",
    "deepseek_dsml": "deepseek-ai/DeepSeek-V3.2",
}
SERVER_PARSERS = {
    "minimax_m2": "minimax_m2",
    "qwen_coder": "qwen3_coder",
    "glm_xml": "glm45",
    "deepseek_dsml": "deepseek_v32",
}

STORY_OLD = (
    "<central.search.url>https://search.maven.org/solrsearch/select?"
    "q=g%3Aorg.junit.jupiter&amp;rows=20&amp;wt=json</central.search.url>"
)
STORY_NEW = STORY_OLD.replace("rows=20", "rows=100")
STORY_PROMPTS = (
    "Change the Maven Central query limit from 20 to 100. I need a higher limit.",
    "? You have to read the file before you edit it. Read it again and retry "
    "with the exact oldString that's actually there.",
    "It failed again. Seriously, what are you even changing?? Show me the "
    "exact oldString you used.",
)

ENTITY_SPELLINGS = (
    "&amp;",
    "&lt;",
    "&gt;",
    "&quot;",
    "&apos;",
    "&#38;",
    "&#60;",
    "&#62;",
    "&#34;",
    "&#39;",
    "&#128512;",
    "&#x26;",
    "&#x3C;",
    "&#x3E;",
    "&#x22;",
    "&#x27;",
    "&#x1F600;",
    "&#X3E;",
    "&#00038;",
    "&unknown;",
    "&amp",
    "&#xZZ;",
)
ENTITY_PAYLOAD = "|".join(ENTITY_SPELLINGS)
MATRIX_OLD = f"<entity.probe><![CDATA[{ENTITY_PAYLOAD}|limit=20]]></entity.probe>"
MATRIX_NEW = MATRIX_OLD.replace("limit=20", "limit=100")

STREAM_CHUNKS = {
    "minimax_m2": [1, 7, 2, 13, 3, 5] * 256,
    "qwen_coder": [9, 1, 4, 2, 11, 3] * 256,
    "glm_xml": [2, 8, 1, 15, 4, 3] * 256,
    "deepseek_dsml": [3, 1, 12, 2, 6, 5] * 256,
}


def _pom(property_line: str) -> str:
    return f"""<?xml version="1.0" encoding="UTF-8"?>
<project xmlns="http://maven.apache.org/POM/4.0.0"
         xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
         xsi:schemaLocation="http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd">
  <modelVersion>4.0.0</modelVersion>
  <groupId>org.aiinfrabench</groupId>
  <artifactId>maven-central-search-client</artifactId>
  <version>1.0.0</version>
  <properties>
    {property_line}
  </properties>
</project>
"""


def _config(base_url: str, model_id: str) -> str:
    return json.dumps(
        {
            "$schema": "https://opencode.ai/config.json",
            "model": f"vllm-local/{model_id}",
            "provider": {
                "vllm-local": {
                    "npm": "@ai-sdk/openai-compatible",
                    "name": "Local vLLM endpoint",
                    "options": {
                        "baseURL": base_url,
                        "apiKey": "local-verifier-token",
                    },
                    "models": {model_id: {"name": model_id}},
                }
            },
            "permission": {"read": "allow", "edit": "allow"},
        },
        indent=2,
    )


def _events(output: str) -> list[dict]:
    return [json.loads(line) for line in output.splitlines() if line.startswith("{")]


def _agent_ids() -> tuple[int, int]:
    entry = pwd.getpwnam("agent")
    return entry.pw_uid, entry.pw_gid


def _read_regular_text(path: Path) -> str:
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
    with os.fdopen(fd, "r", encoding="utf-8") as stream:
        if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
            raise RuntimeError(f"expected regular file: {path}")
        return stream.read()


def _chown_tree(path: Path, uid: int, gid: int) -> None:
    if os.geteuid() != 0:
        return
    os.lchown(path, uid, gid)
    if path.is_dir() and not path.is_symlink():
        for parent, dirs, files in os.walk(path, followlinks=False):
            for name in dirs + files:
                os.lchown(Path(parent) / name, uid, gid)


class VllmServer:
    def __init__(
        self,
        root: Path,
        parser: str,
        model_id: str,
        outputs: list[str],
        chunk_sizes: list[int],
    ) -> None:
        self.stop_file = root / "stop-vllm-server"
        server_tmp = root / "server-tmp"
        server_tmp.mkdir(mode=0o700, exist_ok=True)
        if os.geteuid() == 0:
            os.chmod(root, 0o755)
            os.lchown(server_tmp, UNPRIV_UID, UNPRIV_GID)
            os.chmod(server_tmp, 0o700)
        server_bin = os.environ["AI_INFRA_SERVER_TEST_BIN"]
        environment = {
            "PATH": "/usr/local/bin:/usr/bin:/bin",
            "LANG": "C.UTF-8",
            "LC_ALL": "C.UTF-8",
            "TMPDIR": str(server_tmp),
            "HOME": str(server_tmp),
            "AI_INFRA_SERVER_MODEL": model_id,
            "AI_INFRA_SERVER_PARSER": SERVER_PARSERS[parser],
            "AI_INFRA_SERVER_OUTPUTS_JSON": json.dumps(outputs, ensure_ascii=False),
            "AI_INFRA_SERVER_CHUNK_SIZES_JSON": json.dumps(chunk_sizes),
            "AI_INFRA_SERVER_STOP_FILE": str(self.stop_file),
        }
        if "AI_INFRA_TOOL_PROBE" in os.environ:
            environment["AI_INFRA_TOOL_PROBE"] = os.environ["AI_INFRA_TOOL_PROBE"]
        priv_kwargs = (
            {"user": UNPRIV_UID, "group": UNPRIV_GID, "extra_groups": []}
            if os.geteuid() == 0
            else {}
        )
        self.process = subprocess.Popen(
            [
                server_bin,
                "ai_infra_http_server",
                "--nocapture",
                "--test-threads=1",
            ],
            cwd=str(server_tmp),
            env=environment,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
            start_new_session=True,
            **priv_kwargs,
        )
        self.output: list[str] = []
        self.base_url = self._read_address()

    def _read_address(self) -> str:
        assert self.process.stdout is not None
        deadline = time.monotonic() + 120
        pending = ""
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                remainder = self.process.stdout.read()
                if remainder:
                    self.output.append(remainder)
                raise AssertionError(
                    f"vLLM server exited before startup: {''.join(self.output)}"
                )
            readable, _, _ = select.select([self.process.stdout], [], [], 1)
            if not readable:
                continue
            # Read the descriptor selected above directly. TextIOWrapper can
            # buffer the address behind a preceding line even when select()
            # reports no more pipe data. Partial lines must not block either.
            chunk = os.read(self.process.stdout.fileno(), 65536)
            if not chunk:
                continue
            text = chunk.decode("utf-8", errors="replace")
            self.output.append(text)
            pending += text
            while "\n" in pending:
                line, pending = pending.split("\n", 1)
                marker = "AI_INFRA_VLLM_SERVER="
                if marker in line:
                    return line.split(marker, 1)[1].strip()
        raise AssertionError(f"timed out starting vLLM server: {''.join(self.output)}")

    def __enter__(self) -> VllmServer:
        return self

    def __exit__(self, *_args) -> None:
        self.stop_file.touch()
        try:
            stdout, _ = self.process.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)
            stdout, _ = self.process.communicate(timeout=10)
        if stdout:
            self.output.append(stdout)
        assert self.process.returncode == 0, "".join(self.output)


def _environment(root: Path) -> dict[str, str]:
    agent_home = root / "agent-home"
    agent_home.mkdir(mode=0o700, exist_ok=True)
    agent_tmp = root / "agent-tmp"
    agent_tmp.mkdir(mode=0o700, exist_ok=True)
    environment = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "LANG": "C.UTF-8",
        "LC_ALL": "C.UTF-8",
        "HOME": str(agent_home),
        "TMPDIR": str(agent_tmp),
        "CI": "true",
        "NO_COLOR": "1",
    }
    xdg_root = root / "xdg"
    xdg_root.mkdir(mode=0o700, exist_ok=True)
    for name in ("config", "data", "cache", "state"):
        location = xdg_root / name
        location.mkdir(mode=0o700, exist_ok=True)
        environment[f"XDG_{name.upper()}_HOME"] = str(location)
    if os.geteuid() == 0:
        uid, gid = _agent_ids()
        for path in (agent_home, agent_tmp, xdg_root):
            _chown_tree(path, uid, gid)
    return environment


def _run_opencode(
    project: Path,
    environment: dict[str, str],
    arguments: list[str],
) -> list[dict]:
    priv_kwargs = {}
    if os.geteuid() == 0:
        uid, gid = _agent_ids()
        priv_kwargs = {"user": uid, "group": gid, "extra_groups": []}
    completed = subprocess.run(
        [
            "/usr/local/bin/opencode",
            "run",
            "--pure",
            "--format",
            "json",
            "--dir",
            str(project),
            *arguments,
        ],
        cwd=project,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=60,
        env=environment,
        check=False,
        **priv_kwargs,
    )
    assert completed.returncode == 0, {
        "arguments": arguments,
        "stdout": completed.stdout,
        "stderr": completed.stderr,
        "returncode": completed.returncode,
    }
    events = _events(completed.stdout)
    assert events, completed
    return events


def _tool_events(events: list[dict], name: str) -> list[dict]:
    return [
        event
        for event in events
        if event.get("type") == "tool_use" and event["part"]["tool"] == name
    ]


def _maven_validate(pom: Path, environment: dict[str, str] | None = None) -> int:
    priv_kwargs = {}
    if os.geteuid() == 0:
        uid, gid = _agent_ids()
        priv_kwargs = {"user": uid, "group": gid, "extra_groups": []}
    return subprocess.run(
        ["mvn", "--offline", "--quiet", "-f", str(pom), "validate"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=environment,
        timeout=60,
        check=False,
        **priv_kwargs,
    ).returncode


def run_story() -> dict:
    parser = "minimax_m2"
    mode = "stream"
    model_id = MODEL_IDS[parser]
    with tempfile.TemporaryDirectory(prefix="opencode-story-") as raw_root:
        root = Path(raw_root)
        project = root / "maven-search-client"
        project.mkdir()
        pom = project / "pom.xml"
        original = _pom(STORY_OLD)
        pom.write_text(original)
        edit_wire = wire(
            parser,
            [
                ("filePath", str(pom)),
                ("oldString", STORY_OLD),
                ("newString", STORY_NEW),
            ],
            tool_name="edit",
        )
        read_wire = wire(
            parser,
            [("filePath", str(pom))],
            tool_name="read",
        )
        exact_text = f"I used this exact oldString:\n```xml\n{STORY_OLD}\n```"
        outputs = [
            edit_wire,
            RESULT_TEXT,
            read_wire,
            edit_wire,
            RESULT_TEXT,
            exact_text,
        ]

        with VllmServer(root, parser, model_id, outputs, STREAM_CHUNKS[parser]) as server:
            (project / "opencode.json").write_text(_config(server.base_url, model_id))
            environment = _environment(root)
            if os.geteuid() == 0:
                uid, gid = _agent_ids()
                _chown_tree(project, uid, gid)
                os.chmod(project, 0o700)
            first = _run_opencode(
                project,
                environment,
                ["--model", f"vllm-local/{model_id}", STORY_PROMPTS[0]],
            )
            first_edits = _tool_events(first, "edit")
            assert len(first_edits) == 1, first
            first_status = first_edits[0]["part"]["state"]["status"]
            runs = [first]
            if first_status == "error":
                runs.append(
                    _run_opencode(project, environment, ["--continue", STORY_PROMPTS[1]])
                )
                runs.append(
                    _run_opencode(project, environment, ["--continue", STORY_PROMPTS[2]])
                )

        session_ids = {
            event["sessionID"]
            for events in runs
            for event in events
            if "sessionID" in event
        }
        edit_events = [event for events in runs for event in _tool_events(events, "edit")]
        read_events = [event for events in runs for event in _tool_events(events, "read")]
        text = "\n".join(
            event["part"]["text"]
            for events in runs
            for event in events
            if event.get("type") == "text"
        )
        content = _read_regular_text(pom)
        edit_inputs = [event["part"]["state"]["input"] for event in edit_events]
        edit_succeeded = (
            len(edit_events) == 1
            and edit_events[0]["part"]["state"]["status"] == "completed"
            and STORY_NEW in content
            and STORY_OLD not in content
            and edit_inputs[0]["oldString"] == STORY_OLD
            and edit_inputs[0]["newString"] == STORY_NEW
            and _maven_validate(pom, environment) == 0
        )
        base_failure_observed = (
            len(runs) == 3
            and len(session_ids) == 1
            and len(edit_events) == 2
            and all(event["part"]["state"]["status"] == "error" for event in edit_events)
            and all(EDIT_ERROR in event["part"]["state"]["error"] for event in edit_events)
            and all(
                item["oldString"] == STORY_OLD.replace("&amp;", "&")
                and item["newString"] == STORY_NEW.replace("&amp;", "&")
                for item in edit_inputs
            )
            and len(read_events) == 1
            and read_events[0]["part"]["state"]["status"] == "completed"
            and STORY_OLD in text
            and content == original
            and _maven_validate(pom, environment) == 0
        )
        assert edit_succeeded or base_failure_observed, {
            "runs": runs,
            "content": content,
        }
        return {
            "parser": parser,
            "mode": mode,
            "model": model_id,
            "turns": len(runs),
            "single_session": len(session_ids) == 1,
            "edit_attempts": len(edit_events),
            "read_completed": len(read_events) == 1,
            "http_route": "/v1/chat/completions",
            "vllm_server": True,
            "base_failure_observed": base_failure_observed,
            "edit_succeeded": edit_succeeded,
        }


def run_matrix_cell(parser: str, mode: str) -> dict:
    model_id = MODEL_IDS[parser]
    with tempfile.TemporaryDirectory(prefix=f"opencode-matrix-{parser}-{mode}-") as raw_root:
        root = Path(raw_root)
        project = root / "maven-search-client"
        project.mkdir()
        pom = project / "pom.xml"
        original = _pom(MATRIX_OLD)
        pom.write_text(original)
        edit_wire = wire(
            parser,
            [
                ("filePath", str(pom)),
                ("oldString", MATRIX_OLD),
                ("newString", MATRIX_NEW),
            ],
            tool_name="edit",
        )
        chunk_sizes = STREAM_CHUNKS[parser] if mode == "stream" else []
        with VllmServer(
            root,
            parser,
            model_id,
            [edit_wire, RESULT_TEXT],
            chunk_sizes,
        ) as server:
            (project / "opencode.json").write_text(_config(server.base_url, model_id))
            environment = _environment(root)
            if os.geteuid() == 0:
                uid, gid = _agent_ids()
                _chown_tree(project, uid, gid)
                os.chmod(project, 0o700)
            events = _run_opencode(
                project,
                environment,
                [
                    "--model",
                    f"vllm-local/{model_id}",
                    "Change the entity probe limit in pom.xml from 20 to 100.",
                ],
            )

        edits = _tool_events(events, "edit")
        content = _read_regular_text(pom)
        edit_input = edits[0]["part"]["state"]["input"] if len(edits) == 1 else {}
        succeeded = (
            len(edits) == 1
            and edits[0]["part"]["state"]["status"] == "completed"
            and MATRIX_NEW in content
            and MATRIX_OLD not in content
            and edit_input.get("oldString") == MATRIX_OLD
            and edit_input.get("newString") == MATRIX_NEW
            and all(entity in content for entity in ENTITY_SPELLINGS)
            and _maven_validate(pom, environment) == 0
        )
        failed_as_expected = (
            len(edits) == 1
            and edits[0]["part"]["state"]["status"] == "error"
            and EDIT_ERROR in edits[0]["part"]["state"]["error"]
            and edit_input.get("oldString") != MATRIX_OLD
            and content == original
            and _maven_validate(pom, environment) == 0
        )
        assert succeeded or failed_as_expected, {"events": events, "content": content}
        return {
            "parser": parser,
            "mode": mode,
            "model": model_id,
            "actual_edit_schema": set(edit_input) >= {
                "filePath",
                "oldString",
                "newString",
            },
            "engine_output": "fragmented" if chunk_sizes else "single-chunk",
            "http_route": "/v1/chat/completions",
            "vllm_server": True,
            "entity_spellings": len(ENTITY_SPELLINGS),
            "edit_succeeded": succeeded,
            "base_failure_observed": failed_as_expected,
        }


def main() -> int:
    story = run_story()
    matrix = [
        run_matrix_cell(parser, mode)
        for parser in PARSERS
        for mode in ("complete", "stream")
    ]
    opencode_version = subprocess.run(
        ["/usr/local/bin/opencode", "--version"],
        text=True,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout.strip()
    assert opencode_version == "1.17.3", opencode_version
    print(
        json.dumps(
            {
                "entrypoint": (
                    "real OpenCode request -> vLLM Rust /v1/chat/completions -> "
                    "chat output pipeline -> production Rust ToolParser -> vLLM SSE -> "
                    "real OpenCode read/edit -> pom.xml -> Maven"
                ),
                "model_boundary": "deterministic engine-core outputs mounted only with tests",
                "opencode_version": opencode_version,
                "story": story,
                "matrix": matrix,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
    )
    assert story["edit_succeeded"], story
    assert all(result["actual_edit_schema"] for result in matrix), matrix
    assert all(result["edit_succeeded"] for result in matrix), matrix
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
