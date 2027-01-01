"""Launcher of a candidate run (started as uid 65534 by the grader): limits, a read-only Landlock allowlist where the
kernel has Landlock, and the seccomp filter (no new processes, IPC, sockets or signals to others), then exec.
Usage: python3 -I confine.py <read path>,<read path>,... -- <program> <args...>"""
import os
import resource
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seccomp_deny  # noqa: E402
import verifier_lib  # noqa: E402

AS_LIMIT = 24 << 30

sep = sys.argv.index("--")
reads = [p for p in sys.argv[1].split(",") if p and os.path.exists(p)]
prog = sys.argv[sep + 1:]
resource.setrlimit(resource.RLIMIT_AS, (AS_LIMIT, AS_LIMIT))
resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))  # no file can hold anything: all memory is in the process
resource.setrlimit(resource.RLIMIT_MSGQUEUE, (0, 0))
verifier_lib.apply_landlock_readonly(reads, [])
seccomp_deny.install()
os.execv(prog[0], prog)
