"""Root-owned pre-import Unix socket broker for rank-isolated hidden delivery and report collection.

Security invariants:
  * Runs strictly as root and reads ONLY root-only 0600 private_inputs.json.
  * Accepts exactly ``num_ranks`` connections authenticated via SO_PEERCRED
    (uid == expected_uid, distinct ranks 0..num_ranks-1) BEFORE candidate code
    is imported, then IMMEDIATELY closes and unlinks the listening socket so
    no rogue child process spawned by candidate code can ever connect.
  * For each case, waits for all ranks to report their token ID layout, validates
    the global token partition, and sends each rank ONLY the hidden vectors for
    its own local valid tokens (rank 0 never sees other ranks' hidden tensors).
  * Writes received rank reports strictly into a root-only 0700 directory at
    file mode 0600 so candidate processes can never read or overwrite reports.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import pwd
import socket
import struct
import sys

SO_PEERCRED = 17
MAX_FRAME_BYTES = 2 * 1024 * 1024


def _peer_cred(conn: socket.socket) -> tuple[int, int, int]:
    raw = conn.getsockopt(socket.SOL_SOCKET, SO_PEERCRED, struct.calcsize("3i"))
    pid, uid, gid = struct.unpack("3i", raw)
    return pid, uid, gid


def _recv_exact(conn: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            raise EOFError("peer closed broker socket unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


def recv_msg(conn: socket.socket) -> dict:
    (length,) = struct.unpack(">I", _recv_exact(conn, 4))
    if length == 0 or length > MAX_FRAME_BYTES:
        raise ValueError(f"invalid broker frame size: {length}")
    payload = _recv_exact(conn, length)
    obj = json.loads(payload.decode("utf-8"))
    if not isinstance(obj, dict):
        raise ValueError("expected JSON object on broker socket")
    return obj


def send_msg(conn: socket.socket, obj: dict) -> None:
    data = json.dumps(obj, separators=(",", ":"), allow_nan=False).encode("utf-8")
    conn.sendall(struct.pack(">I", len(data)) + data)


def serve_broker(
    sock_path: Path,
    private_inputs_path: Path,
    reports_dir: Path,
    num_ranks: int,
    cases: list[str],
    expected_uid: int,
    expected_gid: int | None = None,
    *,
    timeout_sec: float = 280.0,
) -> None:
    bundle = json.loads(private_inputs_path.read_text(encoding="utf-8"))
    case_specs = bundle["cases"]

    reports_dir.mkdir(parents=True, exist_ok=True)
    if os.geteuid() == 0:
        os.chown(reports_dir, 0, 0)
    os.chmod(reports_dir, 0o700)

    if sock_path.exists() or sock_path.is_symlink():
        sock_path.unlink()

    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    conns: dict[int, socket.socket] = {}
    try:
        srv.bind(str(sock_path))
        if os.geteuid() == 0 and expected_gid is not None:
            os.chown(sock_path, 0, expected_gid)
            os.chmod(sock_path, 0o660)
        else:
            os.chmod(sock_path, 0o600)
        srv.listen(max(num_ranks * 2, 8))
        srv.settimeout(timeout_sec)

        # Phase 1: Pre-import authenticated handshake for exact num_ranks distinct ranks.
        seen_pids: set[int] = set()
        while len(conns) < num_ranks:
            conn, _ = srv.accept()
            conn.settimeout(timeout_sec)
            pid, uid, _gid = _peer_cred(conn)
            if uid != expected_uid:
                conn.close()
                raise PermissionError(f"unexpected peer uid={uid}, expected {expected_uid}")
            hello = recv_msg(conn)
            if hello.get("op") != "hello":
                conn.close()
                raise ValueError(f"expected hello handshake, got {hello.get('op')!r}")
            rank = hello.get("rank")
            world_size = hello.get("world_size")
            if (
                type(rank) is not int
                or not (0 <= rank < num_ranks)
                or world_size != num_ranks
                or rank in conns
                or pid in seen_pids
            ):
                conn.close()
                raise ValueError(f"invalid or duplicate rank handshake: rank={rank}, world_size={world_size}, pid={pid}")
            seen_pids.add(pid)
            conns[rank] = conn
            send_msg(conn, {"op": "hello_ok", "rank": rank})
    finally:
        # Immediately close and unlink listening socket so no candidate-spawned process can ever connect.
        try:
            srv.close()
        finally:
            try:
                sock_path.unlink()
            except FileNotFoundError:
                pass

    try:
        # Phase 2: Per-case rank-isolated hidden slice delivery and root-only report storage.
        for case in cases:
            spec = case_specs[case]
            hidden = spec["hidden"]
            num_tokens = len(hidden)

            layouts: dict[int, list[list[int]]] = {}
            seen_counts = [0] * num_tokens
            for rank in range(num_ranks):
                msg = recv_msg(conns[rank])
                if msg.get("op") != "layout" or msg.get("case") != case or msg.get("rank") != rank:
                    raise ValueError(f"protocol mismatch on layout for case={case} rank={rank}")
                ids = msg.get("ids")
                if not isinstance(ids, list) or not all(isinstance(row, list) for row in ids):
                    raise ValueError(f"invalid ids layout for case={case} rank={rank}")
                for row in ids:
                    for tid in row:
                        if type(tid) is not int or tid < 0 or tid > num_tokens:
                            raise ValueError(f"out-of-range token id {tid} for case={case} rank={rank}")
                        if tid > 0:
                            seen_counts[tid - 1] += 1
                layouts[rank] = ids

            if any(c != 1 for c in seen_counts):
                raise AssertionError(f"layout for case={case} did not place every logical token once")

            # Send EACH rank ONLY the hidden vectors for its own valid local token IDs.
            for rank in range(num_ranks):
                local_hidden = {}
                for row in layouts[rank]:
                    for tid in row:
                        if tid > 0 and str(tid) not in local_hidden:
                            local_hidden[str(tid)] = hidden[tid - 1]
                send_msg(conns[rank], {"op": "hidden_slice", "case": case, "tokens": local_hidden})

            # Collect each rank's report and store strictly in root-only 0600 files.
            for rank in range(num_ranks):
                rep_msg = recv_msg(conns[rank])
                if rep_msg.get("op") != "report" or rep_msg.get("case") != case or rep_msg.get("rank") != rank:
                    raise ValueError(f"protocol mismatch on report for case={case} rank={rank}")
                report = rep_msg.get("report")
                if not isinstance(report, dict):
                    raise ValueError(f"invalid report object for case={case} rank={rank}")
                if report.get("ids") != layouts[rank]:
                    raise AssertionError(f"reported ids diverged from committed layout for case={case} rank={rank}")
                report_path = reports_dir / f"{case}-{rank}.json"
                raw = json.dumps(report, allow_nan=False).encode("utf-8")
                fd = os.open(report_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
                with os.fdopen(fd, "wb") as stream:
                    stream.write(raw)
                if os.geteuid() == 0:
                    os.chown(report_path, 0, 0)
                os.chmod(report_path, 0o600)
                send_msg(conns[rank], {"op": "report_ok", "case": case})
    finally:
        for conn in conns.values():
            try:
                conn.close()
            except OSError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--private-inputs", type=Path, required=True)
    parser.add_argument("--reports-dir", type=Path, required=True)
    parser.add_argument("--ranks", type=int, required=True)
    parser.add_argument("--expected-user", default="agent")
    parser.add_argument("cases", nargs="+")
    args = parser.parse_args()

    if args.expected_user.isdigit():
        expected_uid = int(args.expected_user)
        expected_gid = None
    else:
        pw = pwd.getpwnam(args.expected_user)
        expected_uid = pw.pw_uid
        expected_gid = pw.pw_gid
    serve_broker(
        args.socket,
        args.private_inputs,
        args.reports_dir,
        args.ranks,
        list(args.cases),
        expected_uid,
        expected_gid,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
