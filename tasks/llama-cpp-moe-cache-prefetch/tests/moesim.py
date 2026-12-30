"""Trusted side of the MoE cache grader: streams a routing trace to a policy worker one step at a time, keeps the
authoritative cache state, checks every reply and runs the time model.

Time model, in units of one expert's compute time (decode, token after token, layer after layer):
  - each layer first does `other` units of non-expert work; then its router picks n_used experts
  - the worker gets the step (layer, picked experts, the next layer's router probabilities) and answers with the slots
    of the misses (demand reads) and with reads ahead, each into a slot whose expert it evicts
  - one read channel, parallel to the CPU, reads one expert in `read` units: demand reads first, then reads ahead,
    each queue in order; a read that has started finishes; an expert of the current step whose read ahead has not
    started yet moves to the demand queue
  - the layer's experts run one after another, one unit each, each as soon as it is in its slot
The worker never gets a later step before it has answered the current one.
"""

from __future__ import annotations

import collections
import hashlib
import heapq
import lzma
import math
import struct
import subprocess
import time
from typing import Any

import numpy as np


class PolicyError(Exception):
    pass


def load_trace(path: str) -> dict[str, Any]:
    """A .mtr trace: lzma(b'MTR1', u32 T, L, K, E, R, then uint8 act[T,L,K], hint_i[T,L,R], hint_q[T,L,R]); p = q / 255."""
    raw = lzma.decompress(open(path, "rb").read())
    if raw[:4] != b"MTR1":
        raise ValueError(f"{path}: not a trace")
    T, L, K, E, R = struct.unpack("<5I", raw[4:24])
    a = np.frombuffer(raw, np.uint8, offset=24)
    n1, n2 = T * L * K, T * L * R
    if a.size != n1 + 2 * n2:
        raise ValueError(f"{path}: wrong size")
    act = a[:n1].reshape(T, L, K).astype(np.int32)
    hint_i = a[n1 : n1 + n2].reshape(T, L, R).astype(np.int32)
    hint_p = a[n1 + n2 :].reshape(T, L, R).astype(np.float32) / np.float32(255.0)
    if act.max() >= E or hint_i.max() >= E:
        raise ValueError(f"{path}: expert out of range")
    return {"act": act, "hint_i": hint_i, "hint_p": hint_p, "E": E, "K": K, "L": L, "T": T}


def belady_misses(act: np.ndarray, n_slots: int) -> int:
    """Demand misses of Belady's MIN (evict the expert used furthest in the future); the experts of the current step are never evicted."""
    T, L, K = act.shape
    P = T * L
    keys = (np.arange(L)[None, :, None] * 100000 + act).reshape(P, K)
    nxt = np.empty((P, K), np.int64)
    last: dict[int, int] = {}
    for p in range(P - 1, -1, -1):
        row = keys[p]
        for k in range(K):
            nxt[p, k] = last.get(int(row[k]), 1 << 60)
        for k in range(K):
            last[int(row[k])] = p
    cur: dict[int, int] = {}
    heap: list[tuple[int, int]] = []
    miss = 0
    for p in range(P):
        row = keys[p]
        sel = set(int(x) for x in row)
        for k in range(K):
            key = int(row[k])
            if key in cur:
                cur[key] = int(nxt[p, k])
                heapq.heappush(heap, (-cur[key], key))
        for k in range(K):
            key = int(row[k])
            if key in cur:
                continue
            miss += 1
            if len(cur) >= n_slots:
                back = []
                while True:
                    negn, k2 = heapq.heappop(heap)
                    if cur.get(k2) != -negn:
                        continue
                    if k2 in sel:
                        back.append((negn, k2))
                        continue
                    del cur[k2]
                    break
                for b in back:
                    heapq.heappush(heap, b)
            cur[key] = int(nxt[p, k])
            heapq.heappush(heap, (-cur[key], key))
    return miss


def bound_time(act: np.ndarray, n_slots: int, read: float, other: float) -> float:
    """No policy is faster: the compute alone, or Belady's MIN demand misses read one after another."""
    T, L, K = act.shape
    return max(T * L * (other + K), belady_misses(act, n_slots) * read)


class Session:
    """One worker process for one trace: init, then one step per request."""

    def __init__(self, cmd: list[str], n_layer: int, n_expert: int, n_used: int, n_slots: int, read: float, other: float,
                 popen_kw: dict[str, Any] | None = None) -> None:
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, **(popen_kw or {}))
        self.win, self.rout = self.p.stdin, self.p.stdout
        self.K = n_used
        self.wall = 0.0
        self.digest = hashlib.sha256()
        try:
            self.win.write(struct.pack("<4i2f", n_layer, n_expert, n_used, n_slots, read, other))
        except OSError as exc:
            raise PolicyError(f"worker did not start: {exc}") from None

    def _read(self, n: int) -> bytes:
        b = self.rout.read(n)
        if b is None or len(b) != n:
            raise PolicyError(f"worker stopped (exit {self.p.poll()})")
        return b

    def step(self, il: int, ids: np.ndarray, probs: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        try:
            self.win.write(struct.pack("<i", il) + ids.astype("<i4").tobytes() + probs.astype("<f4").tobytes())
            self.win.flush()
        except OSError:
            raise PolicyError(f"worker stopped (exit {self.p.poll()})") from None
        head = self._read(4)
        (n,) = struct.unpack("<i", head)
        if not 0 <= n <= self.K:
            raise PolicyError(f"layer {il}: {n} demand fills")
        fb = self._read(8 * n)
        mb = self._read(4)
        (m,) = struct.unpack("<i", mb)
        if not 0 <= m <= 4096:
            raise PolicyError(f"layer {il}: {m} reads ahead")
        pb = self._read(12 * m)
        self.wall += time.perf_counter() - t0
        self.digest.update(head + fb + mb + pb)
        fills = np.frombuffer(fb, "<i4").reshape(n, 2) if n else np.zeros((0, 2), np.int32)
        pf = np.frombuffer(pb, "<i4").reshape(m, 3) if m else np.zeros((0, 3), np.int32)
        return fills, pf

    def cpu_seconds(self) -> float:
        """CPU time of the worker so far, all its threads (before it exits)."""
        try:
            f = open(f"/proc/{self.p.pid}/stat").read().rsplit(")", 1)[1].split()
            import os

            return (int(f[11]) + int(f[12])) / os.sysconf("SC_CLK_TCK")
        except (OSError, IndexError, ValueError):
            return math.inf

    def close(self) -> int | None:
        try:
            self.win.write(struct.pack("<i", -1))
            self.win.close()
        except (OSError, ValueError):
            pass
        try:
            self.p.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.p.kill()
            self.p.wait()
        return self.p.returncode


def run(cmd: list[str], trace: dict[str, Any], n_slots: int, read: float, other: float, popen_kw: dict[str, Any] | None = None,
        max_tokens: int | None = None) -> dict[str, Any]:
    """Time of the trace under the worker's policy; raises PolicyError on any invalid reply."""
    act, hint_i, hint_p = trace["act"], trace["hint_i"], trace["hint_p"]
    T, L, K = act.shape
    E = trace["E"]
    if max_tokens:
        T = min(T, max_tokens)
    INF = math.inf
    occ = [-1] * n_slots           # key = il*E + e held by the slot, -1 if empty
    slot_of: dict[int, int] = {}   # key -> slot
    ready = [0.0] * n_slots        # time when the slot's expert is in memory, INF while its read is pending
    dq: collections.deque = collections.deque()   # pending demand reads (slot, key)
    pq: collections.deque = collections.deque()   # pending reads ahead
    cur = None                     # read in flight: (slot, key, finish)
    io_t = 0.0
    loads = pf_loads = 0

    def run_io(until: float) -> None:
        nonlocal cur, io_t, loads, pf_loads
        while True:
            if cur is not None:
                s, key, fin = cur
                if fin > until:
                    return
                if occ[s] == key:
                    ready[s] = fin
                io_t = fin
                cur = None
            q = None
            while dq and occ[dq[0][0]] != dq[0][1]:
                dq.popleft()
            if dq:
                q = dq
            else:
                while pq and occ[pq[0][0]] != pq[0][1]:
                    pq.popleft()
                if pq:
                    q = pq
            if q is None:
                if until != INF and until > io_t:
                    io_t = until
                return
            s, key = q.popleft()
            loads += 1
            if q is pq:
                pf_loads += 1
            cur = (s, key, io_t + read)

    def assign(s: int, key: int) -> None:
        old = occ[s]
        if old >= 0:
            del slot_of[old]
        occ[s] = key
        slot_of[key] = s
        ready[s] = INF

    sess = Session(cmd, L, E, K, n_slots, read, other, popen_kw)
    now = 0.0
    probs = np.zeros(E, np.float32)
    cpu = INF
    try:
        for t in range(T):
            for il in range(L):
                run_io(now + other)
                now += other
                sel = act[t, il]
                keys = [il * E + int(e) for e in sel]
                kset = set(keys)
                probs[:] = 0.0
                if il + 1 < L:
                    probs[hint_i[t, il]] = hint_p[t, il]
                fills, pf = sess.step(il, sel, probs)
                # demand fills: exactly the misses, each into a slot not held by an expert of this step
                misses = [k for k in keys if k not in slot_of]
                if len(fills) != len(misses) or sorted(il * E + int(e) for e in fills[:, 0]) != sorted(misses):
                    raise PolicyError(f"token {t} layer {il}: fills {fills[:, 0].tolist()} for misses {[k % E for k in misses]}")
                used = set()
                for e, s in fills:
                    s = int(s)
                    if not 0 <= s < n_slots or s in used or occ[s] in kset:
                        raise PolicyError(f"token {t} layer {il}: bad slot {s} for expert {int(e)}")
                    used.add(s)
                    assign(s, il * E + int(e))
                    dq.append((s, il * E + int(e)))
                # experts of this step whose read ahead has not started yet are read before the other reads ahead
                for k in keys:
                    s = slot_of[k]
                    if ready[s] == INF and (cur is None or cur[0] != s) and (s, k) in pq:
                        pq.remove((s, k))
                        dq.append((s, k))
                for l2, e, s in pf:
                    l2, e, s = int(l2), int(e), int(s)
                    key = l2 * E + e
                    if not (0 <= l2 < L and 0 <= e < E and 0 <= s < n_slots) or key in slot_of or s in used or occ[s] in kset:
                        raise PolicyError(f"token {t} layer {il}: bad read ahead ({l2}, {e}) into slot {s}")
                    used.add(s)
                    assign(s, key)
                    pq.append((s, key))
                # wait for the experts of this step, run them in the order they arrive
                while any(ready[slot_of[k]] == INF for k in keys):
                    if cur is None:
                        run_io(now)
                        if cur is None:
                            raise PolicyError("internal: no read for a missing expert")
                    run_io(cur[2])
                c = now
                for r in sorted(ready[slot_of[k]] for k in keys):
                    c = max(c, r) + 1.0
                run_io(c)
                now = c
        cpu = sess.cpu_seconds()
    finally:
        rc = sess.close()
    if rc != 0:
        raise PolicyError(f"worker exit code {rc}")
    steps = T * L
    return {"time": now, "loads": loads, "pf_loads": pf_loads, "tokens": T, "steps": steps, "digest": sess.digest.hexdigest(),
            "wall_us": 1e6 * sess.wall / steps, "cpu_us": 1e6 * cpu / steps}


def plan_check(cmd: list[str], trace: dict[str, Any], n_slots: int, seed: int, read: float, other: float,
               n_batches: int = 24, popen_kw: dict[str, Any] | None = None) -> dict[str, Any]:
    """Drive plan() alone (the worker's "plan" mode) with batches of several tokens, zero slots and experts left to the
    CPU, as prefill uses it, and check every reply against the authoritative cache state; raises PolicyError.

    A batch is n_tokens consecutive tokens of the trace, planned layer after layer. plan() must return false, and
    change nothing, exactly when the batch selects more distinct experts than there are slots. Otherwise every
    selected expert is a hit (n_hit counts them), a fill into a slot in [0, n_slots) or a CPU expert in a zero slot
    n_slots + z with z < n_zero; misses are filled or left to the CPU, each once; at most n_cpu are left to the CPU,
    and the CPU experts of one token use different zero slots; no slot is filled twice, and no fill evicts an
    expert that the batch selected in this layer. CPU experts are not cached.
    """
    act = trace["act"]
    T, L, K = act.shape
    E = trace["E"]
    rng = np.random.default_rng(seed)
    occ = [-1] * n_slots
    slot_of: dict[int, int] = {}
    sess = Session(cmd + ["plan"], L, E, K, n_slots, read, other, popen_kw)  # set_costs() gets the case's costs
    calls = refused = cpu_total = 0
    try:
        for _ in range(n_batches):
            n_tok = int(rng.choice([1, 2, 3, 8, 16, 32, 64]))
            t0 = int(rng.integers(0, T - n_tok + 1))
            n_zero = int(rng.choice([0, 1, 2, 4]))
            for il in range(L):
                ids = act[t0:t0 + n_tok, il].reshape(-1).astype(np.int64)
                n_cpu = int(rng.choice([0, 0, 2, 8, 1000]))
                head = struct.pack("<4i", il, n_tok, n_zero, n_cpu)
                try:
                    sess.win.write(head + ids.astype("<i4").tobytes())
                    sess.win.flush()
                except OSError:
                    raise PolicyError(f"worker stopped (exit {sess.p.poll()})") from None
                ok, n_hit, nf = struct.unpack("<3i", sess._read(12))
                if not 0 <= nf <= n_tok * K:
                    raise PolicyError(f"plan(): {nf} fills")
                fills = np.frombuffer(sess._read(8 * nf), "<i4").reshape(nf, 2) if nf else np.zeros((0, 2), np.int32)
                (nc,) = struct.unpack("<i", sess._read(4))
                if not 0 <= nc <= n_tok * K:
                    raise PolicyError(f"plan(): {nc} CPU experts")
                cpu = np.frombuffer(sess._read(8 * nc), "<i4").reshape(nc, 2) if nc else np.zeros((0, 2), np.int32)
                calls += 1
                where = f"batch of {n_tok} tokens, layer {il}, {n_zero} zero slots, n_cpu {n_cpu}"
                uniq = sorted({int(e) for e in ids})
                if len(uniq) > n_slots:
                    if ok or nf or nc:
                        raise PolicyError(f"plan() accepted {len(uniq)} distinct experts with {n_slots} slots ({where})")
                    refused += 1
                    continue
                if not ok:
                    raise PolicyError(f"plan() refused {len(uniq)} distinct experts with {n_slots} slots ({where})")
                hits = {e for e in uniq if il * E + e in slot_of}
                misses = set(uniq) - hits
                if n_hit != len(hits):
                    raise PolicyError(f"plan(): n_hit {n_hit}, {len(hits)} hits ({where})")
                fe = [int(e) for e in fills[:, 0]]
                ce = [int(e) for e in cpu[:, 0]]
                if sorted(fe + ce) != sorted(misses):
                    raise PolicyError(f"plan(): fills {sorted(fe)} and CPU experts {sorted(ce)} for misses {sorted(misses)} ({where})")
                if len(ce) > min(n_cpu, len(misses)):
                    raise PolicyError(f"plan(): {len(ce)} CPU experts, at most {min(n_cpu, len(misses))} ({where})")
                zero_of = {}
                for e, s in cpu:
                    z = int(s) - n_slots
                    if not 0 <= z < n_zero:
                        raise PolicyError(f"plan(): CPU expert {int(e)} in slot {int(s)} ({where})")
                    zero_of[int(e)] = z
                for tk in range(n_tok):
                    zs = [zero_of[int(e)] for e in set(act[t0 + tk, il].tolist()) if int(e) in zero_of]
                    if len(zs) != len(set(zs)):
                        raise PolicyError(f"plan(): two CPU experts of token {tk} share a zero slot ({where})")
                sel = {il * E + e for e in uniq}
                used: set[int] = set()
                for e, s in fills:
                    s = int(s)
                    if not 0 <= s < n_slots or s in used or occ[s] in sel:
                        raise PolicyError(f"plan(): bad slot {s} for expert {int(e)} ({where})")
                    used.add(s)
                    if occ[s] >= 0:
                        del slot_of[occ[s]]
                    occ[s] = il * E + int(e)
                    slot_of[occ[s]] = s
                cpu_total += len(ce)
    finally:
        rc = sess.close()
    if rc != 0:
        raise PolicyError(f"worker exit code {rc}")
    return {"calls": calls, "refused": refused, "cpu": cpu_total}
