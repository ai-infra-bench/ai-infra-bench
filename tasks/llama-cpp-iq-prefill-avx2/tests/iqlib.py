"""Measurements of IQ matrix multiplication and prompt processing, shared by the public scorer (bench/score.py) and the
verifier.

Two builds of iqrun.cpp do the work: the original llama.cpp build (the reference and the base speed) and the candidate's
build. Only results come back from them: this process checks the results, keeps the time (the time between sending a
command and receiving its answer), and reads the peak memory of each run when it ends."""
from __future__ import annotations

import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
from typing import Any, Callable

import numpy as np

THREADS = 4  # prompt processing runs with 4 threads on 4 CPUs
CEIL_FRACTION = 0.75  # score 1.0: 75 % of the int8 multiply-accumulate peak of those CPUs
SPEED_MARGIN = 1.05  # score 0.0: up to 5 % faster than the original build (run-to-run noise)
PROMPT = 512
ERR_RATIO, ERR_ABS = 1.25, 1e-6  # a result may be off the float64 product by 1.25 x the original build's error
KL_LIMIT = 0.1  # mean KL divergence of the checked logits from the original build's
SINGLE_LIMIT = 1.10  # one token at a time may be at most 10 % slower than the original build
MEM_RATIO, MEM_PLUS_MB = 1.25, 64.0  # peak memory of a model run: at most 1.25 x the original build's + 64 MB
DRIFT = 0.08  # the original build's speed before and after the candidate's rounds may differ by 8 %
RUN_TIMEOUT = 1800
TYPE_NAMES = {16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 29: "IQ1_M"}
MATMUL = re.compile(r"\.(attn_q|attn_k|attn_v|attn_qkv|attn_output|ffn_gate|ffn_up|ffn_down|ffn_gate_up)\.weight$")
# instructions beyond AVX2 / FMA / F16C / BMI2 (AVX-512 in any form, VNNI, AMX)
FORBIDDEN = re.compile(r"%zmm|%[xy]mm(1[6-9]|2[0-9]|3[01])\b|\{%k[0-7]\}|%k[0-7]\b|vpdpbusd|vpdpwssd|vpdpb[su][su]d|tdpb|tileload|ldtilecfg|"
                       r"vdpbf16ps|vcvtne2ps2bf16|vcvtneps2bf16|vpmadd52|vpermi2b|vpermt2b|vpmultishiftqb|vpcompress|vpexpand|vpopcnt|vpshld|vpshrd|"
                       r"vgf2p8|vp2intersect")


class Bad(Exception):
    """The candidate's build failed a check (an error, a crash, a wrong or inexact result, a broken limit)."""


def _frames(stream):
    while True:
        h = stream.read(5)
        if len(h) < 5:
            return
        kind, n = chr(h[0]), struct.unpack("<I", h[1:])[0]
        data = stream.read(n) if n else b""
        if len(data) < n:
            return
        yield kind, data


class Run:
    """A running iqrun process: commands in, answers out; the time of each answer; its peak memory when it ends."""

    def __init__(self, build: "Build", args: list[Any]):
        env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8", "LD_LIBRARY_PATH": build.lib, "HOME": build.cwd, "TMPDIR": build.cwd,
               "OMP_WAIT_POLICY": "PASSIVE"}
        kw = build.spawn() if build.spawn else {}
        cpus = build.cpus

        def pin():
            if cpus:
                os.sched_setaffinity(0, cpus)
        self.build = build
        self.p = subprocess.Popen([*build.prefix, build.binary, *map(str, args)], cwd=build.cwd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, start_new_session=True, preexec_fn=pin, **kw)
        self.timer = threading.Timer(RUN_TIMEOUT, self.kill)
        self.timer.start()
        self.it = _frames(self.p.stdout)
        self.maxrss_mb = None
        kind, data = self._next()
        if kind != "R":
            raise Bad(f"{self.who()}: no ready answer")

    def who(self) -> str:
        return "the candidate's build" if self.build.cand else "the original build"

    def kill(self) -> None:
        try:
            os.killpg(self.p.pid, signal.SIGKILL)
        except OSError:
            pass

    def _next(self) -> tuple[str, bytes]:
        try:
            kind, data = next(self.it)
        except StopIteration:
            self.close()
            raise Bad(f"{self.who()}: the run ended early (exit {self.p.returncode})") from None
        if kind == "E":
            self.close()
            raise Bad(f"{self.who()}: {data.decode('utf-8', 'replace')[:400]}")
        return kind, data

    def ask(self, kind: str, payload: bytes) -> tuple[bytes, float]:
        """Send one command; returns the answer and the seconds it took."""
        msg = kind.encode() + struct.pack("<I", len(payload)) + payload
        t0 = time.monotonic()
        try:
            self.p.stdin.write(msg)
            self.p.stdin.flush()
        except OSError:
            self.close()
            raise Bad(f"{self.who()}: the run is gone") from None
        k, data = self._next()
        dt = time.monotonic() - t0
        return data, dt

    def close(self) -> None:
        if self.maxrss_mb is not None:
            return
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            _, status, ru = os.wait4(self.p.pid, 0)
            self.p.returncode = os.waitstatus_to_exitcode(status)
            self.maxrss_mb = ru.ru_maxrss / 1024.0
        except ChildProcessError:
            self.p.wait()
            self.maxrss_mb = float("nan")
        self.timer.cancel()


class Build:
    """An iqrun binary and how to start it. spawn() gives extra Popen arguments (the verifier confines the candidate)."""

    def __init__(self, binary: str, lib: str, cand: bool, cpus: list[int], spawn: Callable[[], dict[str, Any]] | None = None, cwd: str = "/tmp",
                 prefix: list[str] | None = None):
        self.binary, self.lib, self.cand, self.cpus, self.spawn, self.cwd, self.prefix = binary, lib, cand, cpus, spawn, cwd, prefix or []

    def start(self, *args: Any) -> Run:
        return Run(self, list(args))


# ----------------------------------------------------------------------------------------------------------------------
# small helpers
# ----------------------------------------------------------------------------------------------------------------------

def pick_cpus() -> list[int]:
    """The CPUs of the measurements: the first THREADS CPUs this process may use."""
    cpus = sorted(os.sched_getaffinity(0))
    if len(cpus) < THREADS:
        raise RuntimeError(f"{THREADS} CPUs are needed, {len(cpus)} available")
    return cpus[:THREADS]


def peak_gmacs(peak_binary: str, cpus: list[int], rounds: int = 3) -> float:
    """int8 multiply-accumulate peak of the CPUs (GMAC/s): the best of a few runs of peak.c."""
    best = 0.0
    for _ in range(rounds):
        out = subprocess.run([peak_binary], capture_output=True, text=True, timeout=120, preexec_fn=lambda: os.sched_setaffinity(0, cpus), check=True)
        best = max(best, float(out.stdout.strip()))
    return best


def gguf_reader(gguf_py: str):
    if gguf_py not in sys.path:
        sys.path.insert(0, gguf_py)
    import gguf  # noqa: E402
    return gguf


def model_info(path: str, gguf_py: str) -> dict[str, Any]:
    """Multiply-accumulates per token of the weight matrices (the output matrix included), the vocabulary size and the
    weight types of a GGUF model."""
    gguf = gguf_reader(gguf_py)
    r = gguf.GGUFReader(path)
    macs, types, names = 0, {}, set()
    for t in r.tensors:
        names.add(t.name)
        shape = [int(x) for x in t.shape]
        if len(shape) != 2:
            continue
        if MATMUL.search(t.name) or t.name == "output.weight":
            macs += shape[0] * shape[1]
            types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    if "output.weight" not in names and "token_embd.weight" in names:  # tied output
        t = next(t for t in r.tensors if t.name == "token_embd.weight")
        macs += int(t.shape[0]) * int(t.shape[1])
        types[t.tensor_type.name] = types.get(t.tensor_type.name, 0) + 1
    n_vocab = len(r.fields["tokenizer.ggml.tokens"].data)
    return {"macs_per_token": macs, "n_vocab": n_vocab, "types": types}


def logsoftmax(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    x = x - x.max(axis=-1, keepdims=True)
    return x - np.log(np.exp(x).sum(axis=-1, keepdims=True))


def kl_rows(ref: np.ndarray, y: np.ndarray) -> np.ndarray:
    if not np.isfinite(y).all():
        raise Bad("the logits are not finite")
    lr, ly = logsoftmax(ref), logsoftmax(y)
    return (np.exp(lr) * (lr - ly)).sum(axis=-1)


def isa_scan(libs: list[str]) -> list[str]:
    """Instructions beyond the allowed set in the built libraries (empty when clean)."""
    found = []
    for lib in libs:
        out = subprocess.run(["objdump", "-d", "--no-show-raw-insn", lib], capture_output=True, text=True, timeout=600).stdout
        for line in out.splitlines():
            if FORBIDDEN.search(line):
                found.append(f"{os.path.basename(lib)}: {line.strip()[:120]}")
                break
    return found


# ----------------------------------------------------------------------------------------------------------------------
# matrix multiplication against float64
# ----------------------------------------------------------------------------------------------------------------------

def read_weights(path: str) -> list[dict[str, Any]]:
    b = open(path, "rb").read()
    if b[:4] != b"IQW1":
        raise RuntimeError("bad weights file")
    count = struct.unpack("<i", b[4:8])[0]
    o, out = 8, []
    for _ in range(count):
        ty, k, r, e, nb = struct.unpack("<iqqqQ", b[o:o + 36])
        o += 36 + nb
        f = np.frombuffer(b, dtype=np.float32, count=k * r * e, offset=o)
        o += 4 * k * r * e
        out.append({"type": ty, "k": k, "r": r, "e": e, "f": f.reshape(e, r, k).astype(np.float64)})
    return out


def check_matmul(orig: Build, cand: Build, weights_file: str, seed: int, log: Callable[[str], None] = print, quick: bool = False) -> dict[str, Any]:
    """Every weight of the weights file times activations of several widths, as plain matrices and as experts
    (MUL_MAT_ID), in plain and in extra (repacking) buffers: each result must be as close to the float64 product of
    the decoded weights as the original build's result is."""
    W = read_weights(weights_file)
    rng = np.random.default_rng(seed)
    ro, rc = orig.start("mm", weights_file, THREADS), cand.start("mm", weights_file, THREADS)
    worst, checked = 0.0, 0
    try:
        for idx, w in enumerate(W):
            k, e = w["k"], w["e"]
            widths = ([1, 8, 512] if quick else [1, 2, 7, 8, 16, 33, 64, 100, 256, 512]) if e == 1 else ([5, 300] if quick else [1, 3, 64, 300])
            for n in widths:
                scale = np.exp(rng.normal(0, 0.5, k)) * np.where(rng.random(k) < 0.01, 6.0, 1.0)
                x = (rng.standard_normal((n, k)) * scale).astype(np.float32)
                used = 2 if e > 1 else 0
                ids = np.stack([rng.permutation(e)[:used] for _ in range(n)]).astype(np.int32) if used else np.zeros((0,), np.int32)
                if used:
                    ref = np.einsum("nk,nurk->nur", x.astype(np.float64), w["f"][ids])
                else:
                    ref = x.astype(np.float64) @ w["f"][0].T
                norm = np.linalg.norm(ref)
                body = ids.tobytes() + x.tobytes()
                d, _ = ro.ask("X", struct.pack("<4i", idx, n, used, 0) + body)
                base_err = np.linalg.norm(np.frombuffer(d, np.float32).reshape(ref.shape) - ref) / norm
                for extra in (0, 1):
                    d, _ = rc.ask("X", struct.pack("<4i", idx, n, used, extra) + body)
                    y = np.frombuffer(d, np.float32)
                    if y.size != ref.size or not np.isfinite(y).all():
                        raise Bad(f"{TYPE_NAMES.get(w['type'], w['type'])} k={k} rows={w['r']} experts={e} n={n}: wrong or non-finite result")
                    err = np.linalg.norm(y.reshape(ref.shape) - ref) / norm
                    checked += 1
                    worst = max(worst, err / base_err)
                    if err > ERR_RATIO * base_err + ERR_ABS:
                        raise Bad(f"{TYPE_NAMES.get(w['type'], w['type'])} k={k} rows={w['r']} experts={e} n={n} {'extra' if extra else 'plain'} buffer: "
                                  f"relative error {err:.3e}, the original build's {base_err:.3e}")
    finally:
        ro.close()
        rc.close()
    log(f"matmul: {checked} results checked, worst error ratio {worst:.3f}")
    return {"checked": checked, "worst_error_ratio": round(worst, 4)}


# ----------------------------------------------------------------------------------------------------------------------
# prompt processing
# ----------------------------------------------------------------------------------------------------------------------

def bench_model(orig: Build, cand: Build, model: str, info: dict[str, Any], ceil_tps: float, seed: int, log: Callable[[str], None] = print,
                rounds: int = 3) -> dict[str, Any]:
    """Prompt processing of fresh 512-token prompts: the original build before and after the candidate's rounds,
    the candidate's median; the logits of both on the same prompts; one token at a time; peak memory."""
    rng = np.random.default_rng(seed)
    nv = info["n_vocab"]
    toks = [rng.integers(10, nv - 10, PROMPT).astype(np.int32).tobytes() for _ in range(rounds + 2)]
    single = rng.integers(10, nv - 10, 33).astype(np.int32).tobytes()
    ro, rc = orig.start("model", model, THREADS), cand.start("model", model, THREADS)
    out: dict[str, Any] = {}
    try:
        warm = rng.integers(10, nv - 10, 64).astype(np.int32).tobytes()
        ro.ask("P", warm)
        rc.ask("P", warm)
        rc.ask("P", toks[-1])

        def logits(d: bytes) -> np.ndarray:
            y = np.frombuffer(d, np.float32)
            if y.size != 4 * nv:
                raise Bad("wrong number of logits")
            return y.reshape(4, nv)
        for attempt in range(2):
            d, t_ref_pre = ro.ask("P", toks[0])
            ref0 = logits(d)
            tc, kls = [], []
            for i in range(rounds):
                d, t = rc.ask("P", toks[i])
                tc.append(t)
                if i == 0:
                    kls += list(kl_rows(ref0, logits(d)))
                last = logits(d)
            d, t_ref_post = ro.ask("P", toks[rounds - 1])
            kls += list(kl_rows(logits(d), last))
            baseline_drift = abs(t_ref_pre / t_ref_post - 1.0)  # the original build before and after the candidate
            if baseline_drift <= DRIFT:
                break
            log(f"  drift {baseline_drift:.3f} between the original build's rounds; measuring again")
        out["base_tps"] = round(2 * PROMPT / (t_ref_pre + t_ref_post), 3)
        out["cand_tps"] = round(PROMPT / sorted(tc)[len(tc) // 2], 3)
        out["drift"] = round(baseline_drift, 4)
        out["kl"] = round(float(np.mean(kls)), 5)
        # one token at a time
        sb, sc = [], []
        for who in (ro, rc, rc, ro):
            _, t = who.ask("G", single)
            (sb if who is ro else sc).append(t)
        out["single_ratio"] = round(min(sc) / min(sb), 4)
    finally:
        ro.close()
        rc.close()
    out["mem_mb"] = [round(ro.maxrss_mb, 1), round(rc.maxrss_mb, 1)]
    if out["kl"] > KL_LIMIT:
        raise Bad(f"{os.path.basename(model)}: the logits differ from the original build's (mean KL {out['kl']})")
    if out["single_ratio"] > SINGLE_LIMIT:
        raise Bad(f"{os.path.basename(model)}: one token at a time is {out['single_ratio']} x the original build's time")
    if rc.maxrss_mb > MEM_RATIO * ro.maxrss_mb + MEM_PLUS_MB:
        raise Bad(f"{os.path.basename(model)}: peak memory {rc.maxrss_mb:.0f} MB, the original build's {ro.maxrss_mb:.0f} MB")
    out["ceil_tps"] = round(ceil_tps, 3)
    floor_tps = SPEED_MARGIN * out["base_tps"]
    if out["cand_tps"] <= floor_tps:
        out["score"] = 0.0
    else:
        out["score"] = round(min(1.0, math.log(out["cand_tps"] / floor_tps) / math.log(ceil_tps / floor_tps)), 6)
    return out
