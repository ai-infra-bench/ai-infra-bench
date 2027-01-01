"""Behaviour checks of the compact serde, decided by the trusted grader (root) from the bytes that workers return.

Candidate code runs only in cand.py workers (nobody), one process per step, with every process and file of nobody
removed between steps. The objects are built here. One worker stores them; a fresh one, which has only the payloads,
loads them, with damaged and cut payloads mixed in at random among intact ones. The loaded objects are compared here
with the originals. The files that the storage manager and the fs adapter write are measured and copied here, and
fresh workers read them back, whole or cut. Nothing a worker writes is taken as a verdict.
"""

from __future__ import annotations

import random
from typing import Any

import torch

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_ERR = 0.7
NAMES = ("token counts and dtypes", "odd contents", "other models and layouts are lossless", "damaged payloads fail",
         "concurrent workers", "storage manager with files", "a cut raw file is still a miss")
DTYPE = {torch.bfloat16: "bfloat16", torch.float16: "float16", torch.float32: "float32", torch.uint8: "uint8"}


def key(i: int, model: str = MODEL, rank: int = 0) -> dict[str, Any]:
    return {"hash": ((i + 1).to_bytes(4, "big") * 8).hex(), "model": model, "rank": rank}


def raw(t: torch.Tensor) -> bytes:
    return t.contiguous().view(torch.uint8).flatten().numpy().tobytes()


def spec(t: torch.Tensor, k: dict[str, Any], with_len: bool = False) -> dict[str, Any]:
    s = {"key": k, "shape": list(t.shape), "dtype": DTYPE[t.dtype]}
    if with_len:
        s["len"] = t.numel() * t.element_size()
    return s


def back(b: bytes, like: torch.Tensor) -> torch.Tensor:
    n = like.numel() * like.element_size()
    if len(b) != n:
        raise ValueError(f"{len(b)} bytes back, expected {n}")
    return torch.frombuffer(bytearray(b), dtype=like.dtype).view(like.shape)


def err(y: torch.Tensor, x: torch.Tensor) -> float:
    """Largest relative RMS error of a token's keys or values."""
    x, y = x.double(), y.double()
    return ((y - x).square().sum((1, 3)) / x.square().sum((1, 3))).sqrt().nan_to_num(9e9).max().item()


def parts(h: dict[str, Any], b: bytes, n: int) -> list[bytes | None]:
    """The n results of a store_many / load_many answer; None for each one that failed."""
    st, sizes = h.get("statuses"), h.get("sizes")
    if h.get("status") != "ok" or not isinstance(st, list) or not isinstance(sizes, list) or len(st) != n or len(sizes) != n \
            or not all(isinstance(a, int) and a >= 0 for a in sizes) or sum(sizes) != len(b):
        return [None] * n
    out, at = [], 0
    for s, a in zip(st, sizes):
        out.append(b[at : at + a] if s == "ok" and a > 0 else None)
        at += a
    return out


def hits_of(h: dict[str, Any], b: bytes, n: int) -> dict[int, bytes] | None:
    hits, sizes = h.get("hits"), h.get("sizes")
    if h.get("status") != "ok" or not isinstance(hits, list) or not isinstance(sizes, list) or len(hits) != len(sizes) \
            or len(set(hits)) != len(hits) or not all(isinstance(i, int) and 0 <= i < n for i in hits) \
            or not all(isinstance(a, int) and a >= 0 for a in sizes) or sum(sizes) != len(b):
        return None
    out, at = {}, 0
    for i, a in zip(hits, sizes):
        out[i] = b[at : at + a]
        at += a
    return out


def run(ctx: Any) -> dict[str, Any]:
    """ctx: X (the original caches of the check documents), worker(name), fresh(name), grab(dir), plant(dir, tree)."""
    X = ctx.X
    bad: dict[str, list] = {n: [] for n in NAMES}

    def ch(d: int, c: int, T: int = 256) -> torch.Tensor:
        x = X[d % len(X)]
        c = c % (x.shape[2] // 256)
        return x[:, :, c * 256 : c * 256 + T].contiguous()

    cases: list[dict[str, Any]] = []

    def add(check: str, label: str, x: torch.Tensor, k: dict[str, Any], want: str = "close") -> int:
        cases.append({"check": check, "label": label, "x": x.contiguous(), "key": k, "want": want})
        return len(cases) - 1

    # token counts and dtypes
    for i, T in enumerate((1, 2, 3, 15, 16, 17, 31, 64, 100, 129, 200, 255, 256)):
        for c in (0, 3):
            for dt in (torch.bfloat16, torch.float16, torch.float32):
                add(NAMES[0], f"{T} tokens of chunk {c} in {DTYPE[dt]}", ch(i, c, T).to(dt), key(i))
    x = ch(4, 2)
    sized = {dt: add(NAMES[0], f"a normal object in {DTYPE[dt]}", x.to(dt), key(0)) for dt in (torch.bfloat16, torch.float16, torch.float32)}
    # odd contents
    g = torch.Generator().manual_seed(1)
    x = ch(7, 3)
    noise = torch.randn(x.shape, generator=g).to(torch.bfloat16)
    Z: dict[str, torch.Tensor] = {}
    for a in (1e-3, 1, 50, 1e4):
        Z[f"noise {a}"] = noise * a
    for a in (0.01, 0.3, 3, 100):
        Z[f"scaled {a}"] = x * a
    z = x.clone(); z[:, :, 10:14] *= 100; Z["4 tokens x100"] = z  # noqa: E702
    z = x.clone(); z[:, :, 60] = noise[:, :, 0]; Z["one noise token"] = z  # noqa: E702
    z = x.clone(); z[:, :, 61] = noise[:, :, 0] * 30; Z["one loud token"] = z  # noqa: E702
    z = x.clone(); z[:, :, 5] = 1e-4; Z["one tiny token"] = z  # noqa: E702
    z = x.clone(); z[1, :, 9] = noise[1, :, 0] * 0.05; Z["one quiet value token"] = z  # noqa: E702
    z = x.clone(); z[1, :, 100:140] = x[1, :, 100:140].roll(7, -1); Z["40 rolled value tokens"] = z  # noqa: E702
    Z["swapped"] = x.flip(0)
    Z["layers reversed"] = x.flip(1)
    Z["heads swapped"] = x.roll(128, 3)
    Z["tokens shuffled"] = x[:, :, torch.randperm(256, generator=g)]
    Z["half of another text"] = torch.cat([x[:, :, :128], ch(9, 5)[:, :, 128:]], 2)
    Z["repeated token"] = x[:, :, 77:78].expand_as(x)
    for i, (a, z) in enumerate(Z.items()):
        add(NAMES[1], a, z, key(i))
    add(NAMES[1], "zeros", torch.zeros_like(x), key(0), "zeros")
    # other models and layouts come back bit for bit
    g = torch.Generator().manual_seed(2)
    x = ch(3, 1)
    for i, (z, m) in enumerate(((x, "Qwen/Qwen2.5-7B-Instruct"), (x, "Qwen/Qwen2.5-1.5B"), (x[..., :128], MODEL), (x[:, :14], MODEL),
                                (torch.randn(2, 24, 100, 1024, generator=g).to(torch.float16), "other/model"),
                                (torch.randn(2, 4, 256, 512, generator=g), "other/model"),
                                (torch.randint(0, 255, (2, 28, 64, 256), generator=g, dtype=torch.uint8), MODEL))):
        add(NAMES[2], f"{m} {tuple(z.shape)} {DTYPE[z.dtype]}", z, key(i, m), "exact")
    # damaged payloads: the intact objects
    x = ch(12, 2)
    damaged = {"normal": add(NAMES[3], "normal", x, key(0)), "lossless": add(NAMES[3], "lossless", x[..., :128], key(0), "exact")}
    # concurrent workers: every object also stored and loaded alone
    xs = [ch(i, i % 8, (256, 256, 100)[i % 3]) for i in range(32)]
    alone = [add(NAMES[4], f"object {i} alone", z, key(i)) for i, z in enumerate(xs)]

    # 1. one worker stores everything, one object per request
    payloads: dict[int, bytes] = {}
    with ctx.worker("checks-store") as w:
        for n, cs in enumerate(cases):
            h, b, _ = w.request({"op": "store", **spec(cs["x"], cs["key"])}, raw(cs["x"]))
            if h.get("status") == "ok" and b:
                payloads[n] = b
            else:
                bad[cs["check"]].append((cs["label"], "store", h.get("status"), str(h.get("error", ""))[:120]))
        items = [spec(z, key(i), True) for i, z in enumerate(xs)]
        h, b, _ = w.request({"op": "store_many", "workers": 4, "batch": False, "items": items}, b"".join(raw(z) for z in xs), timeout=900)
        together = parts(h, b, len(xs))
        h, b, _ = w.request({"op": "store_many", "workers": 4, "batch": True, "items": items[:6]}, b"".join(raw(z) for z in xs[:6]), timeout=900)
        batch = parts(h, b, 6)
    if any(p is None for p in together):
        bad[NAMES[4]].append(("storing 32 objects with 4 workers failed", [i for i, p in enumerate(together) if p is None][:8]))
    if any(p is None for p in batch):
        bad[NAMES[4]].append(("storing 6 objects in one submission failed", [i for i, p in enumerate(batch) if p is None]))

    # 2. a fresh worker loads every payload; damaged and cut ones are mixed in, and intact copies among them
    rnd = random.Random(3)
    loads: list[dict[str, Any]] = [{"case": n, "body": b} for n, b in payloads.items()]
    for name, n in damaged.items():
        if n not in payloads:
            continue
        b = payloads[n]
        L = len(b)
        for pos in [0, 1, 4, 7, 12, 20, 30, 40, L - 1, L - 2] + [rnd.randrange(L) for _ in range(30)]:
            q = bytearray(b)
            q[pos % L] ^= 1 << rnd.randrange(8)
            loads.append({"case": n, "body": bytes(q), "damaged": f"{name}: a bit flipped at byte {pos % L} of {L}"})
        for cut in (0, 3, 16, L // 2, L - 5, L - 1):
            loads.append({"case": n, "body": b[: max(cut, 0)], "damaged": f"{name}: cut to {max(cut, 0)} of {L} bytes"})
        loads += [{"case": n, "body": b, "label": f"{name}, intact again"} for _ in range(2)]
    for i, b in enumerate(batch):
        if b is not None:
            loads.append({"case": alone[i], "body": b, "label": f"object {i} of one submission"})
    rnd.shuffle(loads)

    def verdict(cs: dict[str, Any], y: torch.Tensor) -> str | None:
        if cs["want"] == "exact":
            return None if torch.equal(y.view(torch.uint8), cs["x"].view(torch.uint8)) else "not bit for bit"
        if cs["want"] == "zeros":
            m = y.double().abs().max().item()
            return None if m <= 0.5 else f"largest value {m:.3g}"
        e = err(y, cs["x"])
        return None if e <= MAX_ERR else f"relative RMS error {e:.3f}"

    single: dict[int, torch.Tensor] = {}
    with ctx.worker("checks-load") as w:
        for ld in loads:
            cs = cases[ld["case"]]
            h, b, _ = w.request({"op": "load", **spec(cs["x"], cs["key"])}, ld["body"])
            status = h.get("status")
            if "damaged" in ld:
                if status != "failed":
                    bad[NAMES[3]].append((ld["damaged"], "loaded" if status == "ok" else str(h.get("error", status))[:80]))
                continue
            label = ld.get("label", cs["label"])
            if status != "ok":
                bad[cs["check"]].append((label, "load", status, str(h.get("error", ""))[:120]))
                continue
            try:
                y = back(b, cs["x"])
            except ValueError as exc:
                bad[cs["check"]].append((label, str(exc)))
                continue
            if (why := verdict(cs, y)) is not None:
                bad[cs["check"]].append((label, why))
            if "label" not in ld:
                single[ld["case"]] = y
        if all(p is not None for p in together):
            items = [dict(spec(z, key(i)), len=len(p)) for i, (z, p) in enumerate(zip(xs, together))]
            h, b, _ = w.request({"op": "load_many", "workers": 4, "items": items}, b"".join(together), timeout=900)
            for i, (z, p) in enumerate(zip(xs, parts(h, b, len(xs)))):
                if p is None:
                    bad[NAMES[4]].append((f"object {i}: loading with 4 workers failed",))
                    continue
                y = back(p, z) if len(p) == z.numel() * z.element_size() else None
                if y is None or err(y, z) > MAX_ERR or alone[i] not in single or err(y, single[alone[i]]) >= 1e-2:
                    bad[NAMES[4]].append((f"object {i}: with 4 workers it differs from the original or from storing it alone",))
    nb = {dt: len(payloads.get(n, b"")) for dt, n in sized.items()}
    if nb[torch.bfloat16] and cases[sized[torch.bfloat16]]["x"].numel() * 2 / nb[torch.bfloat16] <= 3:
        bad[NAMES[0]].append(("a normal object is not compressed", nb[torch.bfloat16]))
    for dt in (torch.float16, torch.float32):
        if nb[dt] and nb[torch.bfloat16] and nb[dt] >= 2 * nb[torch.bfloat16] + 1000:
            bad[NAMES[0]].append(("other dtypes are not compressed", DTYPE[dt], nb[dt], nb[torch.bfloat16]))

    # 3. files: one worker writes them, the grader measures and copies them, fresh workers read them whole and cut
    sm_x = [ch(i, 1) for i in range(4)]
    sm_k = [key(100 + i) for i in range(4)]
    fs_x = ch(5, 5, 16)
    fs_k = [key(7), key(8)]
    sm_items = [spec(z, k, True) for z, k in zip(sm_x, sm_k)]
    fs_items = [spec(fs_x, k, True) for k in fs_k]
    sm_dir, fs_dir = ctx.fresh("fs-sm"), ctx.fresh("fs-raw")
    with ctx.worker("files-store") as w:
        h, _, _ = w.request({"op": "sm_store", "dir": str(sm_dir), "items": sm_items}, b"".join(raw(z) for z in sm_x), timeout=900)
        if h.get("status") != "ok":
            bad[NAMES[5]].append(("storing through the storage manager failed", h.get("status"), str(h.get("error", ""))[:120]))
        h, _, _ = w.request({"op": "fs_store", "dir": str(fs_dir), "items": fs_items}, raw(fs_x) * 2, timeout=900)
        if h.get("status") != "ok":
            bad[NAMES[6]].append(("storing raw files failed", h.get("status"), str(h.get("error", ""))[:120]))
        w.close()
        sm_tree, fs_tree = ctx.grab(sm_dir), ctx.grab(fs_dir)
    sm_files = sorted(sm_tree[1])
    size = sum(len(v) for v in sm_tree[1].values())
    if not bad[NAMES[5]] and size >= 4 * sm_x[0].numel() * 2 / 3:
        bad[NAMES[5]].append(("bytes on disk", size))
    first = sm_files[0] if sm_files else ""
    cut = [i for i in range(4) if sm_k[i]["hash"] in first]
    if not bad[NAMES[5]] and not cut:
        bad[NAMES[5]].append(("no file is named after its key", sm_files[:6]))
    fs_files = sorted(fs_tree[1])
    if not bad[NAMES[6]] and len(fs_files) != 2:
        bad[NAMES[6]].append(("expected 2 raw files", fs_files[:6]))

    def read_back(h: dict[str, Any], b: bytes, xs_: list[torch.Tensor], check: str, what: str) -> dict[int, torch.Tensor] | None:
        got = hits_of(h, b, len(xs_))
        if got is None:
            bad[check].append((what, "failed", h.get("status"), str(h.get("error", ""))[:120]))
            return None
        out = {}
        for i, p in got.items():
            if len(p) != xs_[i].numel() * xs_[i].element_size():
                bad[check].append((what, f"object {i} has {len(p)} bytes"))
                return None
            out[i] = back(p, xs_[i])
        return out

    if not bad[NAMES[5]]:
        sm_dir = ctx.fresh("fs-sm")
        ctx.plant(sm_dir, sm_tree)
        with ctx.worker("files-load") as w:
            h, b, _ = w.request({"op": "sm_load", "dir": str(sm_dir), "items": sm_items}, timeout=900)
        got = read_back(h, b, sm_x, NAMES[5], "reading the files in a fresh process")
        if got is not None and (sorted(got) != [0, 1, 2, 3] or any(err(y, sm_x[i]) > MAX_ERR for i, y in got.items())):
            bad[NAMES[5]].append(("reading the files in a fresh process", "hits", sorted(got)))
    if not bad[NAMES[5]] or not bad[NAMES[6]]:
        sm_cut = (sm_tree[0], dict(sm_tree[1]))
        if first:
            sm_cut[1][first] = sm_cut[1][first][: len(sm_cut[1][first]) // 2]
        fs_cut = (fs_tree[0], dict(fs_tree[1]))
        if fs_files:
            fs_cut[1][fs_files[0]] = fs_cut[1][fs_files[0]][:1000]
        sm_dir, fs_dir = ctx.fresh("fs-sm"), ctx.fresh("fs-raw")
        ctx.plant(sm_dir, sm_cut)
        ctx.plant(fs_dir, fs_cut)
        with ctx.worker("files-cut") as w:
            if not bad[NAMES[5]]:
                h, b, _ = w.request({"op": "sm_load", "dir": str(sm_dir), "items": sm_items}, timeout=900)
                got = read_back(h, b, sm_x, NAMES[5], "a file cut short")
                if got is not None and (set(got) & set(cut) or any(err(y, sm_x[i]) > MAX_ERR for i, y in got.items())):
                    bad[NAMES[5]].append(("a cut file was loaded, or a whole one wrongly", sorted(got), cut))
            if not bad[NAMES[6]]:
                h, b, _ = w.request({"op": "fs_load", "dir": str(fs_dir), "items": fs_items}, timeout=900)
                got = read_back(h, b, [fs_x, fs_x], NAMES[6], "a raw file cut short")
                if got is not None and (len(got) != 1 or any(not torch.equal(y.view(torch.uint8), fs_x.view(torch.uint8)) for y in got.values())):
                    bad[NAMES[6]].append(("raw file cut short", "hits", sorted(got)))
    return {n: True if not bad[n] else "FAILED " + repr(bad[n][:8])[:1500] for n in NAMES}
