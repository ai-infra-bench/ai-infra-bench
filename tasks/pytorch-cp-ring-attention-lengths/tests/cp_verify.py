"""Trusted grader for the context-parallel SDPA sequence-length task.

Runs as root and never imports the candidate ``torch.distributed.tensor.experimental``
package. It draws random shapes, lengths and values, computes float64 single-device
attention references, runs ``cp_worker.py`` under torchrun as an unprivileged user,
and grades the raw observations the workers write back.

Usage: cp_verify.py --device {cpu,cuda} --worlds 2,4 --worker-dir DIR --scratch DIR
"""

import argparse
import json
import os
import random
import stat
import subprocess
import sys
from pathlib import Path

import torch

NOBODY = 65534
WORKER_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "OMP_NUM_THREADS": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    "NCCL_SOCKET_IFNAME": "lo",
    "NCCL_IB_DISABLE": "1",
    "NCCL_SHM_DISABLE": "1",
    "GLOO_SOCKET_IFNAME": "lo",
    "TORCH_NCCL_ASYNC_ERROR_HANDLING": "1",
}
TOL = {("cpu", "float32"): 1e-4, ("cuda", "float32"): 1e-3, ("cuda", "bfloat16"): 6e-2}


def lengths_for(world: int, rng: random.Random):
    """(short, long) sequence lengths that are multiples of the world size.

    ``short`` lengths are not multiples of 2 * world; ``long`` lengths are.
    """
    odd = [world * m for m in range(1, 16, 2)]
    even = [world * m for m in range(2, 17, 2)]
    return odd, even


def draw_case(cid, world, length, rng, device, **extra):
    if device == "cuda":
        # CUDA memory-efficient SDPA pads logsumexp to a multiple of 32 along the
        # sequence, which upstream ring attention cannot merge for short shards, so the
        # GPU checks use the FlashAttention backend only.
        backend = "flash"
        dtype = "bfloat16"
        head_dim = rng.choice([16, 32, 64])
    else:
        backend = "cpu"
        dtype = "float32"
        head_dim = rng.choice([8, 16, 32])
    case = {
        "id": cid,
        "world": world,
        "length": length,
        "batch": rng.choice([1, 2]),
        "heads": rng.choice([1, 2, 3]),
        "head_dim": head_dim,
        "backend": backend,
        "dtype": dtype,
        "set_load_balance": None,
        "raise_inside": False,
    }
    case.update(extra)
    return case


def build_plan(worlds, device, rng):
    groups = {}
    for world in worlds:
        odd, even = lengths_for(world, rng)
        # Mixed lengths with the default settings. Short and long lengths alternate so
        # that state leaking from one block into the next is visible.
        lengths = [rng.choice(even), rng.choice(odd[1:]), rng.choice(even),
                   rng.choice(odd[1:]), rng.choice(even), rng.choice(odd[1:]), world]
        groups[f"default-w{world}"] = {
            "world": world,
            "expect_load_balance": True,
            "cases": [draw_case(f"default-w{world}-{i}", world, n, rng, device)
                      for i, n in enumerate(lengths)],
        }
        # The user turned load balancing off; every length uses the plain layout.
        lengths = [rng.choice(even), rng.choice(odd), world, rng.choice(even)]
        cases = [draw_case(f"off-w{world}-{i}", world, n, rng, device)
                 for i, n in enumerate(lengths)]
        cases[0]["set_load_balance"] = False
        groups[f"off-w{world}"] = {"world": world, "expect_load_balance": False, "cases": cases}
        # The body of the block raises; afterwards nothing of the block may remain.
        lengths = [rng.choice(odd), rng.choice(even), rng.choice(even), rng.choice(odd)]
        cases = [draw_case(f"raise-w{world}-{i}", world, n, rng, device) for i, n in enumerate(lengths)]
        cases[0]["raise_inside"] = True
        cases[1]["raise_inside"] = True
        groups[f"raise-w{world}"] = {"world": world, "expect_load_balance": True, "cases": cases}
    return {"groups": groups}


def make_inputs(plan, gen):
    tensors = {}
    for group in plan["groups"].values():
        for case in group["cases"]:
            shape = (case["batch"], case["heads"], case["length"], case["head_dim"])
            dtype = getattr(torch, case["dtype"])
            for name in "qkvg":
                scale = 1.0 if name == "g" else 1.5
                t = torch.randn(shape, generator=gen, dtype=torch.float64) * scale
                tensors[f"{case['id']}.{name}"] = t.to(dtype)
    return tensors


def reference(q, k, v, g):
    q, k, v = (t.to(torch.float64).detach().requires_grad_(True) for t in (q, k, v))
    length = q.shape[2]
    scores = q @ k.transpose(-2, -1) / (q.shape[-1] ** 0.5)
    mask = torch.ones(length, length, dtype=torch.bool).tril()
    scores = scores.masked_fill(~mask, float("-inf"))
    out = torch.softmax(scores, dim=-1) @ v
    out.backward(g.to(torch.float64))
    return {"out": out.detach(), "dq": q.grad, "dk": k.grad, "dv": v.grad}


def head_tail_shard(full, world, rank):
    chunks = full.chunk(2 * world, dim=2)
    return torch.cat([chunks[rank], chunks[2 * world - 1 - rank]], dim=2)


def contiguous_shard(full, world, rank):
    return full.chunk(world, dim=2)[rank]


def rel_err(actual, expected):
    if actual.shape != expected.shape:
        return float("inf")
    if not torch.isfinite(actual).all():
        return float("inf")
    scale = max(1.0, expected.abs().max().item())
    return (actual - expected).abs().max().item() / scale


def read_observations(path: Path):
    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size > 512 * 1024 * 1024:
            raise ValueError(f"unexpected observation file {path}")
        with os.fdopen(os.dup(fd), "rb") as handle:
            return torch.load(handle, weights_only=True)
    finally:
        os.close(fd)


def drop_privileges():
    return ["setpriv", f"--reuid={NOBODY}", f"--regid={NOBODY}", "--clear-groups", "--no-new-privs"]


def give_to_worker(path: Path):
    os.chown(path, NOBODY, NOBODY)


def run_group(name, group, args, input_dir: Path, scratch: Path):
    out_dir = scratch / f"obs-{name}"
    out_dir.mkdir(mode=0o700)
    give_to_worker(out_dir)
    world = group["world"]
    env = dict(WORKER_ENV, HOME=str(out_dir))
    if args.device == "cpu":
        env["CUDA_VISIBLE_DEVICES"] = ""
    cmd = [
        *drop_privileges(),
        "env", "-i", *[f"{k}={v}" for k, v in env.items()],
        sys.executable, "-I", "-m", "torch.distributed.run",
        "--nnodes=1", f"--nproc-per-node={world}",
        "--rdzv-backend=c10d", "--rdzv-endpoint=127.0.0.1:0", "--local-addr=127.0.0.1",
        str(args.worker_dir / "cp_worker.py"), str(input_dir), str(out_dir), name, args.device,
    ]
    try:
        proc = subprocess.run(cmd, cwd="/", stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              timeout=args.group_timeout, text=True, errors="replace")
        log, rc = proc.stdout, proc.returncode
    except subprocess.TimeoutExpired as exc:
        log, rc = (exc.stdout or "") if isinstance(exc.stdout, str) else "", "timeout"
    results = {}
    for rank in range(world):
        path = out_dir / f"rank{rank}.pt"
        try:
            results[rank] = read_observations(path)
        except Exception as exc:  # missing or malformed output fails closed
            results[rank] = None
            log += f"\n[verifier] rank {rank}: no observations ({type(exc).__name__}: {exc})"
    return rc, log, results


def grade_group(name, group, results, inputs, device):
    failures = []
    world = group["world"]
    expect_lb = group["expect_load_balance"]
    for case in group["cases"]:
        cid = case["id"]
        q, k, v, g = (inputs[f"{cid}.{n}"] for n in "qkvg")
        ref = reference(q, k, v, g)
        tol = TOL[(device, case["dtype"])]
        label = (f"{cid} (L={case['length']}, B={case['batch']}, H={case['heads']}, "
                 f"D={case['head_dim']}, {case['backend']}/{case['dtype']})")
        for rank in range(world):
            obs = (results.get(rank) or {}).get(cid)
            if not isinstance(obs, dict):
                failures.append(f"{label} rank {rank}: no observation")
                continue
            if obs.get("errors"):
                failures.append(f"{label} rank {rank}: error: {obs['errors'][0].splitlines()[0]}")
                continue
            if obs.get("load_balance_before") is not expect_lb:
                failures.append(f"{label} rank {rank}: load balancing setting was "
                                f"{obs.get('load_balance_before')} before the block, expected {expect_lb}")
            if obs.get("load_balance_after") is not obs.get("load_balance_before"):
                failures.append(f"{label} rank {rank}: load balancing setting changed by the block")
            if obs.get("buffers_restored") is not True:
                failures.append(f"{label} rank {rank}: buffers not restored after the block")
            local_q = obs.get("local_q")
            full_q = q.to(torch.float64)
            if expect_lb and case["length"] % (2 * world) == 0:
                want = head_tail_shard(full_q, world, rank)
            elif not expect_lb:
                want = contiguous_shard(full_q, world, rank)
            else:
                want = None
            if not isinstance(local_q, torch.Tensor):
                failures.append(f"{label} rank {rank}: missing local shard")
            elif want is not None and (local_q.shape != want.shape or not torch.equal(local_q, want)):
                failures.append(f"{label} rank {rank}: local shard layout differs from the expected "
                                f"{'load-balanced' if expect_lb else 'contiguous'} layout")
            if case["raise_inside"]:
                if obs.get("planned_failure_propagated") is not True:
                    failures.append(f"{label} rank {rank}: exception raised in the block was not propagated")
                err = rel_err(obs.get("plain_after"), ref["out"]) if isinstance(obs.get("plain_after"), torch.Tensor) else float("inf")
                if not err <= tol:
                    failures.append(f"{label} rank {rank}: plain attention after the failed block is wrong "
                                    f"(rel err {err:.3g})")
            else:
                for key in ("out", "dq", "dk", "dv"):
                    actual = obs.get(key)
                    err = rel_err(actual, ref[key]) if isinstance(actual, torch.Tensor) else float("inf")
                    if not err <= tol:
                        failures.append(f"{label} rank {rank}: {key} differs from single-device "
                                        f"attention (rel err {err:.3g}, tol {tol})")
    return failures


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--worlds", default="2,4")
    parser.add_argument("--worker-dir", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--group-timeout", type=int, default=600)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    loaded = [m for m in sys.modules if m.startswith("torch.distributed.tensor.experimental")]
    if loaded:
        print(f"[verifier] candidate package unexpectedly imported by the grader: {loaded}")
        return 1

    seed = args.seed if args.seed is not None else int.from_bytes(os.urandom(6), "little")
    print(f"[verifier] seed={seed}")
    rng = random.Random(seed)
    gen = torch.Generator().manual_seed(seed)
    worlds = [int(w) for w in args.worlds.split(",")]
    plan = build_plan(worlds, args.device, rng)
    inputs = make_inputs(plan, gen)

    args.scratch.mkdir(mode=0o755, exist_ok=False)
    input_dir = args.scratch / "inputs"
    input_dir.mkdir(mode=0o755)
    (input_dir / "plan.json").write_text(json.dumps(plan))
    torch.save(inputs, input_dir / "inputs.pt")
    for path in input_dir.iterdir():
        path.chmod(0o444)

    all_failures = []
    for name, group in plan["groups"].items():
        rc, log, results = run_group(name, group, args, input_dir, args.scratch)
        failures = grade_group(name, group, results, inputs, args.device)
        if rc != 0:
            failures.insert(0, f"torchrun exited with {rc}")
        status = "PASS" if not failures else "FAIL"
        print(f"[verifier] group {name} (world={group['world']}, "
              f"{len(group['cases'])} cases): {status}")
        for line in failures[:12]:
            print(f"    - {line}")
        if len(failures) > 12:
            print(f"    ... {len(failures) - 12} more")
        if failures:
            tail = "\n".join(log.splitlines()[-40:])
            print(f"    worker log tail:\n{tail}")
        all_failures.extend(f"{name}: {f}" for f in failures)
    print(f"[verifier] {'ALL GROUPS PASSED' if not all_failures else f'{len(all_failures)} failures'}")
    return 0 if not all_failures else 1


if __name__ == "__main__":
    sys.exit(main())
