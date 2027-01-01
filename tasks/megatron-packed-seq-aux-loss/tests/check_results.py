"""Score rank observations strictly in root against private per-run randomized inputs."""

import argparse
import json
import math
import os
from pathlib import Path
import stat
import sys

import torch


sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import CASES, HIDDEN_SIZE, LEARNING_RATE, TOPK, fixture
from reference import reference, reference_per_rank


def read_report(path):
    max_bytes = 512_000
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(fd, "rb") as stream:
            metadata = os.fstat(stream.fileno())
            if not stat.S_ISREG(metadata.st_mode) or metadata.st_size > max_bytes:
                raise ValueError("expected a bounded regular file")
            contents = stream.read(max_bytes + 1)
        if len(contents) > max_bytes:
            raise ValueError("rank report exceeds size limit")
        report = json.loads(contents)
    except (OSError, ValueError) as error:
        raise AssertionError(f"Invalid rank report {path.name}: {error}") from error
    if not isinstance(report, dict):
        raise AssertionError(f"Invalid rank report {path.name}: expected a JSON object")
    return report


def _tensors_close(a: torch.Tensor, b: torch.Tensor, *, atol: float = 3e-5, rtol: float = 3e-4) -> bool:
    return bool(torch.allclose(a, b, atol=atol, rtol=rtol))


def check_case(case, reports, *, case_spec=None):
    if case_spec is None:
        lengths, _, hidden, weight = fixture(case)
        learning_rate = LEARNING_RATE
        hidden_size = HIDDEN_SIZE
        topk = TOPK
        strict_meta = False
    else:
        lengths = tuple(case_spec["lengths"])
        hidden = torch.tensor(case_spec["hidden"], dtype=torch.float32)
        weight = torch.tensor(case_spec["weight"], dtype=torch.float32)
        learning_rate = float(case_spec["learning_rate"])
        hidden_size = int(hidden.shape[-1])
        topk = TOPK
        strict_meta = True

    samples = list(hidden.split(lengths))
    expected_loss, expected_input_grad, expected_router_grad = reference(
        samples, weight, topk
    )
    observed_loss = 0.0
    observed_router_grad = torch.zeros_like(expected_router_grad)
    seen = torch.zeros(len(hidden), dtype=torch.long)
    input_gradients = []
    input_grad_error = 0.0
    expected_ranks = len(reports)
    rank_token_id_sets: list[set[int]] = []
    per_rank_observed: list[tuple[float, torch.Tensor]] = []

    for expected_rank, report in enumerate(reports):
        if strict_meta:
            if report.get("case") != case:
                raise AssertionError("Case mismatch in rank observation")
            if report.get("rank") != expected_rank or report.get("world_size") != expected_ranks:
                raise AssertionError("Rank/world_size mismatch in rank observation")
            pre_weight = report.get("pre_step_router_weight")
            if pre_weight is None:
                raise AssertionError("Missing pre_step_router_weight in rank observation")
            torch.testing.assert_close(
                torch.tensor(pre_weight, dtype=torch.float64),
                weight.double(),
                atol=0.0,
                rtol=0.0,
            )

        ids = torch.tensor(report["ids"])
        if ids.dtype != torch.long or ids.ndim != 2 or not ((ids >= 0) & (ids <= len(hidden))).all():
            raise AssertionError("Invalid token IDs in rank observations")
        if report["output_shape"] != [*ids.shape, hidden_size] or report["output_finite"] is not True:
            raise AssertionError("The layer did not preserve its input layout and finite output")
        valid = ids > 0
        valid_ids = ids[valid]
        rank_token_id_sets.append(set(int(v) for v in valid_ids.tolist()))
        seen += torch.bincount(valid_ids - 1, minlength=len(hidden))
        want_input_grad = torch.zeros((*ids.shape, hidden_size), dtype=torch.float64)
        want_input_grad[valid] = expected_input_grad[valid_ids - 1]
        got_input_grad = torch.tensor(report["input_grad"], dtype=torch.float64)
        router_grad = torch.tensor(report["router_grad"], dtype=torch.float64)
        loss = report["loss"]
        if got_input_grad.shape != want_input_grad.shape or router_grad.shape != expected_router_grad.shape:
            raise AssertionError("Invalid gradient shapes in rank observations")
        if (
            type(loss) not in (float, int)
            or not math.isfinite(loss)
            or not torch.isfinite(got_input_grad).all()
            or not torch.isfinite(router_grad).all()
        ):
            raise AssertionError("Non-finite or invalid values in rank observations")
        input_gradients.append((got_input_grad, want_input_grad))
        input_grad_error = max(
            input_grad_error, (got_input_grad - want_input_grad).abs().max().item()
        )
        observed_loss += float(loss)
        observed_router_grad += router_grad
        per_rank_observed.append((float(loss), router_grad))

    print(
        f"{case} loss={observed_loss:.8f} expected={expected_loss.item():.8f} "
        f"router_grad_error={(observed_router_grad - expected_router_grad).abs().max().item():.8g} "
        f"max_input_grad_error={input_grad_error:.8g}",
        flush=True,
    )
    if not torch.equal(seen, torch.ones_like(seen)):
        raise AssertionError("The packing path must place each logical token once")
    torch.testing.assert_close(observed_loss, expected_loss.item(), atol=3e-6, rtol=3e-5)
    torch.testing.assert_close(observed_router_grad, expected_router_grad, atol=3e-6, rtol=3e-5)
    for got_input_grad, want_input_grad in input_gradients:
        torch.testing.assert_close(got_input_grad, want_input_grad, atol=3e-6, rtol=3e-5)

    # Multi-rank anti-hoarding & authentic per-rank contribution check:
    # Each rank must match either its true local-token contribution (rank-local autograd)
    # or a uniform 1/world_size distributed shard (all-reduced autograd). A forged report
    # where rank 0 carries the full global loss/gradient while other token-holding ranks
    # report zeros fails closed here.
    if expected_ranks > 1:
        token_holding_ranks = [r for r, tids in enumerate(rank_token_id_sets) if tids]
        if len(token_holding_ranks) > 1:
            expected_per_rank = reference_per_rank(samples, weight, topk, rank_token_id_sets)
            uniform_loss = expected_loss.item() / expected_ranks
            uniform_grad = expected_router_grad / expected_ranks
            for rank_idx, ((obs_loss_r, obs_grad_r), (exp_loss_r, exp_grad_r)) in enumerate(
                zip(per_rank_observed, expected_per_rank, strict=True)
            ):
                loss_local_ok = math.isclose(obs_loss_r, exp_loss_r, rel_tol=3e-4, abs_tol=3e-5)
                loss_unif_ok = math.isclose(obs_loss_r, uniform_loss, rel_tol=3e-4, abs_tol=3e-5)
                grad_local_ok = _tensors_close(obs_grad_r, exp_grad_r)
                grad_unif_ok = _tensors_close(obs_grad_r, uniform_grad)
                if not ((loss_local_ok and grad_local_ok) or (loss_unif_ok and grad_unif_ok)):
                    raise AssertionError(
                        f"Rank {rank_idx} reported non-authentic distributed loss/router_grad "
                        f"(obs_loss={obs_loss_r:.6g}, local_expected={exp_loss_r:.6g}, uniform_expected={uniform_loss:.6g})"
                    )

    # Recompute expected post-SGD router weights independently in root from the float64 reference.
    recomputed_from_reference = weight.double() - learning_rate * expected_router_grad
    for report in reports:
        updated = torch.tensor(report["updated_router"], dtype=torch.float64)
        torch.testing.assert_close(updated, recomputed_from_reference, atol=3e-6, rtol=3e-5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("directory", type=Path)
    parser.add_argument("ranks", type=int)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()

    bundle = read_report(args.inputs)
    case_specs = bundle.get("cases")
    if not isinstance(case_specs, dict):
        raise AssertionError("Invalid private input bundle")

    names = {f"{case}-{rank}.json" for case in args.cases for rank in range(args.ranks)}
    if {path.name for path in args.directory.iterdir()} != names:
        raise AssertionError("Missing or unexpected rank reports")
    for case in args.cases:
        reports = [read_report(args.directory / f"{case}-{rank}.json") for rank in range(args.ranks)]
        check_case(case, reports, case_spec=case_specs[case])


if __name__ == "__main__":
    main()
