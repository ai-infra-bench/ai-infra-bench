"""Score rank observations without loading code from the candidate checkout."""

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
from reference import reference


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


def check_case(case, reports):
    lengths, _, hidden, weight = fixture(case)
    expected_loss, expected_input_grad, expected_router_grad = reference(
        list(hidden.split(lengths)), weight, TOPK
    )
    observed_loss = 0.0
    observed_router_grad = torch.zeros_like(expected_router_grad)
    seen = torch.zeros(len(hidden), dtype=torch.long)
    input_gradients = []
    input_grad_error = 0.0
    for report in reports:
        ids = torch.tensor(report["ids"])
        if ids.dtype != torch.long or ids.ndim != 2 or not ((ids >= 0) & (ids <= len(hidden))).all():
            raise AssertionError("Invalid token IDs in rank observations")
        if report["output_shape"] != [*ids.shape, HIDDEN_SIZE] or report["output_finite"] is not True:
            raise AssertionError("The layer did not preserve its input layout and finite output")
        valid = ids > 0
        seen += torch.bincount(ids[valid] - 1, minlength=len(hidden))
        want_input_grad = torch.zeros((*ids.shape, HIDDEN_SIZE), dtype=torch.float64)
        want_input_grad[valid] = expected_input_grad[ids[valid] - 1]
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
        observed_loss += loss
        observed_router_grad += router_grad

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
    for report in reports:
        torch.testing.assert_close(
            torch.tensor(report["updated_router"], dtype=torch.float64),
            weight.double() - LEARNING_RATE * expected_router_grad,
            atol=3e-6,
            rtol=3e-5,
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("ranks", type=int)
    parser.add_argument("cases", nargs="+", choices=CASES)
    args = parser.parse_args()

    names = {f"{case}-{rank}.json" for case in args.cases for rank in range(args.ranks)}
    if {path.name for path in args.directory.iterdir()} != names:
        raise AssertionError("Missing or unexpected rank reports")
    for case in args.cases:
        reports = [read_report(args.directory / f"{case}-{rank}.json") for rank in range(args.ranks)]
        check_case(case, reports)


if __name__ == "__main__":
    main()
