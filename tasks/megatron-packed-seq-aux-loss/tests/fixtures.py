"""Root-only fixture definitions and per-run CSPRNG input generation."""

from __future__ import annotations

import secrets
import torch


HIDDEN_SIZE = 16
EXPERTS = 4
TOPK = 2
LEARNING_RATE = 0.125
# Same examples, router and masks in both representations.
MASKED = ((7, 0, 5), (8, 8, 8), 311)
CASES = {
    "unpacked-masked": MASKED,
    "fixed-masked": MASKED,
    "fixed-padded": ((5, 7, 3), (8, 8, 8), 655),
    "unpacked": ((4, 4, 4), (4, 4, 4), 19),
    "fixed": ((4, 4, 4), (4, 4, 4), 19),
    "fixed-documents": ((4, 4, 4), (4, 4, 4), 19),
    "compact": ((3, 5, 11), (3, 5, 11), 104),
    "padded": ((3, 5, 11), (8, 8, 16), 104),
    "skewed": ((1, 7, 13, 4), (8, 8, 16, 8), 507),
}


def fixture(case, seed_override=None):
    lengths, physical_lengths, default_seed = CASES[case]
    seed = default_seed if seed_override is None else int(seed_override)
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(sum(lengths), HIDDEN_SIZE, generator=generator)
    weight = torch.randn(EXPERTS, HIDDEN_SIZE, generator=generator) / 4
    return lengths, physical_lengths, hidden, weight


def generate_run_bundles(cases, *, deterministic_seed=None):
    """Build separate root-private and worker-public per-run randomized bundles.

    - ``private_bundle`` (root-only 0600) holds the full ``hidden`` tensors and
      all case parameters used by the root broker and root scorer.
    - ``worker_bundle`` (worker-readable 0444) holds ONLY the case metadata
      (``lengths``, ``physical_lengths``, ``weight``, ``learning_rate``,
      ``pad_fill``) — NEVER ``hidden``, NEVER any key/salt, and NEVER any
      reference expectation. Each rank receives only its own rank-local slice
      of ``hidden`` from the root broker after layout partitioning.
    """
    if deterministic_seed is not None:
        base_gen = torch.Generator().manual_seed(int(deterministic_seed))
        def _next_seed():
            return int(torch.randint(1, 2**31 - 1, (1,), generator=base_gen).item())
        lr_step = int(torch.randint(0, 16, (1,), generator=base_gen).item())
        pad_step = int(torch.randint(1, 17, (1,), generator=base_gen).item())
        pad_sign = -1.0 if int(torch.randint(0, 2, (1,), generator=base_gen).item()) else 1.0
    else:
        def _next_seed():
            return secrets.randbits(31) or 1
        lr_step = secrets.randbelow(16)
        pad_step = 1 + secrets.randbelow(16)
        pad_sign = -1.0 if secrets.randbelow(2) else 1.0

    learning_rate = round(0.0625 + lr_step * 0.0125, 6)
    pad_fill = round(pad_sign * (0.125 + pad_step * 0.0625), 6)

    group_seeds = {}
    private_cases = {}
    worker_cases = {}
    for case in cases:
        lengths, physical_lengths, group_tag = CASES[case]
        if group_tag not in group_seeds:
            group_seeds[group_tag] = _next_seed()
        _, _, hidden, weight = fixture(case, seed_override=group_seeds[group_tag])
        public_spec = {
            "lengths": list(lengths),
            "physical_lengths": list(physical_lengths),
            "weight": weight.tolist(),
            "learning_rate": learning_rate,
            "pad_fill": pad_fill,
        }
        worker_cases[case] = public_spec
        private_cases[case] = {
            **public_spec,
            "hidden": hidden.tolist(),
        }

    common = {
        "schema": "megatron-packed-seq-inputs/2",
        "hidden_size": HIDDEN_SIZE,
        "experts": EXPERTS,
        "topk": TOPK,
    }
    return {**common, "cases": private_cases}, {**common, "cases": worker_cases}
