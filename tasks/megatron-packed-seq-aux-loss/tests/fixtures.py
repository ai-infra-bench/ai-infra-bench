"""Inputs shared by the distributed layer driver and its independent scorer."""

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


def fixture(case):
    lengths, physical_lengths, seed = CASES[case]
    generator = torch.Generator().manual_seed(seed)
    hidden = torch.randn(sum(lengths), HIDDEN_SIZE, generator=generator)
    weight = torch.randn(EXPERTS, HIDDEN_SIZE, generator=generator) / 4
    return lengths, physical_lengths, hidden, weight
