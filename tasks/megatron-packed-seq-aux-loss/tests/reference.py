"""Independent sequence-level load-balancing objective for the synthetic cases."""

import torch


HIDDEN_SIZE = 16
EXPERTS = 4
TOPK = 2
LEARNING_RATE = 0.125
CASES = {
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


def reference(samples: list[torch.Tensor], weight: torch.Tensor, topk: int):
    tokens = torch.cat(samples).double().requires_grad_()
    weights = weight.detach().double().requires_grad_()
    terms = []
    for sample in tokens.split([len(sample) for sample in samples]):
        logits = sample @ weights.T
        selected = logits.detach().topk(topk, dim=-1).indices
        frequencies = torch.bincount(selected.flatten(), minlength=len(weights)).double()
        frequencies /= len(sample) * topk
        probabilities = logits.softmax(dim=-1).mean(dim=0)
        terms.append(len(weights) * (frequencies * probabilities).sum())
    loss = torch.stack(terms).mean()
    input_grad, router_grad = torch.autograd.grad(loss, (tokens, weights))
    return loss.detach(), input_grad, router_grad
