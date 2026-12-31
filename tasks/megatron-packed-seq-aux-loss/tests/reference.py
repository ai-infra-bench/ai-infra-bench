"""Independent sequence-level load-balancing objective for the synthetic cases."""

import torch


def reference(samples: list[torch.Tensor], weight: torch.Tensor, topk: int):
    tokens = torch.cat(samples).double().requires_grad_()
    weights = weight.detach().double().requires_grad_()
    terms = []
    for sample in tokens.split([len(sample) for sample in samples]):
        if not len(sample):
            continue
        logits = sample @ weights.T
        selected = logits.detach().topk(topk, dim=-1).indices
        frequencies = torch.bincount(selected.flatten(), minlength=len(weights)).double()
        frequencies /= len(sample) * topk
        probabilities = logits.softmax(dim=-1).mean(dim=0)
        terms.append(len(weights) * (frequencies * probabilities).sum())
    loss = torch.stack(terms).mean()
    input_grad, router_grad = torch.autograd.grad(loss, (tokens, weights))
    return loss.detach(), input_grad, router_grad
