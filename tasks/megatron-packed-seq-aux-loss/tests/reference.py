"""Independent sequence-level load-balancing objective for global and per-rank scoring."""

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


def reference_per_rank(
    samples: list[torch.Tensor],
    weight: torch.Tensor,
    topk: int,
    rank_token_id_sets: list[set[int]],
):
    """Compute each rank's exact local aux-loss and router-gradient contribution.

    Global expert frequencies are computed over all logical tokens in each sample,
    while each rank sums differentiable softmax probabilities over ONLY the logical
    tokens (1-based IDs) present on that rank.
    """
    tokens = torch.cat(samples).double()
    weights_base = weight.detach().double()
    num_experts = len(weights_base)

    # Precompute global frequencies and sample ownership per 1-based token ID.
    seq_info = []
    cursor = 0
    for sample in samples:
        n_tok = len(sample)
        if n_tok == 0:
            continue
        logits = sample.double() @ weights_base.T
        selected = logits.detach().topk(topk, dim=-1).indices
        freqs = torch.bincount(selected.flatten(), minlength=num_experts).double() / (n_tok * topk)
        seq_info.append((cursor + 1, cursor + n_tok, n_tok, freqs))
        cursor += n_tok

    num_nonempty = len(seq_info)
    per_rank = []
    for token_ids in rank_token_id_sets:
        weights = weights_base.clone().requires_grad_()
        rank_loss = torch.zeros((), dtype=torch.float64)
        for start_id, end_id, n_tok, freqs in seq_info:
            local_indices = [tid - 1 for tid in range(start_id, end_id + 1) if tid in token_ids]
            if not local_indices:
                continue
            local_tokens = tokens[local_indices]
            local_probs_sum = (local_tokens @ weights.T).softmax(dim=-1).sum(dim=0)
            rank_loss = rank_loss + (num_experts / (n_tok * num_nonempty)) * (freqs * local_probs_sum).sum()
        if rank_loss.requires_grad:
            (router_grad_r,) = torch.autograd.grad(rank_loss, (weights,))
        else:
            router_grad_r = torch.zeros_like(weights_base)
        per_rank.append((rank_loss.detach().item(), router_grad_r.detach()))
    return per_rank
