"""Single-process reference training. Root-only: the rank workers never receive this module."""

import torch
from torch import nn

from pp_models import batch, build_blocks, loss_fn


def reference(cfg):
    """Single-process training with the same microbatching and gradient averaging."""
    blocks = build_blocks(cfg)
    model = nn.ModuleList(blocks)
    params = dict(model.named_parameters())
    opt = torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    grads, losses = [], []
    for step in range(cfg["steps"]):
        opt.zero_grad(set_to_none=True)
        x, y = batch(cfg, step)
        step_losses = []
        for xm, ym in zip(x.tensor_split(cfg["n_microbatches"]), y.tensor_split(cfg["n_microbatches"]), strict=True):
            h = xm
            for block in blocks:
                h = block(h)
            loss = loss_fn(h, ym)
            (loss / cfg["n_microbatches"]).backward()
            step_losses.append(loss.detach().clone())
        grads.append({name: p.grad.detach().clone() for name, p in params.items()})
        losses.append(torch.stack(step_losses))
        opt.step()
    final = {name: p.detach().clone() for name, p in params.items()}
    return {"grads": grads, "losses": losses, "params": final}
