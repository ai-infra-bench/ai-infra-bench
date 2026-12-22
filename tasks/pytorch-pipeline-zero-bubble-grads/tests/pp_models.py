"""Models, data and the single-process reference shared by the verifier and its rank workers.

Every rank builds the complete model from the same seed and keeps only its own stages, so the
pipelined parameters start bit-identical to the reference. Parameter names are global
(``<block index>.<parameter name>``) so pipelined and reference values can be matched directly.
"""

import torch
import torch.nn.functional as F
from torch import nn


class Plain(nn.Module):
    """An ordinary residual MLP block; nothing is shared."""

    def __init__(self, d):
        super().__init__()
        self.up = nn.Linear(d, 2 * d)
        self.down = nn.Linear(2 * d, d)

    def forward(self, x):
        return x + self.down(torch.tanh(self.up(x)))


class Looped(nn.Module):
    """One linear layer applied ``iters`` times (recurrent depth), with a residual around each use."""

    def __init__(self, d, iters):
        super().__init__()
        self.iters = iters
        self.cell = nn.Linear(d, d)

    def forward(self, x):
        for _ in range(self.iters):
            x = x + 0.5 * torch.tanh(self.cell(x))
        return x


class Tied(nn.Module):
    """Two projection modules that share one weight matrix, the second one using it transposed."""

    def __init__(self, d):
        super().__init__()
        self.proj = nn.Linear(d, 2 * d, bias=False)
        self.norm = nn.LayerNorm(2 * d, elementwise_affine=False)

    def forward(self, x):
        h = torch.tanh(self.norm(self.proj(x)))
        return x + F.linear(h, self.proj.weight.t())


class TiedModules(nn.Module):
    """Two nn.Linear modules tied to the same weight, applied one after the other."""

    def __init__(self, d):
        super().__init__()
        self.first = nn.Linear(d, d)
        self.second = nn.Linear(d, d)
        self.second.weight = self.first.weight

    def forward(self, x):
        return self.second(F.gelu(self.first(x))) + x


class Siblings(nn.Module):
    """One weight used by two parallel branches that read the same input."""

    def __init__(self, d):
        super().__init__()
        self.w = nn.Parameter(torch.randn(d, d) / d**0.5)

    def forward(self, x):
        return x + torch.tanh(x @ self.w) * torch.sigmoid(x @ self.w.t())


BLOCKS = {
    "plain": lambda d: Plain(d),
    "looped2": lambda d: Looped(d, 2),
    "looped3": lambda d: Looped(d, 3),
    "tied": lambda d: Tied(d),
    "tied_modules": lambda d: TiedModules(d),
    "siblings": lambda d: Siblings(d),
}

DTYPE = torch.float64


def build_blocks(cfg):
    """All blocks of the model, initialized from the case seed (on CPU)."""
    torch.manual_seed(cfg["seed"])
    blocks = []
    for name in cfg["blocks"]:
        block = BLOCKS[name](cfg["dim"]).to(DTYPE)
        with torch.no_grad():
            for param in block.parameters():
                param.add_(0.05 * torch.randn_like(param))
        blocks.append(block)
    return blocks


def stage_bounds(cfg):
    """[(first block, end block)] for every pipeline stage."""
    bounds, start = [], 0
    for count in cfg["split"]:
        bounds.append((start, start + count))
        start += count
    if start != len(cfg["blocks"]):
        raise ValueError("split does not cover the model")
    return bounds


class StageModule(nn.Module):
    def __init__(self, blocks, offset):
        super().__init__()
        self.offset = offset
        self.blocks = nn.ModuleList(blocks)

    def forward(self, x):
        for block in self.blocks:
            x = block(x)
        return x

    def global_named_parameters(self):
        for name, param in self.named_parameters():
            _, index, rest = name.split(".", 2)
            yield f"{self.offset + int(index)}.{rest}", param


def batch(cfg, step):
    gen = torch.Generator().manual_seed(cfg["seed"] * 1000 + step)
    x = torch.randn(cfg["batch"], cfg["dim"], generator=gen, dtype=DTYPE)
    y = torch.randn(cfg["batch"], cfg["dim"], generator=gen, dtype=DTYPE)
    return x, y


def loss_fn(output, target):
    return F.mse_loss(output, target)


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
