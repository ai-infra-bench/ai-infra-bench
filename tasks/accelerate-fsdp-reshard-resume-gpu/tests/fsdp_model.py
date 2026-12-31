"""Model, data and optimizer recipe shared by the trusted reference and the distributed harness.

Nothing here imports Accelerate. The verifier imports this module to compute the uninterrupted
single-process reference; the harness imports it to build the same model before sharding it.
"""

import torch
import torch.nn as nn

GLOBAL_BATCH = 12  # divisible by every world size the verifier uses (1, 2, 3, 4)
SEQ_LEN = 4


class ResumeNet(nn.Module):
    """Small model with deliberately awkward shapes, an optional tied output head and an optional frozen layer."""

    def __init__(self, spec):
        super().__init__()
        vocab, dim, hidden = spec["vocab"], spec["dim"], spec["hidden"]
        self.emb = nn.Embedding(vocab, dim)
        self.a = nn.Linear(dim, hidden)
        self.b = nn.Linear(hidden, dim)
        self.frozen = nn.Linear(dim, dim)
        self.head = nn.Linear(dim, vocab, bias=False)
        if spec["tied"]:
            self.head.weight = self.emb.weight
        if spec["frozen"]:
            self.frozen.requires_grad_(False)

    def forward(self, ids):
        h = self.emb(ids).mean(1)
        h = torch.tanh(self.a(h))
        h = torch.tanh(self.b(h))
        h = self.frozen(h)
        return self.head(h)


def build_model(spec, init_seed):
    torch.manual_seed(init_seed)
    return ResumeNet(spec).to(torch.float64)


def trainable_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def build_optimizer(spec, params):
    o = spec["optim"]
    return torch.optim.AdamW(
        params, lr=o["lr"], betas=tuple(o["betas"]), eps=o["eps"], weight_decay=o["weight_decay"], amsgrad=o["amsgrad"]
    )


def build_scheduler(spec, optimizer):
    return torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=spec["optim"]["gamma"])


def batch(spec, step):
    g = torch.Generator().manual_seed(spec["data_seed"] * 1000 + step)
    ids = torch.randint(0, spec["vocab"], (GLOBAL_BATCH, SEQ_LEN), generator=g)
    target = torch.randn(GLOBAL_BATCH, spec["vocab"], generator=g, dtype=torch.float64)
    return ids, target


def loss_fn(logits, target):
    return (logits - target).pow(2).mean()
