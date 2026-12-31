#!/usr/bin/env python3
"""Standalone pristine baseline implementation of AsyncGRPO tree packing.

Matches the unmodified base commit behavior of TreeRow, TokenBudgetBatcher,
and DataCollatorForRollout (including DataCollatorMixin dispatch and accelerate
logging) so the trusted baseline worker has symmetric runtime overhead while
never importing or executing any candidate code from /workspace/trl.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from itertools import chain
import math
from typing import Any

from accelerate.logging import get_logger
import numpy as np
import torch
from transformers.data.data_collator import DataCollatorMixin

logger = get_logger(__name__)


def pad(
    tensors: list[torch.Tensor],
    padding_value: int | float = 0,
    padding_side: str = "right",
    pad_to_multiple_of: int | None = None,
) -> torch.Tensor:
    output_shape = np.max([t.shape for t in tensors], 0).tolist()
    if pad_to_multiple_of is not None:
        remainder = output_shape[0] % pad_to_multiple_of
        if remainder != 0:
            output_shape[0] += pad_to_multiple_of - remainder
    output = torch.full(
        (len(tensors), *output_shape),
        padding_value,
        dtype=tensors[0].dtype,
        device=tensors[0].device,
    )
    for i, t in enumerate(tensors):
        if padding_side == "left":
            seq_start = output_shape[0] - t.shape[0]
        elif padding_side == "right":
            seq_start = 0
        else:
            raise ValueError("padding_side must be 'left' or 'right'")
        seq_slice = slice(seq_start, seq_start + t.shape[0])
        slices = (seq_slice,) + tuple(slice(0, s) for s in t.shape[1:])
        output[i][slices] = t
    return output


class TreeRow:
    """Pristine unmodified baseline TreeRow (per-token dict trie)."""

    def __init__(self):
        self.samples: list[dict[str, Any]] = []
        self.sample_nodes: list[list[int]] = []
        self.tokens: list[int] = []
        self.children: list[dict[tuple[int, int | None], int]] = []
        self.roots: dict[tuple[int, int | None], int] = {}
        self.groups: set[Any] = set()
        self.trained = 0
        self.load = 0

    def fits(self, sample: dict[str, Any], budget: int) -> bool:
        input_ids = sample["input_ids"].tolist()
        children, shared = self.roots, 0
        for key in zip(input_ids, [*input_ids[1:], None], strict=True):
            if key not in children:
                break
            children = self.children[children[key]]
            shared += 1
        novel = len(input_ids) - shared
        return len(self.tokens) + novel <= budget and self.trained + int(sample["completion_mask"].sum()) <= budget

    def cost(self, sample: dict[str, Any]) -> int:
        input_ids = sample["input_ids"].tolist()
        children, shared = self.roots, 0
        for key in zip(input_ids, [*input_ids[1:], None], strict=True):
            if key not in children:
                break
            children = self.children[children[key]]
            shared += 1
        return sum(depth + 1 for depth in range(shared, len(input_ids)))

    def add(self, sample: dict[str, Any]) -> None:
        input_ids = sample["input_ids"].tolist()
        children = self.roots
        nodes = []
        for depth, key in enumerate(zip(input_ids, [*input_ids[1:], None], strict=True)):
            if key not in children:
                children[key] = len(self.tokens)
                self.tokens.append(key[0])
                self.children.append({})
                self.load += depth + 1
            nodes.append(children[key])
            children = self.children[nodes[-1]]
        self.samples.append(sample)
        self.sample_nodes.append(nodes)
        self.groups.add(sample["group_id"])
        self.trained += int(sample["completion_mask"].sum())

    def pack(self) -> dict[str, torch.Tensor]:
        input_ids, position_ids, offsets, paths, kv_index, cu_seqlens_k = [], [], [0], [], [], [0]
        parents, depths = [], []
        packed = [0] * len(self.tokens)
        stack = [(node, None, 0) for node in reversed(self.roots.values())]
        while stack:
            node, parent, depth = stack.pop()
            segment = len(paths)
            start = len(input_ids)
            parents.append(-1 if parent is None else parent)
            depths.append(0 if parent is None else depths[parent] + 1)
            while True:
                packed[node] = len(input_ids)
                input_ids.append(self.tokens[node])
                position_ids.append(depth)
                depth += 1
                if len(self.children[node]) != 1:
                    break
                node = next(iter(self.children[node].values()))
            offsets.append(len(input_ids))
            paths.append((paths[parent] if parent is not None else []) + list(range(start, len(input_ids))))
            kv_index.extend(paths[-1])
            cu_seqlens_k.append(len(kv_index))
            stack.extend((child, segment, depth) for child in reversed(self.children[node].values()))

        lengths = [end - start for start, end in zip(offsets[:-1], offsets[1:], strict=True)]
        shift_labels = [-100] * len(input_ids)
        sampling_mask = [[] for _ in input_ids]
        num_logprobs = max(sample["sampler_ids"].shape[1] for sample in self.samples)
        sampler_ids = np.full((len(input_ids), num_logprobs), -1, dtype=np.int64)
        sampler_log_probs = np.full((len(input_ids), num_logprobs), -math.inf, dtype=np.float32)
        token_index, old_log_probs, advantages, segment_id = [], [], [], []
        for i, (sample, nodes) in enumerate(zip(self.samples, self.sample_nodes, strict=True)):
            ids, mask, logps = (sample[key].tolist() for key in ("input_ids", "completion_mask", "old_log_probs"))
            first = len(token_index)
            for p in range(1, len(nodes)):
                if mask[p]:
                    shift_labels[packed[nodes[p - 1]]] = ids[p]
                    sampling_mask[packed[nodes[p - 1]]] = sample["sampling_mask"][p]
                    token_index.append(packed[nodes[p - 1]])
                    old_log_probs.append(logps[p])
                    advantages.append(sample["advantage"])
                    segment_id.append(i)
            trained = np.flatnonzero(sample["completion_mask"][1:]) + 1
            sampler_ids[token_index[first:], : sample["sampler_ids"].shape[1]] = sample["sampler_ids"][trained]
            sampler_log_probs[token_index[first:], : sample["sampler_ids"].shape[1]] = sample["sampler_log_probs"][
                trained
            ]
        return {
            "input_ids": torch.tensor(input_ids),
            "position_ids": torch.tensor(position_ids),
            "shift_labels": torch.tensor(shift_labels),
            "sampling_mask": torch.tensor(list(chain.from_iterable(sampling_mask)), dtype=torch.long),
            "sampling_mask_counts": torch.tensor(list(map(len, sampling_mask))),
            "sampler_ids": torch.from_numpy(sampler_ids),
            "sampler_log_probs": torch.from_numpy(sampler_log_probs),
            "tree_kv_index": torch.tensor(kv_index, dtype=torch.long),
            "tree_cu_seqlens_q": torch.tensor(offsets, dtype=torch.int32),
            "tree_cu_seqlens_k": torch.tensor(cu_seqlens_k, dtype=torch.int32),
            "tree_segment_parents": torch.tensor(parents, dtype=torch.int32),
            "tree_segment_depths": torch.tensor(depths, dtype=torch.int32),
            "tree_sizes": torch.tensor(
                [max(lengths), max(map(len, paths)), len(kv_index), sum(-(-length // 64) for length in lengths)]
                + [depths.count(depth) for depth in range(max(depths) + 1)]
            ),
            "token_index": torch.tensor(token_index, dtype=torch.long),
            "old_log_probs": torch.tensor(old_log_probs, dtype=torch.float32),
            "advantages": torch.tensor(advantages, dtype=torch.float32),
            "segment_id": torch.tensor(segment_id, dtype=torch.long),
        }


class TokenBudgetBatcher(torch.utils.data.IterableDataset):
    """Pristine unmodified baseline TokenBudgetBatcher."""

    def __init__(self, dataset: Any, num_processes: int, token_budget: int, metrics: dict):
        self.dataset = dataset
        self.num_processes = num_processes
        self.token_budget = token_budget
        self.metrics = metrics

    def __iter__(self):
        rows = [TreeRow() for _ in range(self.num_processes)]
        for sample in self.dataset:
            n = len(sample["input_ids"])
            if n > self.token_budget:
                logger.warning(
                    f"Dropping a rollout sample of {n} tokens that exceeds token_budget={self.token_budget}. "
                    "Raise token_budget to avoid dropping samples."
                )
                self.metrics["batch/dropped_oversize_count"].append(1.0)
                continue
            while True:
                placed_row = self._place(rows, sample)
                if placed_row is not None:
                    placed_row.add(sample)
                    break
                yield rows
                rows = [TreeRow() for _ in range(self.num_processes)]

    def _place(self, rows: list[TreeRow], sample: dict[str, Any]) -> TreeRow | None:
        def least_loaded(candidates: list[TreeRow]) -> TreeRow | None:
            return min(
                (row for row in candidates if row.fits(sample, self.token_budget)),
                key=lambda row: row.load,
                default=None,
            )

        home = [row for row in rows if sample["group_id"] in row.groups]
        placed = least_loaded(home)
        if placed is not None:
            return placed
        placed = least_loaded(rows)
        if placed is not None and home and all(row.samples for row in rows):
            if placed.load + placed.cost(sample) > max(row.load for row in rows):
                return None
        return placed


@dataclass
class DataCollatorForRollout(DataCollatorMixin):
    """Pristine unmodified baseline DataCollatorForRollout."""

    pad_token_id: int
    num_processes: int = 1
    return_tensors: str = "pt"
    groups_trained: set[int] = field(default_factory=set)
    metrics: dict[str, list] = field(default_factory=lambda: defaultdict(list))
    token_budget: int = 0

    def torch_call(self, examples: list[Any]) -> dict[str, Any]:
        (rows,) = examples
        packed = [row.pack() for row in rows]
        padding = {
            "input_ids": self.pad_token_id,
            "shift_labels": -100,
            "token_index": -1,
            "sampling_mask": -1,
            "sampler_ids": -1,
            "sampler_log_probs": -math.inf,
        }
        batch = {key: pad([p[key] for p in packed], padding_value=padding.get(key, 0)) for key in packed[0]}
        batch["attention_mask"] = pad([torch.ones_like(p["input_ids"]) for p in packed], padding_value=0)

        all_examples = [example for row in rows for example in row.samples]
        self.groups_trained.update(example["group_id"] for example in all_examples)

        n_trained_tokens = sum(p["token_index"].numel() for p in packed)
        n_forward_tokens = sum(p["input_ids"].numel() for p in packed)
        batch["global_n_tokens"] = torch.full((self.num_processes,), float(n_trained_tokens))
        batch["global_n_forward_tokens"] = torch.full((self.num_processes,), float(n_forward_tokens))
        batch["mean_seq_len"] = torch.full((self.num_processes,), n_forward_tokens / len(all_examples))

        self._log_metrics(rows=rows, all_examples=all_examples, padded=batch["attention_mask"])
        return batch

    def _log_metrics(self, rows: list[TreeRow], all_examples: list[dict[str, Any]], padded: torch.Tensor) -> None:
        forwarded = [len(example["input_ids"]) for example in all_examples]
        trained = [int(example["completion_mask"].sum()) for example in all_examples]
        self.metrics["sample/forwarded_tokens_mean"].append(sum(forwarded) / len(forwarded))
        self.metrics["sample/forwarded_tokens_max"].append(float(max(forwarded)))
        self.metrics["sample/trained_tokens_mean"].append(sum(trained) / len(trained))
        self.metrics["batch/masked_token_frac"].append((sum(forwarded) - sum(trained), sum(forwarded)))

        keys = dict.fromkeys(key for example in all_examples for key in example["metrics"])
        for key in keys:
            values = [example["metrics"][key] for example in all_examples if key in example["metrics"]]
            valid = [v for v in values if not math.isnan(v)]
            self.metrics[key].append(sum(valid) / len(valid) if valid else float("nan"))

        row_tokens = [len(row.tokens) for row in rows]
        loads = [row.load for row in rows]
        self.metrics["batch/samples_per_row"].append(len(all_examples) / len(rows))
        self.metrics["batch/row_tokens_mean"].append(sum(row_tokens) / len(row_tokens))
        self.metrics["batch/row_tokens_max"].append(float(max(row_tokens)))
        self.metrics["batch/row_imbalance"].append(max(loads) / (sum(loads) / len(loads)))
        self.metrics["batch/packing_ratio"].append((sum(forwarded), sum(row_tokens)))
        if self.token_budget:
            self.metrics["batch/row_fill_frac"].append((sum(row_tokens), self.token_budget * len(row_tokens)))
        self.metrics["batch/pad_frac"].append((padded.numel() - int(padded.sum()), padded.numel()))
