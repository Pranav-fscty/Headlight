"""Switching attention heads off and measuring what changes.

"Off" means mean ablation: the head's output is replaced by its average over the sentences in
reference.txt. The head then says what it says on a typical sentence, and nothing about this one.
Replacing it with zeros would be simpler, but zero is a value the later layers never see.
"""

from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import torch
from transformers import PreTrainedModel

from headlight.interp.arch import arch_of
from headlight.interp.hooks import forward, removing


class Cut(NamedTuple):
    """One head to switch off."""

    layer: int
    head: int
    position: int | None = None
    """Only at this word. None means everywhere."""


def head_outputs(model: PreTrainedModel, input_ids: torch.Tensor) -> torch.Tensor:
    """What every head produces, before the heads are mixed. [layer, seq, head, d_head]"""
    arch = arch_of(model)
    seen: list[torch.Tensor] = []
    handles = [
        layer.mix.register_forward_pre_hook(lambda _, args: seen.append(args[0]))
        for layer in arch.layers
    ]
    with removing(handles):
        forward(model, input_ids[None])
    return torch.cat(seen).unflatten(-1, (arch.n_heads, -1))


def mean_outputs(model: PreTrainedModel, sentences: Sequence[torch.Tensor]) -> torch.Tensor:
    """Average head output over many sentences. [layer, 2, head, d_head]

    Index 0 is the average at the first word, index 1 the average over all the other words. They are
    kept apart because models treat the first word very differently from the rest.
    """
    runs = [head_outputs(model, ids) for ids in sentences]
    first = torch.stack([r[:, 0] for r in runs]).mean(0)
    rest = torch.cat([r[:, 1:] for r in runs], dim=1).mean(1)
    return torch.stack([first, rest], dim=1)


def spread(means: torch.Tensor, seq: int) -> torch.Tensor:
    """Turn `mean_outputs` into one value for each word. [layer, seq, head, d_head]"""
    return torch.cat([means[:, :1], means[:, 1:].expand(-1, seq - 1, -1, -1)], dim=1)


@contextmanager
def heads_off(
    model: PreTrainedModel, rows: Sequence[Sequence[Cut]], replacement: torch.Tensor
) -> Iterator[None]:
    """While this is open, every forward pass runs with heads switched off.

    Args:
        rows: what to cut in each row of the batch, so one pass can try many cuts.
        replacement: what the heads output instead, shape [layer, seq, head, d_head].
    """

    arch = arch_of(model)

    def edit(layer: int, cuts: list[tuple[int, Cut]]):
        def hook(_, args: tuple[torch.Tensor]) -> tuple[torch.Tensor]:
            out = args[0].clone().unflatten(-1, (arch.n_heads, -1))
            for row, cut in cuts:
                where = slice(None) if cut.position is None else cut.position
                out[row, where, cut.head] = replacement[layer, where, cut.head]
            return (out.flatten(-2),)

        return hook

    handles = []
    for layer, parts in enumerate(arch.layers):
        cuts = [(row, cut) for row, all_ in enumerate(rows) for cut in all_ if cut.layer == layer]
        if cuts:
            handles.append(parts.mix.register_forward_pre_hook(edit(layer, cuts)))
    with removing(handles):
        yield


def answer_without(
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    rows: Sequence[Sequence[Cut]],
    replacement: torch.Tensor,
    answer: int,
    batch: int = 48,
) -> torch.Tensor:
    """Probability of `answer` as the next word, once for every row of cuts. [rows]"""
    found = []
    for start in range(0, len(rows), batch):
        part = rows[start : start + batch]
        with heads_off(model, part, replacement):
            logits = forward(model, input_ids.expand(len(part), -1))
        found.append(logits.softmax(-1)[:, answer])
    return torch.cat(found)
