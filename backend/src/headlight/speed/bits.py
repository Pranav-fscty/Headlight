"""Trick 3: store every weight in fewer bits (quantization).

A weight normally takes 32 bits. With 4 bits there are only 15 values left to choose from, so every
weight moves to the nearest one. The model gets smaller, quicker to read from memory, and a little
wrong. This is the simplest version. Real formats such as GGUF, GPTQ and AWQ round more cleverly and
lose less at the same size.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from transformers import PreTrainedModel
from transformers.pytorch_utils import Conv1D

from headlight.interp.arch import arch_of


def weights_of(model: PreTrainedModel) -> list[tuple[nn.Parameter, int]]:
    """The big matrices inside the layers, and the axis along which each one reads its input.

    Word vectors and norms stay as they are.
    """
    return [
        # GPT-2 stores its weights the other way round from everyone else.
        (part.get_parameter("weight"), 0 if isinstance(part, Conv1D) else 1)
        for layer in arch_of(model).layers
        for part in layer.block.modules()
        if isinstance(part, (nn.Linear, Conv1D))
    ]


def round_to(weight: torch.Tensor, bits: int, axis: int) -> torch.Tensor:
    """Every output gets its own ruler, with its largest weight at the end of it."""
    most = 2 ** (bits - 1) - 1  # 127 for 8 bits, 7 for 4 bits, on both sides of zero
    step = weight.abs().amax(axis, keepdim=True) / most
    step = step.where(step > 0, 1.0)
    return (weight / step).round() * step


def size_in_bytes(model: PreTrainedModel, bits: int) -> int:
    """The weights at this size, plus one 32-bit step for every output."""
    total = 0
    for weight, axis in weights_of(model):
        total += weight.numel() * bits // 8
        if bits < 32:
            total += weight.shape[1 - axis] * 4
    return total


@contextmanager
def rounded(model: PreTrainedModel, bits: int) -> Iterator[None]:
    """While this is open, the model runs on rounded weights. Afterwards it is exactly as before."""
    weights = weights_of(model)
    # On a GPU, the originals wait in normal memory, because the GPU may have no room for both.
    originals = [weight.detach().to("cpu", copy=True) for weight, _ in weights]
    try:
        with torch.no_grad():
            for weight, axis in weights:
                weight.copy_(round_to(weight, bits, axis))
        yield
    finally:
        with torch.no_grad():
            for (weight, _), original in zip(weights, originals, strict=True):
                weight.copy_(original)
