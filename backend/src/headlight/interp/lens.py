"""Turning the residual stream into words."""

from typing import NamedTuple

import torch
from transformers import PreTrainedModel

from headlight.interp.arch import arch_of


class TopK(NamedTuple):
    ids: torch.Tensor  # [seq, k], most likely first
    probs: torch.Tensor  # [seq, k]


def top_k(model: PreTrainedModel, input_ids: torch.Tensor, k: int) -> TopK:
    """The k most likely next tokens at every position, with their probabilities.

    Args:
        input_ids: token ids, shape [seq].
    """
    with torch.inference_mode():
        # Softmax first, over the whole vocabulary. Cutting first would inflate every number.
        best = model(input_ids[None]).logits[0].softmax(-1).topk(k)
    return TopK(best.indices, best.values)


def logit_lens(model: PreTrainedModel, residuals: torch.Tensor) -> torch.Tensor:
    """Decode every layer as if the model stopped there.

    Args:
        residuals: the output of `capture_residuals`, shape [n_layers + 1, seq, d_model].

    Returns:
        Logits, shape [n_layers + 1, seq, vocab]. The last layer equals the model's own logits.
    """
    with torch.inference_mode():
        # The unembedding only makes sense on a normalised stream, which is what the model feeds it.
        arch = arch_of(model)
        return arch.unembed(arch.norm(residuals))
