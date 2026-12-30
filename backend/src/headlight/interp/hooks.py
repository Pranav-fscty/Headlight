"""Reading activations out of a language model with plain PyTorch forward hooks."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple

import torch
from torch.utils.hooks import RemovableHandle
from transformers import PreTrainedModel

from headlight.interp.arch import arch_of, out_weights


@contextmanager
def removing(handles: list[RemovableHandle]) -> Iterator[None]:
    """Take the hooks out again, also when the forward pass raises."""
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def forward(model: PreTrainedModel, input_ids: torch.Tensor) -> torch.Tensor:
    """Run a batch and return the logits for the next word only. [batch, vocab]"""
    with torch.inference_mode():
        return model(input_ids, logits_to_keep=1, use_cache=False).logits[:, -1]


def capture_residuals(model: PreTrainedModel, input_ids: torch.Tensor) -> torch.Tensor:
    """Record the residual stream before the first layer and after every layer.

    Args:
        model: a language model, in eval mode.
        input_ids: token ids, shape [seq].

    Returns:
        Shape [n_layers + 1, seq, d_model]. Index 0 is what enters the first layer.
        Index i is the stream after layer i - 1. Nothing has the final layer norm applied.

    The hooks must be gone when this returns, even if the forward pass raises.
    """
    stream: list[torch.Tensor] = []

    def keep(_, __, out) -> None:
        stream.append(out[0] if isinstance(out, tuple) else out)

    layers = [layer.block for layer in arch_of(model).layers]
    handles = [layers[0].register_forward_pre_hook(lambda _, args: stream.append(args[0]))]
    handles += [block.register_forward_hook(keep) for block in layers]
    with removing(handles):
        forward(model, input_ids[None])
    return torch.cat(stream)


class Writes(NamedTuple):
    stream: torch.Tensor
    """The output of `capture_residuals`."""
    mlp_share: torch.Tensor
    """[layer, seq]. How much of what a layer adds comes from its MLP. The heads add the rest."""


def capture_writes(model: PreTrainedModel, input_ids: torch.Tensor) -> Writes:
    """Record the stream, and split what every layer adds to it into its two parts.

    A layer adds the output of its heads and the output of its MLP. The share compares the lengths
    of those two vectors. It says who writes more, not who is right.
    """
    heads: list[torch.Tensor] = []
    handles = [
        layer.mix.register_forward_hook(lambda _, __, out: heads.append(out[0]))
        for layer in arch_of(model).layers
    ]
    with removing(handles):
        stream = capture_residuals(model, input_ids)
    from_heads = torch.stack(heads)
    from_mlp = (stream.diff(dim=0) - from_heads).norm(dim=-1)
    return Writes(stream, from_mlp / (from_mlp + from_heads.norm(dim=-1)))


class Attention(NamedTuple):
    pattern: torch.Tensor
    """[layer, head, to, from]. Every row adds up to 1."""
    carried: torch.Tensor
    """[layer, head, to, from]. How much of what the head writes at `to` came from `from`."""


def capture_attention(model: PreTrainedModel, input_ids: torch.Tensor) -> Attention:
    """Record where every head looks, and how much it actually moves from there.

    The two differ. A head with nothing to do often puts most of its attention on the first word,
    but copies almost nothing from it. `carried` therefore weights each attention value by the
    length of the vector being copied (Kobayashi et al. 2020), then scales each row to 1.
    """
    arch = arch_of(model)
    patterns: list[torch.Tensor] = []
    sources: list[torch.Tensor] = []
    handles: list[RemovableHandle] = []
    for layer in arch.layers:
        handles.append(layer.attn.register_forward_hook(lambda _, __, o: patterns.append(o[1][0])))
        handles.append(layer.source.register_forward_hook(lambda _, __, o: sources.append(o[0])))
    with removing(handles):
        forward(model, input_ids[None])

    carried = []
    with torch.inference_mode():
        for layer, pattern, source in zip(arch.layers, patterns, sources, strict=True):
            out = out_weights(layer, arch.n_heads)
            length = torch.einsum("shd,hdm->hsm", arch.values(source), out).norm(dim=-1)
            moved = pattern * length[:, None, :]
            carried.append(moved / moved.sum(-1, keepdim=True))
    return Attention(torch.stack(patterns), torch.stack(carried))
