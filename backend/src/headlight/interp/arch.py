"""Where the parts sit in each family of models.

Hugging Face gives every family its own names, but nearly all of them are built from the same parts.
Three layouts cover GPT-2, Pythia, and everything shaped like Llama (Qwen, Mistral, SmolLM, ...).
"""

from collections.abc import Callable
from typing import Any, NamedTuple

import torch
from torch import nn
from transformers import PreTrainedModel


class Unsupported(ValueError):
    """The model is not built from parts this app can read. The message is shown to the user."""


class Layer(NamedTuple):
    block: nn.Module
    attn: nn.Module
    mix: nn.Module
    """Its input is the output of all heads side by side. It mixes them into the stream."""
    source: nn.Module
    """The module that computes the values, the vectors a head can copy."""


class Arch(NamedTuple):
    layers: list[Layer]
    norm: nn.Module
    unembed: nn.Module
    n_heads: int
    values: Callable[[torch.Tensor], torch.Tensor]
    """Turns the output of `source` into one value per word and head: [seq, head, d_head]"""


def out_weights(layer: Layer, n_heads: int) -> torch.Tensor:
    """How each head writes to the stream. [head, d_head, d_model]"""
    weight = layer.mix.get_parameter("weight")
    # GPT-2 stores its weights the other way round from everyone else.
    weight = weight.T if isinstance(layer.mix, nn.Linear) else weight
    return weight.unflatten(0, (n_heads, -1))


def arch_of(model: PreTrainedModel) -> Arch:
    try:
        return _find(model)
    except (AttributeError, IndexError) as error:
        raise Unsupported(
            f"its type, {model.config.model_type!r}, has a structure Headlight does not know. It "
            "reads GPT-2, Pythia, and models built like Llama, such as Qwen2.5 and SmolLM2."
        ) from error


def _find(model: Any) -> Arch:
    n_heads: int = model.config.num_attention_heads
    if hasattr(model, "transformer"):
        layers = [Layer(b, b.attn, b.attn.c_proj, b.attn.c_attn) for b in model.transformer.h]
        width: int = model.config.hidden_size

        def values(out: torch.Tensor) -> torch.Tensor:
            # Query, key and value side by side.
            return out[:, 2 * width :].unflatten(-1, (n_heads, -1))

        return Arch(layers, model.transformer.ln_f, model.lm_head, n_heads, values)

    if hasattr(model, "gpt_neox"):
        layers = [
            Layer(b, b.attention, b.attention.dense, b.attention.query_key_value)
            for b in model.gpt_neox.layers
        ]

        def values(out: torch.Tensor) -> torch.Tensor:
            # Head by head, each with its own query, key and value.
            return out.unflatten(-1, (n_heads, -1)).chunk(3, dim=-1)[2]

        return Arch(
            layers, model.gpt_neox.final_layer_norm, model.get_output_embeddings(), n_heads, values
        )

    layers = [
        Layer(b, b.self_attn, b.self_attn.o_proj, b.self_attn.v_proj) for b in model.model.layers
    ]
    d_head: int = model.model.layers[0].self_attn.o_proj.in_features // n_heads

    def values(out: torch.Tensor) -> torch.Tensor:
        # Several heads can share one value. Repeat it, so that every head has its own.
        shared = out.unflatten(-1, (-1, d_head))
        return shared.repeat_interleave(n_heads // shared.shape[1], dim=1)

    return Arch(layers, model.model.norm, model.lm_head, n_heads, values)
