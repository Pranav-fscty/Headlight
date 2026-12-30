"""A self-test that every model has to pass before the app shows any of its numbers.

A new model can have a familiar shape and still do something extra, such as rescaling its logits.
Then the charts would look fine and be wrong. So take the model apart, put it together again, and
compare.
"""

import torch
from transformers import PreTrainedModel

from headlight.interp.arch import Unsupported, arch_of, out_weights
from headlight.interp.hooks import capture_attention, capture_residuals, removing
from headlight.interp.lens import logit_lens

TOLERANCE = 0.01


def check(model: PreTrainedModel, input_ids: torch.Tensor) -> None:
    """Raises `Unsupported` if the parts do not add up to the model. input_ids has shape [seq]."""
    if model_error(model, input_ids) > TOLERANCE:
        raise Unsupported("the layer-by-layer reading does not end in the model's own answer.")
    if head_error(model, input_ids) > TOLERANCE:
        raise Unsupported("its attention heads do not add up to what the layer writes.")


def model_error(model: PreTrainedModel, input_ids: torch.Tensor) -> float:
    """Largest gap in probability between the last step of the logit lens and the real output."""
    with torch.inference_mode():
        real = model(input_ids[None]).logits[0].float().softmax(-1)
    last = logit_lens(model, capture_residuals(model, input_ids)[-1:])[0].float().softmax(-1)
    return (last - real).abs().max().item()


def head_error(model: PreTrainedModel, input_ids: torch.Tensor) -> float:
    """Rebuild each layer's attention output from patterns, values and weights. Relative error."""
    arch = arch_of(model)
    sources: list[torch.Tensor] = []
    written: list[torch.Tensor] = []
    handles = []
    for layer in arch.layers:
        handles.append(layer.source.register_forward_hook(lambda _, __, o: sources.append(o[0])))
        handles.append(layer.mix.register_forward_hook(lambda _, __, o: written.append(o[0])))
    with removing(handles):
        patterns = capture_attention(model, input_ids).pattern

    worst = 0.0
    with torch.inference_mode():
        for layer, pattern, source, real in zip(
            arch.layers, patterns, sources, written, strict=True
        ):
            out = out_weights(layer, arch.n_heads)
            rebuilt = torch.einsum("hts,shd,hdm->tm", pattern, arch.values(source), out)
            bias = getattr(layer.mix, "bias", None)
            if bias is not None:
                rebuilt = rebuilt + bias
            worst = max(worst, ((rebuilt - real).norm() / real.norm()).item())
    return worst
