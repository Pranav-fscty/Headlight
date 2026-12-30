"""The hooks on other kinds of models. Tiny random ones, so nothing is downloaded.

Each number has a second source here: Hugging Face's own outputs, or the weights themselves.
"""

from typing import Any

import pytest
import torch
from transformers import (
    AutoModelForCausalLM,
    GPTNeoXConfig,
    GraniteConfig,
    LlamaConfig,
    MistralConfig,
    PreTrainedModel,
    Qwen2Config,
    Qwen3Config,
    T5Config,
    T5ForConditionalGeneration,
)

from headlight.interp.ablation import Cut, answer_without, head_outputs, mean_outputs, spread
from headlight.interp.arch import Unsupported, arch_of
from headlight.interp.check import check, head_error, model_error
from headlight.interp.hooks import capture_attention, capture_residuals, capture_writes
from headlight.interp.lens import logit_lens
from test_hooks import hook_count

SIZE: dict[str, Any] = {
    "vocab_size": 97,
    "hidden_size": 24,
    "intermediate_size": 48,
    "num_hidden_layers": 3,
    "num_attention_heads": 4,
    "max_position_embeddings": 32,
    "pad_token_id": 0,
    "bos_token_id": 1,
    "eos_token_id": 2,
}
SHARED: dict[str, Any] = {**SIZE, "num_key_value_heads": 2}
FAMILIES = {
    "llama": LlamaConfig(**SHARED, attention_bias=True),
    "mistral": MistralConfig(**SHARED),
    "qwen2": Qwen2Config(**SHARED),
    # Heads that are wider than hidden_size / heads.
    "qwen3": Qwen3Config(**SHARED, head_dim=8),
    "gpt_neox": GPTNeoXConfig(**SIZE),
}


def build(config) -> PreTrainedModel:
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(config, attn_implementation="eager").eval()
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(3.0)
    return model


@pytest.fixture(params=FAMILIES)
def other(request) -> PreTrainedModel:
    return build(FAMILIES[request.param])


@pytest.fixture
def ids() -> torch.Tensor:
    return torch.tensor([5, 17, 17, 80, 3, 42, 5, 17])


def test_residuals_and_attention_match_hugging_face(other, ids):
    with torch.inference_mode():
        want = other(ids[None], output_hidden_states=True, output_attentions=True)
    before = hook_count(other)  # Hugging Face leaves some of its own.
    got = capture_residuals(other, ids)
    torch.testing.assert_close(got[:-1], torch.cat(want.hidden_states[:-1]), atol=1e-4, rtol=0)
    pattern = capture_attention(other, ids).pattern
    torch.testing.assert_close(pattern, torch.cat(want.attentions), atol=1e-5, rtol=0)
    lens = logit_lens(other, got)[-1]
    torch.testing.assert_close(lens, want.logits[0], atol=1e-3, rtol=0)
    assert hook_count(other) == before


def test_mlp_share_matches_the_mlp_itself(other, ids):
    wrote = []
    layers = arch_of(other).layers
    parts = [part for layer in layers for part in (layer.attn, layer.block.get_submodule("mlp"))]
    handles = [
        part.register_forward_hook(
            lambda _, __, out: wrote.append((out[0] if isinstance(out, tuple) else out)[0])
        )
        for part in parts
    ]
    before = hook_count(other)
    got = capture_writes(other, ids)
    assert hook_count(other) == before
    for handle in handles:
        handle.remove()
    size = torch.stack(wrote).norm(dim=-1).unflatten(0, (len(layers), 2))
    want = size[:, 1] / size.sum(1)
    torch.testing.assert_close(got.mlp_share, want, atol=1e-4, rtol=0)
    torch.testing.assert_close(got.stream, capture_residuals(other, ids), atol=0, rtol=0)


def test_the_parts_add_up(other, ids):
    assert model_error(other, ids) < 1e-4
    assert head_error(other, ids) < 1e-4


def test_a_head_off_equals_a_head_without_weights(other, ids):
    """Zero output from a head is the same as zero weights on what it writes."""
    d_head = head_outputs(other, ids).shape[-1]
    nothing = torch.zeros(3, len(ids), 4, d_head)
    got = answer_without(other, ids, [[Cut(1, 2)]], nothing, answer=3)
    with torch.no_grad():
        arch_of(other).layers[1].mix.get_parameter("weight")[:, 2 * d_head : 3 * d_head] = 0
        want = other(ids[None]).logits[0, -1].softmax(-1)[3]
    torch.testing.assert_close(got[0], want, atol=1e-5, rtol=0)


def test_means_have_the_right_shape(other, ids):
    means = mean_outputs(other, [ids, ids[:3]])
    assert spread(means, 8).shape == head_outputs(other, ids).shape


def test_a_model_that_does_something_extra_is_refused(ids):
    """Granite looks like Llama but rescales its logits, so the plain logit lens would be wrong."""
    granite = build(GraniteConfig(**SHARED, logits_scaling=8.0))
    with pytest.raises(Unsupported, match="own answer"):
        check(granite, ids)


def test_an_unknown_structure_is_refused():
    t5 = T5ForConditionalGeneration(T5Config(vocab_size=97, d_model=8, num_layers=1, num_heads=2))
    with pytest.raises(Unsupported, match="t5"):
        arch_of(t5)
