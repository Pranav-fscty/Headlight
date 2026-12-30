"""capture_residuals, checked against Hugging Face and TransformerLens."""

from unittest.mock import patch

import pytest
import torch
from torch import nn

from conftest import bridge_for
from headlight.interp.hooks import capture_residuals, capture_writes

ATOL = 1e-4


def hook_count(model: nn.Module) -> int:
    return sum(len(m._forward_hooks) + len(m._forward_pre_hooks) for m in model.modules())


def test_shape(tiny, tiny_ids, written):
    got = written(capture_residuals, tiny, tiny_ids)
    assert got.shape == (tiny.config.n_layer + 1, len(tiny_ids), tiny.config.n_embd)


def test_matches_transformerlens(tiny, tiny_ids, written):
    got = written(capture_residuals, tiny, tiny_ids)
    _, cache = bridge_for(tiny).run_with_cache(tiny_ids[None])
    n = tiny.config.n_layer
    want = [cache["blocks.0.hook_resid_pre"][0]]
    want += [cache[f"blocks.{i}.hook_resid_post"][0] for i in range(n)]
    torch.testing.assert_close(got, torch.stack(want), atol=ATOL, rtol=0)


def test_matches_hugging_face(tiny, tiny_ids, written):
    got = written(capture_residuals, tiny, tiny_ids)
    with torch.inference_mode():
        want = tiny(tiny_ids[None], output_hidden_states=True).hidden_states
    # Hugging Face applies the final layer norm to its last hidden state, and only to that one.
    torch.testing.assert_close(got[:-1], torch.cat(want[:-1]), atol=ATOL, rtol=0)
    normed = tiny.transformer.ln_f(got[-1])
    torch.testing.assert_close(normed, want[-1][0], atol=ATOL, rtol=0)


def test_mlp_share_matches_transformerlens(tiny, tiny_ids):
    got = capture_writes(tiny, tiny_ids)
    _, cache = bridge_for(tiny).run_with_cache(tiny_ids[None])
    for i, share in enumerate(got.mlp_share):
        mlp = cache[f"blocks.{i}.hook_mlp_out"][0].norm(dim=-1)
        heads = cache[f"blocks.{i}.hook_attn_out"][0].norm(dim=-1)
        torch.testing.assert_close(share, mlp / (mlp + heads), atol=ATOL, rtol=0)


def test_leaves_no_hooks_behind(tiny, tiny_ids, written):
    before = hook_count(tiny)
    written(capture_residuals, tiny, tiny_ids)
    assert hook_count(tiny) == before


def test_removes_hooks_when_the_forward_pass_fails(tiny, tiny_ids, written):
    written(capture_residuals, tiny, tiny_ids)
    before = hook_count(tiny)
    broken = patch.object(tiny.transformer.h[1].mlp, "forward", side_effect=RuntimeError("boom"))
    with broken, pytest.raises(RuntimeError, match="boom"):
        capture_residuals(tiny, tiny_ids)
    assert hook_count(tiny) == before


@pytest.mark.weights
def test_matches_hugging_face_on_real_gpt2(gpt2, written):
    ids = gpt2.tokenizer("The Eiffel Tower is in", return_tensors="pt").input_ids[0]
    ids = ids.to(gpt2.model.device)
    got = written(capture_residuals, gpt2.model, ids)
    with torch.inference_mode():
        want = gpt2.model(ids[None], output_hidden_states=True).hidden_states
    # Real GPT-2 has activations in the thousands, so compare relative to their size.
    torch.testing.assert_close(got[:-1], torch.cat(want[:-1]), atol=1e-3, rtol=1e-4)
