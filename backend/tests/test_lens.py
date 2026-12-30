"""top_k and logit_lens, checked against a plain forward pass and TransformerLens."""

import pytest
import torch

from conftest import bridge_for
from headlight.interp.hooks import capture_residuals
from headlight.interp.lens import logit_lens, top_k

IOI = "When Mary and John went to the store, John gave a drink to"


def plain_logits(model, ids: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        return model(ids[None]).logits[0]


def test_top_k_matches_a_plain_forward_pass(tiny, tiny_ids, written):
    ids, probs = written(top_k, tiny, tiny_ids, 5)
    want = plain_logits(tiny, tiny_ids).softmax(-1).topk(5)
    assert ids.shape == probs.shape == (len(tiny_ids), 5)
    assert torch.equal(ids, want.indices)
    torch.testing.assert_close(probs, want.values, atol=1e-5, rtol=0)


def test_top_k_probabilities_are_over_the_whole_vocabulary(tiny, tiny_ids, written):
    _, probs = written(top_k, tiny, tiny_ids, tiny.config.vocab_size)
    torch.testing.assert_close(probs.sum(-1), torch.ones_like(probs[:, 0]), atol=1e-4, rtol=0)
    # The softmax must run before the cut. Otherwise the top 2 would add up to 1.
    _, two = written(top_k, tiny, tiny_ids, 2)
    torch.testing.assert_close(two, probs[:, :2], atol=1e-5, rtol=0)


def test_logit_lens_last_layer_is_the_models_own_answer(tiny, tiny_ids, written):
    lens = written(logit_lens, tiny, written(capture_residuals, tiny, tiny_ids))
    assert lens.shape == (tiny.config.n_layer + 1, len(tiny_ids), tiny.config.vocab_size)
    torch.testing.assert_close(lens[-1], plain_logits(tiny, tiny_ids), atol=1e-3, rtol=0)


def test_logit_lens_matches_transformerlens_at_every_layer(tiny, tiny_ids, written):
    lens = written(logit_lens, tiny, written(capture_residuals, tiny, tiny_ids))
    bridge = bridge_for(tiny)
    bridge.enable_compatibility_mode(disable_warnings=True)
    _, cache = bridge.run_with_cache(tiny_ids[None])
    resid = cache.accumulated_resid(layer=-1, incl_mid=False, apply_ln=True)
    assert isinstance(resid, torch.Tensor)
    want = resid[:, 0] @ bridge.W_U + bridge.b_U
    # Compatibility mode shifts all logits at a position by one constant, which softmax ignores.
    # So compare probabilities, not raw logits.
    torch.testing.assert_close(lens.softmax(-1), want.softmax(-1), atol=1e-4, rtol=0)


@pytest.mark.weights
def test_gpt2_says_mary(gpt2, written):
    ids = gpt2.tokenizer(IOI, return_tensors="pt").input_ids[0].to(gpt2.model.device)
    best, _ = written(top_k, gpt2.model, ids, 1)
    assert gpt2.tokenizer.decode(best[-1]) == " Mary"
