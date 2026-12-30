"""capture_attention, checked against Hugging Face and TransformerLens."""

import torch

from conftest import bridge_for
from headlight.interp.hooks import capture_attention


def test_pattern_matches_hugging_face(tiny, tiny_ids):
    with torch.inference_mode():
        want = tiny(tiny_ids[None], output_attentions=True).attentions
    got = capture_attention(tiny, tiny_ids).pattern
    torch.testing.assert_close(got, torch.cat(want), atol=1e-5, rtol=0)


def test_carried_matches_transformerlens(tiny, tiny_ids):
    bridge = bridge_for(tiny)
    _, cache = bridge.run_with_cache(tiny_ids[None])
    got = capture_attention(tiny, tiny_ids).carried
    for layer in range(tiny.config.n_layer):
        value = cache[f"blocks.{layer}.attn.hook_v"][0]  # [from, head, d_head]
        out = bridge.W_O[layer]  # [head, d_head, d_model]
        length = torch.stack([(value[:, h] @ out[h]).norm(dim=-1) for h in range(out.shape[0])])
        moved = cache[f"blocks.{layer}.attn.hook_pattern"][0] * length[:, None, :]
        want = moved / moved.sum(-1, keepdim=True)
        torch.testing.assert_close(got[layer], want, atol=1e-4, rtol=0)


def test_no_head_looks_ahead(tiny, tiny_ids):
    for grid in capture_attention(tiny, tiny_ids):
        assert grid.triu(1).abs().max() == 0
        torch.testing.assert_close(grid.sum(-1), torch.ones_like(grid[..., 0]), atol=1e-5, rtol=0)
