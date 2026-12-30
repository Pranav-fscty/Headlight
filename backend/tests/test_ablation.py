"""Switching heads off, checked against TransformerLens and against the published result."""

import random

import pytest
import torch

from conftest import bridge_for
from headlight.interp.ablation import (
    Cut,
    answer_without,
    head_outputs,
    heads_off,
    mean_outputs,
    spread,
)
from test_hooks import hook_count

CUTS = [Cut(0, 1), Cut(1, 3), Cut(2, 0, position=4)]


@pytest.fixture
def replacement(tiny):
    others = [torch.tensor(s, device=tiny.device) for s in ([9, 8, 7, 6], [1, 2, 3], [50, 60])]
    return spread(mean_outputs(tiny, others), 8)


def test_head_outputs_match_transformerlens(tiny, tiny_ids):
    _, cache = bridge_for(tiny).run_with_cache(tiny_ids[None])
    want = torch.stack([cache[f"blocks.{i}.attn.hook_z"][0] for i in range(3)])
    torch.testing.assert_close(head_outputs(tiny, tiny_ids), want, atol=1e-4, rtol=0)


def test_means_keep_the_first_word_apart(tiny):
    a, b = (torch.tensor(s, device=tiny.device) for s in ([9, 8, 7, 6], [1, 2]))
    za, zb = head_outputs(tiny, a), head_outputs(tiny, b)
    got = mean_outputs(tiny, [a, b])
    torch.testing.assert_close(got[:, 0], (za[:, 0] + zb[:, 0]) / 2)
    # Every later word counts once, so the longer sentence weighs more.
    want = (za[:, 1] + za[:, 2] + za[:, 3] + zb[:, 1]) / 4
    torch.testing.assert_close(got[:, 1], want, atol=1e-5, rtol=1e-5)


def test_heads_off_matches_transformerlens(tiny, tiny_ids, replacement):
    with heads_off(tiny, [CUTS], replacement), torch.inference_mode():
        got = tiny(tiny_ids[None]).logits[0].softmax(-1)

    def hook_for(cut):
        def hook(z, hook):
            z = z.clone()
            where = slice(None) if cut.position is None else cut.position
            z[0, where, cut.head] = replacement[cut.layer, where, cut.head]
            return z

        return hook

    want = bridge_for(tiny).run_with_hooks(
        tiny_ids[None],
        fwd_hooks=[(f"blocks.{c.layer}.attn.hook_z", hook_for(c)) for c in CUTS],
    )
    torch.testing.assert_close(got, want[0].softmax(-1), atol=1e-4, rtol=0)


def test_a_batch_equals_one_run_at_a_time(tiny, tiny_ids, replacement):
    rows = [[], *([c] for c in CUTS), CUTS]
    together = answer_without(tiny, tiny_ids, rows, replacement, answer=3)
    alone = [answer_without(tiny, tiny_ids, [r], replacement, answer=3) for r in rows]
    torch.testing.assert_close(together, torch.cat(alone), atol=1e-5, rtol=0)
    with torch.inference_mode():
        plain = tiny(tiny_ids[None]).logits[0, -1].softmax(-1)[3]
    torch.testing.assert_close(together[0], plain, atol=1e-5, rtol=0)


def test_leaves_no_hooks_behind(tiny, tiny_ids, replacement):
    before = hook_count(tiny)
    with pytest.raises(RuntimeError), heads_off(tiny, [CUTS], replacement):
        assert hook_count(tiny) > before
        raise RuntimeError
    assert hook_count(tiny) == before


NAMES = [
    "Mary",
    "John",
    "Tom",
    "James",
    "Dan",
    "Martin",
    "Amy",
    "Scott",
    "Mark",
    "Laura",
    "Kate",
    "Paul",
    "Sarah",
    "Peter",
    "Lisa",
    "Kevin",
]
TEMPLATES = [
    "When {} and {} went to the store, {} gave a drink to",
    "When {} and {} went to the park, {} gave a book to",
    "Then, {} and {} went to the school, {} gave a ring to",
    "Then, {} and {} had a long argument, and {} said to",
    "After {} and {} went to the store, {} gave a kiss to",
    "Then, {} and {} were working at the office, {} gave a snack to",
]
MOVERS = [Cut(9, 6), Cut(9, 9), Cut(10, 0)]
BACKUPS = [
    *(Cut(9, 0), Cut(9, 7), Cut(10, 1), Cut(10, 2)),
    *(Cut(10, 6), Cut(10, 10), Cut(11, 2), Cut(11, 9)),
]


@pytest.mark.weights
def test_reproduces_the_name_mover_result(gpt2):
    """Wang et al. 2022: without the name movers the logit difference falls by only about 5%.

    Their method: 'off' is the average, word by word, over sentences with three different names.
    The result is an average over several templates and both name orders. A single template is not
    enough: "When A and B went to the store" alone gives anything from -9% to +16%.
    """
    model, tokenizer = gpt2
    rng = random.Random(0)
    cases = {"on": [], "movers off": MOVERS, "both off": [*MOVERS, *BACKUPS]}
    total = dict.fromkeys(cases, 0.0)

    def token(name: str) -> int:
        (found,) = tokenizer(" " + name).input_ids
        return found

    for template in TEMPLATES:

        def ids(*who: str, template: str = template) -> torch.Tensor:
            text = template.format(*who)
            return tokenizer(text, return_tensors="pt").input_ids.to(model.device)

        others = [ids(*rng.sample(NAMES, 3))[0] for _ in range(30)]
        average = torch.stack([head_outputs(model, o) for o in others]).mean(0)
        pairs = [rng.sample(NAMES, 2) for _ in range(20)]
        # Half the prompts name the receiver first, half name the giver first.
        prompts = torch.cat(
            [ids(io, s, s) if i % 2 else ids(s, io, s) for i, (io, s) in enumerate(pairs)]
        )
        right, wrong = ([token(p[i]) for p in pairs] for i in (0, 1))
        rows = range(len(pairs))
        for name, heads in cases.items():
            with heads_off(model, [heads] * len(pairs), average), torch.inference_mode():
                logits = model(prompts, logits_to_keep=1).logits[:, -1]
            total[name] += (logits[rows, right] - logits[rows, wrong]).sum().item()

    assert abs(total["movers off"] / total["on"] - 1) < 0.12
    assert total["both off"] / total["on"] - 1 < -0.35
    print({name: value / 120 for name, value in total.items()})
