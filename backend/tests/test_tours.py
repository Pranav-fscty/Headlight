"""Every tour must be well formed, and GPT-2 must really give the answer the tour claims."""

import json
from pathlib import Path

import pytest
import torch

TOURS = [
    json.loads(p.read_text()) for p in sorted((Path(__file__).parents[2] / "tours").glob("*.json"))
]


@pytest.mark.parametrize("tour", TOURS, ids=lambda t: t["id"])
def test_heads_exist_and_belong_to_one_group(tour):
    heads = [h for group in tour["groups"] for h in group["heads"]]
    assert len(heads) == len(set(heads))
    for head in heads:
        layer, index = map(int, head.split("."))
        assert 0 <= layer < 12 and 0 <= index < 12
    assert not heads or tour["source"], "named heads need a published source"


@pytest.mark.weights
@pytest.mark.parametrize("tour", TOURS, ids=lambda t: t["id"])
def test_gpt2_gives_the_answer(tour, gpt2):
    for word in (tour["answer"], tour["rival"]):
        assert len(gpt2.tokenizer(word).input_ids) == 1, f"{word!r} is more than one token"
    ids = gpt2.tokenizer(tour["prompt"], return_tensors="pt").input_ids.to(gpt2.model.device)
    with torch.inference_mode():
        best = gpt2.model(ids).logits[0, -1].argmax()
    assert gpt2.tokenizer.decode(best) == tour["answer"]
