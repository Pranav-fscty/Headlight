"""The speed lab. Every trick has a second way to get the same text or the same weights."""

import copy

import pytest
import torch
from fastapi.testclient import TestClient
from transformers import LlamaConfig

from conftest import bring_on
from headlight.main import app
from headlight.settings import settings
from headlight.speed.bits import round_to, rounded, size_in_bytes, weights_of
from headlight.speed.cache import write
from headlight.speed.draft import write_with_draft
from headlight.stage import stage
from test_families import FAMILIES, SHARED, build, other  # noqa: F401, a fixture
from test_models import save

client = TestClient(app)
START = [5, 17, 80, 3]
TEXT = "w5 w17 w80 w3"


def by_hugging_face(model, length: int, end: int | None) -> list[int]:
    block = [[end]] if end is not None else None
    ids = torch.tensor([START], device=model.device)
    out = model.generate(
        ids,
        attention_mask=torch.ones_like(ids),
        max_new_tokens=length,
        min_new_tokens=length,
        do_sample=False,
        bad_words_ids=block,
        eos_token_id=None,
        pad_token_id=0,
    )
    return out[0, len(START) :].tolist()


def test_both_ways_write_what_hugging_face_writes(other):  # noqa: F811
    want = by_hugging_face(other, 20, end=2)
    slow, fast = (write(other, START, 20, 2, remember) for remember in (False, True))
    assert slow.ids == fast.ids == want
    assert 2 not in fast.ids
    # The whole text every time, against the start once and then one piece at a time.
    assert slow.read == list(range(4, 24))
    assert fast.read == [4] + [1] * 19
    # Keys and values, 3 layers, 2 or 4 heads that hold them, 23 pieces, 4 bytes for each number.
    held = getattr(other.config, "num_key_value_heads", None) or 4
    width = getattr(other.config, "head_dim", None) or 6
    assert slow.cache_bytes == 0
    assert fast.cache_bytes == 2 * 3 * held * 23 * width * 4


def test_the_cache_works_on_gpt2(tiny):
    assert write(tiny, START, 20, None, True).ids == by_hugging_face(tiny, 20, None)


@pytest.mark.parametrize("ahead", [1, 3, 10])
def test_a_draft_never_changes_the_text(other, ahead):  # noqa: F811
    """Also with a small model that is nearly always wrong, or nearly always right."""
    alone = write(other, START, 21, 2, remember=True).ids
    close = copy.deepcopy(other)
    with torch.no_grad():
        for p in close.parameters():
            p.add_(torch.randn_like(p) * p.std() * 0.05)
    kept = []
    for small in (build(LlamaConfig(**{**SHARED, "num_hidden_layers": 1})), close, other):
        got = write_with_draft(other, small, START, 21, 2, ahead)
        assert got.ids == alone
        assert sum(r.kept + 1 for r in got.rounds) == 21
        kept.append(sum(r.kept for r in got.rounds))
    # A model that drafts for itself is always right.
    assert all(r.kept == len(r.guesses) for r in got.rounds)
    assert len(got.rounds) == -(-21 // (ahead + 1))
    assert kept[-1] == max(kept)


def test_rounding_keeps_the_ends_and_the_zeros():
    weight = torch.tensor([[7.0, -7.0, 0.4, 3.6], [0.0, 0.0, 0.0, 0.0]])
    want = torch.tensor([[7.0, -7.0, 0.0, 4.0], [0.0, 0.0, 0.0, 0.0]])
    torch.testing.assert_close(round_to(weight, 4, axis=1), want)
    # The same numbers lying on their side, as GPT-2 has them.
    torch.testing.assert_close(round_to(weight.T, 4, axis=0), want.T)


def test_the_model_gets_its_weights_back(other):  # noqa: F811
    before = {name: p.clone() for name, p in other.named_parameters()}
    with pytest.raises(RuntimeError, match="stop"), rounded(other, 3):
        changed = [n for n, p in other.named_parameters() if not torch.equal(p, before[n])]
        assert len(changed) == len(weights_of(other))
        assert not any("embed" in name or "norm" in name for name in changed)
        for weight, axis in weights_of(other):
            lines = weight if axis == 1 else weight.T
            assert all(len(line.unique()) <= 7 for line in lines)
        raise RuntimeError("stop")
    assert all(torch.equal(p, before[n]) for n, p in other.named_parameters())


def test_sizes(tiny):
    # Per layer: 24x72 and 24x24 for the heads, 24x96 and 96x24 for the MLP.
    numbers = 3 * (24 * 72 + 24 * 24 + 2 * 24 * 96)
    assert size_in_bytes(tiny, 32) == numbers * 4
    assert size_in_bytes(tiny, 4) == numbers // 2 + 3 * (72 + 24 + 96 + 24) * 4


@pytest.fixture
def family(tmp_path, monkeypatch) -> list[str]:
    """Two sizes that share their word pieces."""
    names = []
    for kind in ("llama", "gpt_neox"):
        save(build(FAMILIES[kind]), tmp_path / kind)
        names.append(str(tmp_path / kind))
    monkeypatch.setattr(settings, "model_name", names[0])
    bring_on(*names)
    return names


def ask(path: str, **body) -> dict:
    response = client.post(f"/api/speed/{path}", json={"text": TEXT, **body})
    assert response.status_code == 200, response.text
    return response.json()


def test_the_three_experiments_answer(family):
    big, small = family
    first = ask("cache", model=big)
    # A tiny model has 32 places: a start marker, 4 words, and 27 to write.
    assert len(first["without"]["seconds"]) == len(first["with_cache"]["read"]) == 27
    assert first["same"] and first["text"].count("w") >= 20

    second = ask("draft", model=big, draft=small, ahead=3)
    assert second["same"] and second["length"] == 27
    assert sum(r["kept"] + 1 for r in second["rounds"]) == 27

    third = ask("bits", model=big)
    assert [x["bits"] for x in third["levels"]] == [32, 8, 6, 4, 3, 2]
    full, eight, *_, two = third["levels"]
    assert full["agrees"] == 1 and full["says"] == third["answer"]
    assert full["answer"] == full["says_chance"]
    assert two["agrees"] <= eight["agrees"]
    # The other screens must still see the original weights.
    assert ask("cache", model=big)["text"] == first["text"]


def test_a_draft_needs_the_same_word_pieces(family):
    tokenizer = stage.use(family[1]).loaded.tokenizer
    tokenizer.add_tokens(["extra"])
    body = {"model": family[0], "draft": family[1], "text": TEXT}
    response = client.post("/api/speed/draft", json=body)
    assert response.status_code == 400
    assert "different word pieces" in response.json()["detail"]
    response = client.post("/api/speed/draft", json=body | {"draft": "not/here"})
    assert response.status_code == 409


@pytest.mark.weights
def test_real_gpt2_survives_8_bits_but_not_2(gpt2):
    name = settings.model_name
    got = ask("bits", model=name, text="The Louvre is a museum in")
    full, eight, *_, two = got["levels"]
    assert got["answer"] == " Paris"
    assert eight["agrees"] > 0.95 and eight["answer"] == pytest.approx(full["answer"], abs=0.05)
    assert two["agrees"] < 0.3
    assert ask("cache", model=name)["same"]
