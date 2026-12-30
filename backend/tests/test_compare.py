"""Two models on one sentence."""

import pytest
import torch
from fastapi.testclient import TestClient

from conftest import bring_on
from headlight import model
from headlight.compare import split
from headlight.main import app
from headlight.model import CannotLoad, check_memory
from headlight.settings import settings
from headlight.stage import stage
from test_families import FAMILIES, build
from test_models import save

client = TestClient(app)
TEXT = "w5 w17 w80 w3"


@pytest.fixture
def pair(tmp_path, monkeypatch) -> list[str]:
    names = []
    for kind in ("llama", "gpt_neox"):
        folder = tmp_path / kind
        save(build(FAMILIES[kind]), folder)
        names.append(str(folder))
    monkeypatch.setattr(settings, "model_name", names[0])
    return names


def test_both_models_answer_for_themselves(pair):
    bring_on(*pair)
    assert stage.error is None
    assert [m["name"] for m in client.get("/api/health").json()["models"]] == pair
    response = client.post("/api/compare", json={"models": pair, "text": TEXT})
    assert response.status_code == 200, response.text
    got = response.json()
    assert got["words"] == TEXT.split()
    for i, name in enumerate(pair):
        loaded = stage.use(name).loaded
        ids = loaded.tokenizer(TEXT, return_tensors="pt").input_ids
        with torch.inference_mode():
            real = loaded.model(ids).logits[0].softmax(-1)
        assert got["says"][i].strip() == loaded.tokenizer.decode(real[-1].argmax())
        layers = next(w for w in got["next"] if w["text"] == got["says"][i])["layers"][i]
        assert len(layers) == 4
        assert layers[-1] == pytest.approx(real[-1].max().item(), abs=1e-5)
        # One piece for each word, after a start marker.
        want = [real[p, ids[0, p + 1]].item() for p in range(1, 4)]
        assert got["chances"][i][0] is None
        assert got["chances"][i][1:] == pytest.approx(want, abs=1e-5)


def test_the_first_model_stays_when_the_second_one_comes(pair):
    bring_on(pair[0])
    first = stage.use(pair[0])
    bring_on(*pair)
    assert stage.use(pair[0]) is first
    bring_on(pair[1])
    assert len(stage.ready) == 2  # Nothing had to be loaded, so nothing had to go.
    assert client.post("/api/model", json={"names": [*pair, "third"]}).status_code == 422


def test_a_broken_second_model_leaves_the_first_alone(pair, tmp_path):
    bring_on(pair[0])
    first = stage.use(pair[0])
    (tmp_path / "gpt_neox" / "config.json").write_text('{"model_type": "nonsense"}')
    bring_on(*pair)
    assert stage.error and "nonsense" in stage.error
    assert stage.ready == [first]


def test_two_models_have_to_fit_together(monkeypatch):
    monkeypatch.setattr(settings, "device", "cpu")
    memory = type("M", (), {"total": 10_000_000_000})
    monkeypatch.setattr(model.psutil, "virtual_memory", lambda: memory)
    check_memory(1_000_000_000)
    with pytest.raises(CannotLoad, match="next to the 5 GB of the other model"):
        check_memory(1_000_000_000, beside=1_000_000_000)


def test_a_sentence_is_cut_at_its_spaces():
    assert split(" Hi  there,\nyou ") == ["Hi", "there,", "you"]


@pytest.mark.weights
def test_words_in_pieces_on_real_gpt2(gpt2):
    """Against the chance of the whole sentence, which does not care how it is cut into words."""
    text = "The antidisestablishmentarianism debate in Reykjavik, once more, was"
    names = [settings.model_name] * 2
    got = client.post("/api/compare", json={"models": names, "text": text}).json()
    ids = gpt2.tokenizer(text, return_tensors="pt").input_ids
    assert ids.shape[1] > len(got["words"])
    with torch.inference_mode():
        loss = gpt2.model(ids, labels=ids).loss * (ids.shape[1] - 1)
    total = -torch.tensor(got["chances"][0][1:]).log().sum()
    torch.testing.assert_close(total, loss, atol=1e-2, rtol=0)
