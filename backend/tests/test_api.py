"""The answers the browser gets, on the real GPT-2, against a plain Hugging Face run."""

import pytest
import torch
from fastapi.testclient import TestClient

from headlight.main import app

IOI = "When Mary and John went to the store, John gave a drink to"
GPT2 = "openai-community/gpt2"
MARY = 5335
client = TestClient(app)


def post(path: str, **body) -> dict:
    response = client.post(f"/api/{path}", json={"model": GPT2, **body})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.fixture
def plain(gpt2) -> torch.Tensor:
    ids = gpt2.tokenizer(IOI, return_tensors="pt").input_ids.to(gpt2.model.device)
    with torch.inference_mode():
        return gpt2.model(ids).logits[0].softmax(-1)


def test_bad_heads_are_refused():
    assert (
        client.post("/api/run", json={"model": GPT2, "text": IOI, "off": ["x"]}).status_code == 422
    )


@pytest.mark.weights
def test_run_with_everything_on(gpt2, plain):
    got = post("run", text=IOI)
    mary = gpt2.tokenizer(" Mary").input_ids[0]
    assert (got["answer"]["text"], got["answer"]["id"]) == (" Mary", mary) == (" Mary", MARY)
    assert "".join(got["tokens"]) == IOI
    assert got["answer"]["before"] == pytest.approx(plain[-1, mary].item(), abs=1e-4)
    assert got["answer"]["after"] == pytest.approx(got["answer"]["before"], abs=1e-6)
    assert got["answer"]["layers"][-1] == pytest.approx(got["answer"]["after"], abs=1e-6)
    assert [len(got["guesses"]), len(got["guesses"][0])] == [13, 14]
    assert [len(got["mlp_share"]), len(got["mlp_share"][0])] == [12, 14]
    best = plain.max(-1)
    for i, guess in enumerate(got["guesses"][-1]):
        assert guess["text"] == gpt2.tokenizer.decode(best.indices[i])
        assert guess["p"] == pytest.approx(best.values[i].item(), abs=1e-4)


@pytest.mark.weights
def test_the_same_cut_gives_the_same_number_on_both_routes(gpt2):
    change = post("heads", text=IOI, answer=MARY)
    station = change["stations"][0]
    assert station["change"] == min(min(row) for row in change["change"])
    layer, head = map(int, station["head"].split("."))
    assert station["change"] == change["change"][layer][head]
    after = post("run", text=IOI, off=[station["head"]], answer=" Mary")["answer"]
    assert after["after"] - after["before"] == pytest.approx(station["change"], abs=1e-4)


@pytest.mark.weights
def test_the_scan_finds_what_the_paper_found(gpt2):
    stations = {s["head"]: s for s in post("heads", text=IOI, answer=MARY)["stations"]}
    # Negative name movers: at the last word, copying from Mary, and pushing her down.
    for head in ("10.7", "11.10"):
        assert stations[head]["change"] > 0.1
        assert (stations[head]["to_word"], stations[head]["from_word"]) == (13, 1)
    # Previous-word head 4.11: at "went", copying from John.
    # The step that finds Mary reads Mary, and the one before it reads John.
    reads = post("heads", text=IOI, answer=MARY)["reads"]
    assert max(range(1, 13), key=lambda word: reads[10][word]) == 1
    assert max(range(1, 13), key=lambda word: reads[8][word]) in (3, 9)
    assert (stations["4.11"]["to_word"], stations["4.11"]["from_word"]) == (4, 3)


@pytest.mark.weights
def test_attention_is_one_layer(gpt2):
    got = post("attention", text=IOI, layer=4)
    assert torch.tensor(got["looks"]).shape == (12, 14, 14)
    assert got["looks"][11][4][3] > 0.9


@pytest.mark.weights
@pytest.mark.parametrize(
    ("body", "says"),
    [
        ({"text": "Hi"}, "at least two"),
        ({"text": "word " * 40}, "The limit is 32"),
        ({"text": IOI, "off": ["12.0"]}, "no head 12.0"),
        ({"text": IOI, "answer": " Marylebone"}, "single word piece"),
    ],
)
def test_bad_prompts_explain_themselves(gpt2, body, says):
    response = client.post("/api/run", json={"model": GPT2, **body})
    assert response.status_code == 400
    assert says in response.json()["detail"]
