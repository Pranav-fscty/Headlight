"""Adding your own model: names, folders, and what happens when one cannot be used."""

import json

import pytest
import torch
from fastapi.testclient import TestClient
from httpx2 import ConnectError
from tokenizers import Tokenizer, models, pre_tokenizers, processors
from transformers import PreTrainedTokenizerFast

from conftest import bring_on
from headlight import model
from headlight.main import app
from headlight.model import CannotLoad, check_folder, clean_name
from headlight.settings import settings
from headlight.stage import stage
from test_families import FAMILIES, build

client = TestClient(app)


def save(network, folder) -> None:
    """The way someone would save a model trained at home. The tokenizer adds a start marker."""
    network.save_pretrained(folder)
    vocab = {"w0": 0, "<s>": 1, "</s>": 2} | {f"w{i}": i for i in range(3, 97)}
    words = Tokenizer(models.WordLevel(vocab, unk_token="w0"))
    words.pre_tokenizer = pre_tokenizers.Whitespace()  # pyright: ignore[reportAttributeAccessIssue]
    words.post_processor = processors.TemplateProcessing(  # pyright: ignore[reportAttributeAccessIssue]
        single="<s> $A", special_tokens=[("<s>", 1)]
    )
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=words, bos_token="<s>", eos_token="</s>", unk_token="w0"
    )
    tokenizer.save_pretrained(folder)


@pytest.fixture
def folder(tmp_path):
    save(build(FAMILIES["llama"]), tmp_path)
    return tmp_path


@pytest.mark.parametrize(
    ("typed", "name"),
    [
        (" Qwen/Qwen2.5-0.5B ", "Qwen/Qwen2.5-0.5B"),
        ("https://huggingface.co/Qwen/Qwen2.5-0.5B/tree/main", "Qwen/Qwen2.5-0.5B"),
        ("distilgpt2", "distilgpt2"),
    ],
)
def test_names_are_cleaned(typed, name):
    assert clean_name(typed) == name


@pytest.mark.parametrize("typed", ["a b", "../x y", "", "https://example.com/a/b"])
def test_nonsense_names_are_refused(typed):
    with pytest.raises(CannotLoad):
        clean_name(typed)


def test_a_folder_can_be_pasted_with_quotes(folder):
    assert clean_name(f'"{folder}"') == str(folder)
    with pytest.raises(CannotLoad, match=r"config\.json"):
        clean_name(str(folder.parent))


def test_a_downloaded_model_opens_without_internet(tmp_path, monkeypatch):
    def no_internet(*_, **__):
        raise ConnectError("no connection")

    def downloaded(_, *, allow_patterns, ignore_patterns, local_files_only):
        # Without the patterns, the files that were left out on purpose count as missing.
        assert (allow_patterns, ignore_patterns) == (model.FILES, model.SKIP)
        assert local_files_only
        return str(tmp_path)

    monkeypatch.setattr(model.HfApi, "model_info", no_internet)
    monkeypatch.setattr(model, "snapshot_download", downloaded)
    assert model.fetch("openai-community/gpt2") == tmp_path


def test_folders_that_cannot_work_are_refused_early(folder, monkeypatch):
    check_folder(folder)
    with monkeypatch.context() as m:
        m.setattr(model.psutil, "virtual_memory", lambda: type("M", (), {"total": 1000}))
        with pytest.raises(CannotLoad, match="GB of memory"):
            check_folder(folder)
    config = json.loads((folder / "config.json").read_text())
    (folder / "config.json").write_text(json.dumps({**config, "quantization_config": {"a": 1}}))
    with pytest.raises(CannotLoad, match="Quantized"):
        check_folder(folder)
    (folder / "config.json").write_text(json.dumps(config))
    next(folder.glob("*.safetensors")).rename(folder / "pytorch_model.bin")
    with pytest.raises(CannotLoad, match="safetensors"):
        check_folder(folder)


def test_your_own_folder_runs_through_the_whole_app(folder, monkeypatch):
    monkeypatch.setattr(settings, "model_name", str(folder))
    bring_on(str(folder))
    info = client.get("/api/health").json()
    assert info["error"] is None
    assert [(m["layers"], m["heads"], m["label"]) for m in info["models"]] == [(3, 4, folder.name)]

    ask = {"model": str(folder), "text": "w5 w17 w80 w3"}
    run = client.post("/api/run", json=ask).json()
    assert len(run["guesses"]) == 4
    loaded = stage.use(str(folder)).loaded
    ids = loaded.tokenizer(ask["text"], return_tensors="pt").input_ids
    with torch.inference_mode():
        real = loaded.model(ids).logits[0, -1].softmax(-1)
    assert run["answer"]["id"] == real.argmax()
    assert run["answer"]["before"] == pytest.approx(real.max().item(), abs=1e-5)

    heads = client.post("/api/heads", json={**ask, "answer": run["answer"]["id"]}).json()
    assert [len(heads["change"]), len(heads["change"][0])] == [3, 4]
    looks = client.post("/api/attention", json={**ask, "layer": 2}).json()["looks"]
    assert len(looks) == 4
    assert client.post("/api/attention", json={**ask, "layer": 3}).status_code == 400
    assert client.post("/api/run", json={**ask, "model": "other"}).status_code == 409


def test_a_broken_model_brings_the_default_back(folder, tmp_path_factory, monkeypatch):
    monkeypatch.setattr(settings, "model_name", str(folder))
    broken = tmp_path_factory.mktemp("broken")
    for file in folder.iterdir():
        (broken / file.name).write_bytes(file.read_bytes())
    config = json.loads((broken / "config.json").read_text())
    (broken / "config.json").write_text(json.dumps({**config, "model_type": "nonsense"}))
    bring_on(str(broken))
    assert stage.error and "nonsense" in stage.error
    assert [on.name for on in stage.ready] == [str(folder)]
