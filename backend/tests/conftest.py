"""Shared models.

`tiny` is a GPT-2 with random weights. It has the same code path as the real one, needs no
download, and runs in milliseconds, so it covers every shape and every off-by-one mistake.
`gpt2` is the real thing, for tests marked `weights`.
"""

import copy
import time
from collections.abc import Callable

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformer_lens.model_bridge import TransformerBridge
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from headlight.model import LoadedModel
from headlight.settings import settings
from headlight.stage import stage

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU here")
    ),
]


@pytest.fixture(params=DEVICES)
def tiny(request: pytest.FixtureRequest) -> GPT2LMHeadModel:
    torch.manual_seed(0)
    config = GPT2Config(
        vocab_size=97,
        n_positions=32,
        n_embd=24,
        n_layer=3,
        n_head=4,
    )
    with torch.device(request.param):
        model = GPT2LMHeadModel(config)
    model.set_attn_implementation("eager")
    # Random init is so small that every layer looks alike. Scale it up so that reading the
    # wrong layer, or forgetting the final layer norm, gives a clearly different answer.
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(4.0)
    return model.eval()


@pytest.fixture
def tiny_ids(tiny: GPT2LMHeadModel) -> torch.Tensor:
    return torch.tensor([5, 17, 17, 80, 3, 42, 5, 17], device=tiny.device)


def bring_on(*names: str) -> None:
    """Load models the way the app does, and wait for them."""
    stage.start(list(names))
    while stage.loading:
        time.sleep(0.05)


@pytest.fixture
def gpt2() -> LoadedModel:
    bring_on(settings.model_name)
    return stage.use(settings.model_name).loaded


@pytest.fixture
def written() -> Callable:
    """Call a function, or skip the test if its body is still `raise NotImplementedError`."""

    def call(fn: Callable, *args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except NotImplementedError:
            pytest.skip(f"{fn.__name__} is not written yet")

    return call


def bridge_for(model: GPT2LMHeadModel) -> TransformerBridge:
    """The same weights seen through TransformerLens, which is the reference.

    Works on a copy, because compatibility mode rewrites the weights in place. The word list is
    made up: without one, TransformerLens would download GPT-2's.
    """
    words = WordLevel({f"w{i}": i for i in range(model.config.vocab_size)}, unk_token="w0")
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(words), eos_token="w0")
    return TransformerBridge.boot_transformers(
        "openai-community/gpt2",
        hf_model=copy.deepcopy(model),
        tokenizer=tokenizer,
        device=str(model.device),
    )
