"""One sentence on two models.

The models cut text into different pieces, so nothing here compares piece with piece. Words are
matched by their text, and the sentence is compared word by word.
"""

import re

import torch

from headlight.interp import hooks, lens
from headlight.runs import BadPrompt, encode
from headlight.schemas import CompareResult, NextWord
from headlight.stage import Ready, stage

CHOICES = 5
END = "[end]"


def compare_models(names: list[str], text: str) -> CompareResult:
    best = [choices(name, text) for name in names]
    words = tuple(dict.fromkeys(word for own in best for word in own))
    layers = [
        follow(name, text, tuple(own.get(word, word) for word in words))
        for name, own in zip(names, best, strict=True)
    ]
    found = [NextWord(text=word, layers=[own[i] for own in layers]) for i, word in enumerate(words)]
    found.sort(key=lambda w: -max(own[-1] for own in w.layers if own))
    return CompareResult(
        says=[next(iter(own)) for own in best],
        next=found,
        words=split(text),
        chances=[chances(name, text) for name in names],
    )


def split(text: str) -> list[str]:
    return re.findall(r"\S+", text)


def spelled(on: Ready, ids: list[int], token: int) -> str:
    """The text a token adds to the sentence. Some tokenizers hide its space on its own."""
    tokenizer = on.loaded.tokenizer
    if token == tokenizer.eos_token_id:
        return END
    before, after = (str(tokenizer.decode(i)) for i in (ids, [*ids, token]))
    return after[len(before) :]


def token_for(on: Ready, text: str, ids: list[int], word: str) -> int | None:
    """The one token that adds this word to the sentence, if there is one."""
    tokenizer = on.loaded.tokenizer
    if word == END:
        end = tokenizer.eos_token_id
        return end if isinstance(end, int) else None
    longer = tokenizer(text + word).input_ids
    return longer[-1] if longer[:-1] == ids else None


@stage.remembered
def choices(on: Ready, text: str) -> dict[str, int]:
    """The likeliest next words and their tokens, likeliest first."""
    ids = encode(on, text)
    best = hooks.forward(on.loaded.model, ids[None])[0].topk(CHOICES).indices.tolist()
    return {spelled(on, ids.tolist(), token): token for token in best}


@stage.remembered
def follow(on: Ready, text: str, words: tuple[str | int, ...]) -> list[list[float] | None]:
    """The chance of each next word, or token, after the input and after each layer."""
    ids = encode(on, text)
    stream = hooks.capture_residuals(on.loaded.model, ids)[:, -1:]
    probs = lens.logit_lens(on.loaded.model, stream)[:, 0].softmax(-1)
    tokens = [
        word if isinstance(word, int) else token_for(on, text, ids.tolist(), word) for word in words
    ]
    return [None if t is None else probs[:, t].tolist() for t in tokens]


@stage.remembered
def chances(on: Ready, text: str) -> list[float | None]:
    """The chance the model gave to each word of the sentence before it read that word.

    A word in several pieces gets the product of their chances. The first word has nothing before
    it, so it gets None.
    """
    ids = encode(on, text)
    tokenizer = on.loaded.tokenizer
    if not tokenizer.is_fast:
        raise BadPrompt(f"The tokenizer of {on.name} does not say where its pieces start.")
    starts = [a for a, _ in tokenizer(text, return_offsets_mapping=True).offset_mapping]
    with torch.inference_mode():
        logits = on.loaded.model(ids[None], use_cache=False).logits[0]
    given = logits[:-1].float().log_softmax(-1).gather(-1, ids[1:, None])[:, 0].tolist()

    # A piece belongs to the word it starts in. The space before a word counts as part of it.
    ends = [found.end() for found in re.finditer(r"\S+", text)]
    totals = [0.0] * len(ends)
    for start, chance in zip(starts[1:], given, strict=True):
        word = next((i for i, end in enumerate(ends) if start < end), None)
        if word is not None:
            totals[word] += chance
    return [None, *torch.tensor(totals[1:]).exp().tolist()]
