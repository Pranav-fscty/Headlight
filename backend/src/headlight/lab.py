"""Runs the three speed experiments in speed/ on the loaded models."""

import psutil
import torch
from torch.nn.utils.rnn import pad_sequence

from headlight.runs import BadPrompt, encode, word_of
from headlight.schemas import (
    BitsResult,
    CacheResult,
    CacheWay,
    DraftResult,
    DraftRound,
    Rounded,
)
from headlight.speed import bits, cache, draft
from headlight.stage import REFERENCE, Ready, stage

LENGTH = 80
"""How many word pieces the models write."""
LEVELS = (8, 6, 4, 3, 2)


def begin(on: Ready, text: str) -> tuple[list[int], int, int | None]:
    """The sentence, how much the model may write after it, and its end marker."""
    ids = encode(on, text).tolist()
    room = getattr(on.loaded.model.config, "max_position_embeddings", None) or 1024
    end = on.loaded.tokenizer.eos_token_id
    # Every real model has room. This is for the tiny ones in the tests.
    return ids, min(LENGTH, room - len(ids)), end if isinstance(end, int) else None


def measure_cache(name: str, text: str) -> CacheResult:
    """Not remembered, so that running it again times it again."""
    with stage.lock:
        on = stage.use(name)
        model = on.loaded.model
        start, length, end = begin(on, text)
        # The first run after loading is slower than the rest. Do not blame one of the two for it.
        cache.write(model, start, min(3, length), end, remember=True)
        ways = [cache.write(model, start, length, end, remember) for remember in (False, True)]
        without, with_cache = (CacheWay(seconds=w.seconds, read=w.read) for w in ways)
        return CacheResult(
            text=written(on, start, ways[1].ids),
            same=ways[0].ids == ways[1].ids,
            without=without,
            with_cache=with_cache,
            cache_bytes=ways[1].cache_bytes,
        )


def written(on: Ready, start: list[int], new: list[int]) -> str:
    """Only the new text. Decoded together, because one letter can take several pieces."""
    decode = on.loaded.tokenizer.decode
    return str(decode([*start, *new]))[len(str(decode(start))) :]


def measure_draft(name: str, small: str, text: str, ahead: int) -> DraftResult:
    with stage.lock:
        big_on, small_on = stage.use(name), stage.use(small)
        if big_on.loaded.tokenizer.get_vocab() != small_on.loaded.tokenizer.get_vocab():
            raise BadPrompt(
                "These two cut text into different word pieces, so one cannot check the other. "
                "Pick two sizes from the same family."
            )
        big, little = big_on.loaded.model, small_on.loaded.model
        start, length, end = begin(big_on, text)
        length = min(length, begin(small_on, text)[1])
        draft.write_with_draft(big, little, start, min(3, length), end, ahead)
        # The two are often close, and other programs get in the way. So take turns, and count the
        # better of two tries for each.
        tries = [
            (
                cache.write(big, start, length, end, remember=True),
                draft.write_with_draft(big, little, start, length, end, ahead),
            )
            for _ in range(2)
        ]
        alone, team = tries[0]
        return DraftResult(
            length=length,
            rounds=[
                DraftRound(
                    guesses=[word_of(big_on, i) for i in r.guesses],
                    kept=r.kept,
                    own=word_of(big_on, r.own),
                )
                for r in team.rounds
            ],
            same=alone.ids == team.ids,
            seconds_alone=min(sum(one.seconds) for one, _ in tries),
            seconds_together=min(both.seconds for _, both in tries),
        )


@stage.remembered
def measure_bits(on: Ready, text: str) -> BitsResult:
    """The same question at every size. The full model comes first, and the rest must match it."""
    model, tokenizer = on.loaded
    needs = bits.size_in_bytes(model, 32)
    if needs * 1.1 > psutil.virtual_memory().available:
        raise BadPrompt(
            f"This needs {needs / 1e9:.1f} GB of free memory to keep the original weights safe. "
            "Close something, or pick a smaller model."
        )
    start, length, end = begin(on, text)
    lines = REFERENCE.read_text(encoding="utf-8").splitlines()
    sentences = [torch.tensor(tokenizer(line).input_ids) for line in lines]
    batch = pad_sequence(sentences, batch_first=True).to(model.device)
    real = pad_sequence([torch.ones_like(s) for s in sentences], batch_first=True).to(model.device)

    def ask() -> tuple[torch.Tensor, torch.Tensor, str]:
        with torch.inference_mode():
            logits = model(batch, attention_mask=real, use_cache=False).logits
            choices = logits.argmax(-1)[real.bool()]
            chances = cache.read_on(model, start, None, 1)[-1].float().softmax(-1)
        ids = cache.write(model, start, min(24, length), end, remember=True).ids
        return choices, chances, written(on, start, ids)

    full = ask()
    first = int(full[1].argmax())

    def level(size: int, answers: tuple[torch.Tensor, torch.Tensor, str]) -> Rounded:
        choices, chances, continued = answers
        top = int(chances.argmax())
        return Rounded(
            bits=size,
            bytes=bits.size_in_bytes(model, size),
            agrees=(choices == full[0]).float().mean().item(),
            answer=chances[first].item(),
            says=word_of(on, top),
            says_chance=chances[top].item(),
            text=continued,
        )

    levels = [level(32, full)]
    for size in LEVELS:
        with bits.rounded(model, size):
            levels.append(level(size, ask()))
    return BitsResult(answer=word_of(on, first), places=len(full[0]), levels=levels)
