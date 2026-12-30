"""Trick 2: let a small model write a draft (speculative decoding).

A big model needs almost the same time to check a few pieces as to write one, because it can read
them together. So a small model guesses the next few. The big model reads all guesses at once, keeps
them up to the first one it disagrees with, and puts its own piece there. The text is exactly what
the big model would have written alone.
"""

from typing import NamedTuple

import torch
from transformers import DynamicCache, PreTrainedModel

from headlight.speed.cache import now, pick, read_on


class Round(NamedTuple):
    guesses: list[int]
    """What the small model proposed."""
    kept: int
    """How many of them the big model agreed with."""
    own: int
    """The piece the big model wrote after those."""


class Drafted(NamedTuple):
    ids: list[int]
    rounds: list[Round]
    seconds: float


def write_with_draft(
    big: PreTrainedModel,
    small: PreTrainedModel,
    start: list[int],
    length: int,
    end: int | None,
    ahead: int,
) -> Drafted:
    """Both models must use the same word pieces. `ahead` is how many the small one guesses."""
    ids, rounds = list(start), []
    seen_big, seen_small = DynamicCache(config=big.config), DynamicCache(config=small.config)
    goal = len(start) + length
    began = now(big)
    with torch.inference_mode():
        while len(ids) < goal:
            # The big model always adds a piece of its own, so leave room for it.
            guesses: list[int] = []
            for _ in range(min(ahead, goal - len(ids) - 1)):
                unread = [*ids, *guesses][seen_small.get_seq_length() :]
                guesses.append(int(pick(read_on(small, unread, seen_small, 1), end)[-1]))

            unread = [*ids, *guesses][seen_big.get_seq_length() :]
            # What the big model would write after the text so far, and after every guess.
            wants = pick(read_on(big, unread, seen_big, len(guesses) + 1), end).tolist()

            kept = 0
            while kept < len(guesses) and guesses[kept] == wants[kept]:
                kept += 1
            ids += [*guesses[:kept], wants[kept]]
            rounds.append(Round(guesses, kept, wants[kept]))

            # Both have read guesses that were thrown away. Forget those.
            for seen in (seen_big, seen_small):
                forget(seen, down_to=len(ids) - 1)
    return Drafted(ids[len(start) :], rounds, now(big) - began)


def forget(cache: DynamicCache, down_to: int) -> None:
    extra = cache.get_seq_length() - down_to
    if extra > 0:
        cache.crop(-extra)
