"""Trick 1: remember earlier work (the KV cache).

To pick the next word piece, every head compares it with all the pieces before it. For that it needs
two vectors from each of them, a key and a value, and those never change once a piece is written.
Keep them, and each step reads one new piece. Throw them away, and each step reads the whole text.
"""

import time
from typing import NamedTuple

import torch
from transformers import DynamicCache, PreTrainedModel


class Written(NamedTuple):
    ids: list[int]
    """What the model wrote, without the text it started from."""
    seconds: list[float]
    """How long each piece took."""
    read: list[int]
    """How many pieces the model had to read for it."""
    cache_bytes: int


def pick(logits: torch.Tensor, end: int | None) -> torch.Tensor:
    """The likeliest piece at every position, but never the end marker, so that it keeps writing."""
    if end is not None:
        logits = logits.clone()
        logits[..., end] = -torch.inf
    return logits.argmax(-1)


def read_on(model: PreTrainedModel, ids: list[int], cache: DynamicCache | None, last: int):
    """Read some pieces and return the logits at the last few of them. [last, vocab]"""
    batch = torch.tensor([ids], device=model.device)
    out = model(batch, past_key_values=cache, use_cache=cache is not None, logits_to_keep=last)
    return out.logits[0]


def now(model: PreTrainedModel) -> float:
    # A GPU works through a queue. Without waiting for it, we would time the asking, not the work.
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    return time.perf_counter()


def write(
    model: PreTrainedModel, start: list[int], length: int, end: int | None, remember: bool
) -> Written:
    ids, seconds, read = list(start), [], []
    cache = DynamicCache(config=model.config) if remember else None
    with torch.inference_mode():
        for _ in range(length):
            began = now(model)
            # Only the pieces the cache does not hold yet. Without a cache, that is all of them.
            unread = ids if cache is None else ids[cache.get_seq_length() :]
            read.append(len(unread))
            ids.append(int(pick(read_on(model, unread, cache, 1), end)[-1]))
            seconds.append(now(model) - began)
    return Written(ids[len(start) :], seconds, read, size_of(cache) if cache else 0)


def size_of(cache: DynamicCache) -> int:
    held = [getattr(layer, part) for layer in cache.layers for part in ("keys", "values")]
    return sum(t.numel() * t.element_size() for t in held)
