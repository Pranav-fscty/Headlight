"""Puts the pieces in interp/ together into the answers the app asks for."""

import torch

from headlight.interp import ablation, hooks, lens
from headlight.interp.ablation import Cut
from headlight.schemas import AttentionResult, HeadsResult, RunResult, Station, Word, WordChange
from headlight.stage import Ready, stage

MAX_TOKENS = 32
HELPERS, OPPONENTS = 7, 3

Heads = tuple[str, ...]


class BadPrompt(ValueError):
    """The sentence cannot be run. The message is shown to the user."""


def encode(on: Ready, text: str) -> torch.Tensor:
    model, tokenizer = on.loaded
    words = len(tokenizer(text, add_special_tokens=False).input_ids)
    if words < 2:
        raise BadPrompt("Type at least two words.")
    if words > MAX_TOKENS:
        raise BadPrompt(f"That is {words} word pieces. The limit is {MAX_TOKENS}.")
    # With the marker that some models expect at the start.
    return torch.tensor(tokenizer(text).input_ids, device=model.device)


def word_of(on: Ready, token: int) -> str:
    tokenizer = on.loaded.tokenizer
    if token == tokenizer.eos_token_id:
        return "[end]"
    if token == tokenizer.bos_token_id:
        return "[start]"
    return str(tokenizer.decode(token))


def token_id(on: Ready, word: str) -> int:
    ids = on.loaded.tokenizer(word, add_special_tokens=False).input_ids
    if len(ids) != 1:
        raise BadPrompt(f"{word!r} is not a single word piece, so it cannot be tracked.")
    return ids[0]


def cuts(on: Ready, off: Heads) -> list[Cut]:
    found = [Cut(*map(int, head.split("."))) for head in off]
    for cut in found:
        if cut.layer >= len(on.arch.layers) or cut.head >= on.arch.n_heads:
            raise BadPrompt(f"This model has no head {cut.layer}.{cut.head}.")
    return found


def heads_off(on: Ready, ids: torch.Tensor, off: Heads):
    replacement = ablation.spread(on.means, len(ids))
    return ablation.heads_off(on.loaded.model, [cuts(on, off)], replacement)


@stage.remembered
def run(on: Ready, text: str, off: Heads, answer: str | None, rival: str | None) -> RunResult:
    model = on.loaded.model
    ids = encode(on, text)

    def words(probs: torch.Tensor, k: int) -> list[Word]:
        best = probs.topk(k)
        pairs = zip(best.indices.tolist(), best.values.tolist(), strict=True)
        return [Word(id=i, text=word_of(on, i), p=p) for i, p in pairs]

    before = lens.logit_lens(model, hooks.capture_residuals(model, ids))[-1, -1].softmax(-1)
    first, second = before.topk(2).indices.tolist()
    a = first if answer is None else token_id(on, answer)
    b = token_id(on, rival) if rival is not None else (second if a == first else first)

    with heads_off(on, ids, off):
        stream, mlp_share = hooks.capture_writes(model, ids)
    layers = lens.logit_lens(model, stream).softmax(-1)
    guesses = layers.max(-1)
    after = layers[-1, -1]

    def change(i: int) -> WordChange:
        return WordChange(
            id=i,
            text=word_of(on, i),
            before=before[i].item(),
            after=after[i].item(),
            layers=layers[:, -1, i].tolist(),
        )

    return RunResult(
        tokens=[word_of(on, i) for i in ids.tolist()],
        off=list(off),
        answer=change(a),
        rival=change(b),
        next=words(after, 6),
        next_before=words(before, 6),
        mlp_share=mlp_share.tolist(),
        guesses=[
            [Word(id=i, text=word_of(on, i), p=p) for i, p in zip(row_ids, row_p, strict=True)]
            for row_ids, row_p in zip(
                guesses.indices.tolist(), guesses.values.tolist(), strict=True
            )
        ],
    )


@stage.remembered
def heads(on: Ready, text: str, off: Heads, answer: int, show: Heads) -> HeadsResult:
    """Switch off every head in turn, then find out where the strongest ones do their work."""
    model = on.loaded.model
    ids = encode(on, text)
    replacement = ablation.spread(on.means, len(ids))
    base = cuts(on, off)
    n_layers, n_heads = len(on.arch.layers), on.arch.n_heads
    # Heads that are already off have nothing left to change, so they come out as exactly 0.
    every = [Cut(layer, head) for layer in range(n_layers) for head in range(n_heads)]

    def answers(rows: list[list[Cut]]) -> torch.Tensor:
        return ablation.answer_without(model, ids, rows, replacement, answer)

    found = answers([base, *([*base, cut] for cut in every)])
    start, change = found[0], found[1:] - found[0]
    # Both kinds, or a sentence with strong opponents would hide the heads that find the answer.
    order = change.argsort().tolist()
    strongest = [every[i] for i in (*order[:HELPERS], *order[: -OPPONENTS - 1 : -1])]
    strongest += [cut for cut in cuts(on, show) if cut not in strongest]

    # The same head runs at every word. Cut it one word at a time to see where it mattered.
    seq = len(ids)
    rows = [[*base, cut._replace(position=p)] for cut in strongest for p in range(seq)]
    by_word = (answers(rows) - start).view(len(strongest), seq)
    with ablation.heads_off(model, [base], replacement):
        carried = hooks.capture_attention(model, ids).carried

    stations = []
    for cut, changes in zip(strongest, by_word, strict=True):
        to = int(changes.abs().argmax())
        share, source = carried[cut.layer, cut.head, to].max(-1)
        stations.append(
            Station(
                head=f"{cut.layer}.{cut.head}",
                change=change[cut.layer * n_heads + cut.head].item(),
                to_word=to,
                from_word=int(source),
                share=share.item(),
            )
        )
    # What the next word is made from: each head counts as much as it helps the answer.
    grid = change.view(n_layers, n_heads)
    reads = torch.einsum("lh,lhw->lw", (-grid).clamp(min=0), carried[:, :, -1])
    return HeadsResult(
        base=start.item(), change=grid.tolist(), reads=reads.tolist(), stations=stations
    )


@stage.remembered
def attention(on: Ready, text: str, off: Heads, layer: int) -> AttentionResult:
    model = on.loaded.model
    ids = encode(on, text)
    if layer >= len(on.arch.layers):
        raise BadPrompt(f"This model has no layer {layer}.")
    with heads_off(on, ids, off):
        seen = hooks.capture_attention(model, ids)
    return AttentionResult(looks=seen.pattern[layer].tolist(), copies=seen.carried[layer].tolist())
