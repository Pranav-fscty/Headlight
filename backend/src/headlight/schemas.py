"""What travels between the server and the browser. All probabilities run from 0 to 1."""

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints, field_validator

Head = Annotated[str, StringConstraints(pattern=r"^\d{1,3}\.\d{1,3}$")]


class Prompt(BaseModel):
    model: str
    """The model this question is for. Refused if another one is loaded."""
    text: str = Field(max_length=400)
    off: list[Head] = Field(default=[], max_length=2000)

    @field_validator("off")
    @classmethod
    def same_order(cls, heads: list[str]) -> list[str]:
        """So that the same set of heads is always the same run."""
        return sorted(set(heads), key=lambda h: tuple(map(int, h.split("."))))


class RunRequest(Prompt):
    answer: str | None = None
    """Next word to follow, with its leading space. Left out, it is the model's own first choice."""
    rival: str | None = None


class HeadsRequest(Prompt):
    answer: int
    """Token id of the word to follow."""
    show: list[Head] = Field(default=[], max_length=12)
    """Heads to include in `stations` even if they are not among the strongest."""


class AttentionRequest(Prompt):
    layer: int = Field(ge=0)


class Word(BaseModel):
    id: int
    text: str
    p: float


class WordChange(BaseModel):
    id: int
    text: str
    before: float
    """With every head on."""
    after: float
    """With the chosen heads off."""
    layers: list[float]
    """If the model stopped here: the input first, then after each layer. Heads off."""


class RunResult(BaseModel):
    tokens: list[str]
    off: list[str]
    answer: WordChange
    rival: WordChange
    next: list[Word]
    next_before: list[Word]
    guesses: list[list[Word]]
    """[layer + 1][word]. The best guess for the word that follows."""
    mlp_share: list[list[float]]
    """[layer][word]. How much of what the layer adds comes from its MLP, not from its heads."""


class Station(BaseModel):
    head: str
    change: float
    """How far the answer's probability moves when only this head is switched off as well."""
    to_word: int
    """The word where the head matters most."""
    from_word: int
    """The word it copies most from, seen from to_word."""
    share: float
    """How much of what it writes there comes from from_word."""


class HeadsResult(BaseModel):
    base: float
    change: list[list[float]]
    """[layer][head]"""
    reads: list[list[float]]
    """[layer][word]. What the last word takes from every word, through the heads that help."""
    stations: list[Station]


class AttentionResult(BaseModel):
    looks: list[list[list[float]]]
    """[head][to][from]. The attention pattern."""
    copies: list[list[list[float]]]
    """[head][to][from]. The same, weighted by how much is copied."""


class ModelInfo(BaseModel):
    name: str
    """Its name on Hugging Face, or the path of its folder."""
    label: str
    layers: int
    heads: int
    """In each layer."""
    vocabulary: int
    parameters: int


class Health(BaseModel):
    device: str
    default_model: str
    models: list[ModelInfo]
    """The loaded models, two at most. Empty while the first one is still loading."""
    loading: str | None
    error: str | None
    """Why the last model could not be used."""


class LoadRequest(BaseModel):
    names: list[Annotated[str, StringConstraints(min_length=1, max_length=500)]] = Field(
        min_length=1, max_length=2
    )
    """Every model that should be loaded afterwards. Others make room."""


class LoadStarted(BaseModel):
    names: list[str]
    """The same names, tidied: a pasted link becomes a name."""
    health: Health


class CompareRequest(BaseModel):
    models: list[str] = Field(min_length=2, max_length=2)
    text: str = Field(max_length=400)


class NextWord(BaseModel):
    text: str
    layers: list[list[float] | None]
    """[model][layer + 1]. Its chance after the input and after each layer. The last one is the
    model's answer. None if the model would have to spell the word in several pieces."""


class CompareResult(BaseModel):
    says: list[str]
    """[model]. Its first choice."""
    next: list[NextWord]
    """The first choices of both models, likeliest first."""
    words: list[str]
    """The sentence, cut at the spaces, because the models cut it into different pieces."""
    chances: list[list[float | None]]
    """[model][word]. The chance it gave this word, having read only the words before it."""


class CacheRequest(BaseModel):
    model: str
    text: str = Field(max_length=400)


class CacheWay(BaseModel):
    seconds: list[float]
    """How long each written piece took."""
    read: list[int]
    """How many pieces the model had to read for it."""


class CacheResult(BaseModel):
    text: str
    """What the model wrote."""
    same: bool
    """Whether both ways wrote exactly the same."""
    without: CacheWay
    with_cache: CacheWay
    cache_bytes: int
    """Memory the cache takes at the end."""


class DraftRequest(CacheRequest):
    draft: str
    """The small model. It has to use the same word pieces."""
    ahead: int = Field(default=4, ge=1, le=10)
    """How many pieces it guesses before the big model checks them."""


class DraftRound(BaseModel):
    guesses: list[str]
    kept: int
    """How many guesses the big model agreed with, from the first one on."""
    own: str
    """The piece the big model wrote after them."""


class DraftResult(BaseModel):
    length: int
    rounds: list[DraftRound]
    """The big model ran once for each."""
    same: bool
    """Whether the text is exactly what the big model writes alone."""
    seconds_alone: float
    """The better of two tries, like the next one."""
    seconds_together: float


class Rounded(BaseModel):
    bits: int
    bytes: int
    """Size of the weights inside the layers."""
    agrees: float
    """How often it picks the same next piece as the full model, over 40 ordinary sentences."""
    answer: float
    """Its chance for the full model's first choice."""
    says: str
    says_chance: float
    text: str
    """How it continues the sentence."""


class BitsResult(BaseModel):
    answer: str
    """The full model's first choice for the next piece."""
    places: int
    """How many next pieces `agrees` is counted over."""
    levels: list[Rounded]
    """The full model first, then fewer and fewer bits."""
