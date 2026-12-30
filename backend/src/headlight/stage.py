"""Keeps one or two models on stage: loads them in the background and checks them."""

import gc
import logging
from collections.abc import Callable
from functools import lru_cache, wraps
from pathlib import Path
from threading import Lock, RLock, Thread
from typing import Any, NamedTuple

import torch

from headlight.interp import ablation
from headlight.interp.arch import Arch, arch_of
from headlight.interp.check import check
from headlight.model import (
    CannotLoad,
    LoadedModel,
    Unsupported,
    check_folder,
    clean_name,
    fetch,
    load_folder,
)
from headlight.settings import settings

log = logging.getLogger("uvicorn.error")
REFERENCE = Path(ablation.__file__).parent / "reference.txt"


class NotOnStage(ValueError):
    """Asked for a model that is not loaded. The message is shown to the user."""


class Ready(NamedTuple):
    name: str
    loaded: LoadedModel
    arch: Arch
    means: torch.Tensor


class Stage:
    def __init__(self) -> None:
        self.ready: list[Ready] = []
        self.loading: str | None = None
        self.error: str | None = None
        # Hooks change a model while it runs, so everything that touches one holds this lock.
        self.lock = RLock()
        self._starting = Lock()
        self._caches: list[Callable[[], None]] = []

    def start(self, typed: list[str]) -> list[str]:
        """Begin loading what is missing and return the tidied names at once.

        Follow `loading` and `error` for the rest. Models that are not in the list make room.
        """
        names = list(dict.fromkeys(clean_name(t) for t in typed))
        with self._starting:
            if self.loading:
                raise CannotLoad(f"{self.loading} is still loading. Wait for it to finish.")
            self.error = None
            missing = [n for n in names if self.find(n) is None]
            if missing:
                self.loading = missing[0]
                Thread(target=self._switch, args=(names, missing), daemon=True).start()
        return names

    def _switch(self, names: list[str], missing: list[str]) -> None:
        try:
            for name in missing:
                self.loading = name
                self._add(name, names)
        except (CannotLoad, Unsupported) as error:
            self.error = f"{self.loading} cannot be used: {error}"
        except Exception as error:
            log.exception("Loading %s failed", self.loading)
            self.error = f"{self.loading} cannot be used: {error}"
        finally:
            try:
                if not self.ready and self.error:
                    self._put(prepare(settings.model_name, fetch(settings.model_name)))
            except Exception:
                log.exception("The default model could not be brought back")
            finally:
                self.loading = None

    def _add(self, name: str, wanted: list[str]) -> None:
        beside = sum(count(on) for on in self.ready if on.name in wanted)
        # The old models stay usable while the new one downloads.
        folder = fetch(name, beside)
        check_folder(folder, beside)
        # Let go of them before loading, so that they never have to fit in memory together.
        with self.lock:
            self.ready = [on for on in self.ready if on.name in wanted]
            self.forget()
        gc.collect()
        self._put(prepare(name, folder))

    def _put(self, new: Ready) -> None:
        with self.lock:
            self.ready = [*self.ready, new]

    def find(self, name: str) -> Ready | None:
        return next((on for on in self.ready if on.name == name), None)

    def use(self, name: str) -> Ready:
        on = self.find(name)
        if on is None:
            raise NotOnStage(f"{name} is not loaded.")
        return on

    def forget(self) -> None:
        for clear in self._caches:
            clear()

    def remembered(self, fn: Callable) -> Callable:
        """Keep recent results, and never let two requests hook the same model at once.

        The wrapped function gets the loaded model in place of its name.
        """

        @lru_cache(maxsize=64)
        def cached(name: str, *args: Any):
            return fn(self.use(name), *args)

        self._caches.append(cached.cache_clear)

        @wraps(fn)
        def call(*args: Any):
            with self.lock:
                return cached(*args)

        return call


def count(on: Ready) -> int:
    """How many numbers the model is made of."""
    return sum(p.numel() for p in on.loaded.model.parameters())


def prepare(name: str, folder: Path) -> Ready:
    loaded = load_folder(folder, settings.device)
    model, tokenizer = loaded
    lines = REFERENCE.read_text(encoding="utf-8").splitlines()
    ids = [torch.tensor(tokenizer(s).input_ids, device=model.device) for s in lines]
    check(model, ids[0])
    return Ready(name, loaded, arch_of(model), ablation.mean_outputs(model, ids))


stage = Stage()
