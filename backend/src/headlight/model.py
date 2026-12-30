"""Finds a model on Hugging Face or in a folder, and loads it with nothing wrapped around it.

Only weights in the safetensors format are read, and code that comes with a model is never run. So a
model from a stranger cannot do anything on this computer except produce numbers.
"""

import json
import re
from pathlib import Path
from typing import NamedTuple

import psutil
import torch
from httpx2 import TransportError
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import (
    GatedRepoError,
    HfHubHTTPError,
    LocalEntryNotFoundError,
    RepositoryNotFoundError,
)
from safetensors import safe_open
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from headlight.interp.arch import Unsupported, arch_of
from headlight.settings import settings

FILES = ["*.json", "*.txt", "*.model", "*.jinja", "*.safetensors"]
SKIP = ["*/*", "consolidated*"]


class CannotLoad(ValueError):
    """The model cannot be used. The message is shown to the user."""


class LoadedModel(NamedTuple):
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase


def clean_name(typed: str) -> str:
    """Accepts a name, a link to a model page, or a folder, also with quotes around it."""
    name = typed.strip().strip("\"'")
    name = re.sub(r"^https?://(www\.)?(huggingface\.co|hf\.co)/", "", name)
    if Path(name).expanduser().is_absolute():
        folder = Path(name).expanduser()
        if not (folder / "config.json").is_file():
            raise CannotLoad(f"There is no config.json in {folder}.")
        return str(folder)
    name = "/".join(name.strip("/").split("/")[:2])
    if not re.fullmatch(r"[\w.-]+(/[\w.-]+)?", name):
        raise CannotLoad(
            "Type a Hugging Face name, such as Qwen/Qwen2.5-0.5B, or the full path of a folder."
        )
    return name


def fetch(name: str, beside: int = 0) -> Path:
    """The folder with the model's files, downloaded first if needed.

    `beside` is the number of parameters of the models that stay loaded next to it.
    """
    if Path(name).is_absolute():
        return Path(name)
    try:
        info = HfApi().model_info(name, files_metadata=True)
        files = [f for f in info.siblings or [] if "/" not in f.rfilename]
        if not any(f.rfilename.endswith(".safetensors") for f in files):
            raise CannotLoad(f"{name} has no safetensors weights, the only format Headlight reads.")
        if info.safetensors:
            check_memory(info.safetensors.total, beside)
        return Path(snapshot_download(name, allow_patterns=FILES, ignore_patterns=SKIP))
    except GatedRepoError as error:
        raise CannotLoad(
            f"{name} is gated. Accept its terms on huggingface.co, then set HF_TOKEN and restart."
        ) from error
    except RepositoryNotFoundError as error:
        raise CannotLoad(
            f"Hugging Face has no public model called {name}. A private one needs HF_TOKEN."
        ) from error
    except (OSError, TransportError, HfHubHTTPError) as error:
        # No connection. It may have been downloaded earlier.
        try:
            return Path(
                snapshot_download(
                    name, allow_patterns=FILES, ignore_patterns=SKIP, local_files_only=True
                )
            )
        except LocalEntryNotFoundError:
            raise CannotLoad(f"Could not download {name}: {error}") from error


def count_parameters(folder: Path) -> int:
    total = 0
    for file in folder.glob("*.safetensors"):
        if file.name.startswith("consolidated"):
            continue
        with safe_open(file, framework="pt") as weights:
            for key in weights.keys():  # noqa: SIM118, this is not a dict
                total += torch.Size(weights.get_slice(key).get_shape()).numel()
    return total


def check_memory(parameters: int, beside: int = 0) -> None:
    # Four bytes for each number, and some room to work in.
    need, taken = (n * 4 * 1.25 for n in (parameters, beside))
    if settings.device == "cuda":
        room = torch.cuda.mem_get_info()[1]
    else:
        room = psutil.virtual_memory().total * 0.8
    if need + taken > room:
        other = f", next to the {taken / 1e9:.0f} GB of the other model" if beside else ""
        raise CannotLoad(
            f"This model has {parameters / 1e9:.1f} billion parameters and needs about "
            f"{need / 1e9:.0f} GB of memory{other}. This computer can give it {room / 1e9:.0f} GB."
        )


def check_folder(folder: Path, beside: int = 0) -> None:
    """Everything that can be known before the weights are read."""
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    if config.get("quantization_config"):
        raise CannotLoad("Quantized models are not supported. Use the original version.")
    if not any(folder.glob("*.safetensors")):
        raise CannotLoad("The folder has no .safetensors file, the only format Headlight reads.")
    check_memory(count_parameters(folder), beside)


def load(name: str = settings.model_name, device: str = settings.device) -> LoadedModel:
    folder = fetch(name)
    check_folder(folder)
    return load_folder(folder, device)


def load_folder(folder: Path, device: str) -> LoadedModel:
    try:
        # "eager" attention computes the attention pattern explicitly. The faster default
        # never materialises it, so there would be nothing to show.
        model = AutoModelForCausalLM.from_pretrained(
            folder,
            attn_implementation="eager",
            dtype=torch.float32,
            device_map=device,
            use_safetensors=True,
            trust_remote_code=False,
        )
        tokenizer = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
    except (ValueError, OSError, KeyError, ImportError, RuntimeError) as error:
        raise CannotLoad(f"Transformers could not open this model: {error}") from error
    model.eval()
    arch_of(model)
    return LoadedModel(model, tokenizer)


__all__ = ["CannotLoad", "LoadedModel", "Unsupported", "clean_name", "load"]
