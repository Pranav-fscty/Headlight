# Headlight

Look inside a small language model while it runs. Type a sentence, see how GPT-2 arrives at the next
word, then switch parts of it off and watch the answer change.

![The 3D view: machines that read words and fill glasses](docs/3d-view.png)

Every number on screen comes from a real model running on your own machine. GPT-2 small is the
default, and you can load your own:

- **Next word:** what the model would say, and how sure it is.
- **Layer by layer:** what it would have said if it had stopped early (the logit lens).
- **Attention:** where each head looks, and what it actually copies.
- **Switch heads off:** one, a group, or any mix, and see the answer change.
- **3D view:** the model as a factory line. Every machine shows which word it reads and how much
  closer that brings the answer, or how much further away.
- **Two models side by side:** the same sentence on both, and where they differ.
- **Speed lab:** time the three tricks that make language models fast, on your own model.
- **What matters:** for any sentence, it switches off every head in turn and shows which ones help
  the answer and which ones hold it back.

Use the three examples or type your own sentence, up to 32 word pieces.

## Run it

1. Install [uv](https://docs.astral.sh/uv/getting-started/installation/), a small free tool that sets
   up Python for you. Then open a new terminal.

   ```sh
   # Windows
   winget install --id=astral-sh.uv -e

   # Mac and Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```

2. Get Headlight: click **Code**, then **Download ZIP** on this page and unpack it, or clone it:

   ```sh
   git clone https://github.com/Pranav-fscty/headlight
   ```

3. In the `headlight` folder, the one with `start.py` in it, run:

   ```sh
   uv run start.py
   ```

The page opens in your browser by itself. The first start downloads PyTorch and GPT-2 (about 550 MB),
so it takes a few minutes. After that it takes seconds. To stop Headlight, press Ctrl+C in the
terminal.

- **NVIDIA GPU:** run `uv run start.py --gpu` instead. This downloads a much larger PyTorch, once. If
  it does not find the GPU, update the NVIDIA driver first.
- **Mac:** needs an Apple chip (M1 or newer) and macOS 14 or newer.
- **Port 8000 in use:** Headlight takes the next free one and prints the address.

## Change it

The server is in `backend`, the page in `frontend`. The built page, `frontend/dist`, is part of the
repository, so only people who change the page need Node 22 or newer.

```sh
cd backend
uv sync --extra cpu        # with an NVIDIA GPU: uv sync --extra cu132
uv run --no-sync uvicorn headlight.main:app --reload
```

In a second terminal:

```sh
cd frontend
npm install
npm run dev                # opens on http://localhost:5173
```

Run `npm run build` when you are done, and commit `frontend/dist` with your change.

Keep `--no-sync` on every `uv run` in `backend`. Without it, uv replaces the PyTorch build you picked
with the default one. When you start the server this way, set the environment variable
`HEADLIGHT_DEVICE` to `cuda` to use the GPU.

## Check it

| Where | Command | What it checks |
|---|---|---|
| `backend` | `uv run --no-sync pytest` | Every number against Hugging Face or TransformerLens. Downloads GPT-2 (about 550 MB) the first time. |
| `backend` | `uv run --no-sync pytest -m "not weights"` | The same code on a tiny random GPT-2. No download, a few seconds. |
| `backend` | `uv run --no-sync ruff check .` and `uv run --no-sync pyright` | Style and types |
| `frontend` | `npm run check` and `npm test` | Style, types and the flow between screens |
| `frontend` | `npm run test:browser` | With the app running, in Chrome: a clicked layer stays where it is |

After changing the API, run `uv run --no-sync python -m headlight.openapi > ../frontend/openapi.json`
in `backend` (on Windows, use Git Bash for this one), then `npm run types` in `frontend`.

## Use your own model

Click **Model** at the top and type a Hugging Face name, paste a link, or give the full path of a folder
with a model you trained. The folder needs `config.json`, the tokenizer files and `.safetensors`
weights, which is what `save_pretrained` writes.

- **Works:** GPT-2, Pythia, and models built like Llama, such as SmolLM2, Qwen2.5 and Mistral.
- **Does not work:** GGUF and other quantized files, models behind an API, and unusual structures.
- **Self-test:** every model is taken apart and put together again when it loads. If the parts do not
  add up to its real output, Headlight refuses it instead of showing wrong numbers.
- **Safe to try:** code that comes with a model is never run, and pickle weights are never opened.
- **Speed:** the 3D view and the layers try every head. On a 4-core CPU, that took about 2 seconds for GPT-2 and 10 for
  Qwen2.5-0.5B.
- **Private or gated models:** set the environment variable `HF_TOKEN` before starting the server.

To start with another model, set `HEADLIGHT_MODEL_NAME`. Two models at most are loaded at a time, for
everyone who uses the server, and anyone who can open the page can load one. So keep it on your own computer, or add
accounts and limits before putting it on the internet.

## Compare two models

Open **Compare** at the top and pick the second one. Both have to fit in memory together.
You see what each would say next, how the chance of a word grows through the layers, and which words of
your sentence each one saw coming. Models cut text into different pieces, so the sentence is compared
word by word: a word in several pieces gets the product of their chances.

## Speed lab

Open **Speed** at the top. Each trick runs when you press its button, on the model and sentence you
picked. The code for each is one short file in `backend/src/headlight/speed/`.

| Trick | What you see | File |
|---|---|---|
| Remember earlier work (KV cache) | The time for every word piece, with and without it | `cache.py` |
| Let a small model draft (speculative decoding) | Which guesses the big model kept, and whether it saved time | `draft.py` |
| Round the numbers (quantization) | What the model still gets right at 8, 6, 4, 3 and 2 bits | `bits.py` |

- Drafting needs two sizes of one family, because both have to cut text into the same word pieces. The
  screen offers pairs that work.
- On a CPU, drafting often saves little or nothing. The screen says so when that happens.
- The rounding part only imitates the rounding, so it shows what gets lost, not what gets faster.
- Times change from run to run. Close other programs for steadier ones.

## Read the code

The interpretability code is about 300 lines in `backend/src/headlight/interp/`. A good order:

1. `hooks.py`: read the residual stream and the attention out of GPT-2.
2. `lens.py`: turn the stream after any layer into words.
3. `ablation.py`: replace what a head says with its average, and measure what changes.
4. `arch.py` and `check.py`: find the same parts in other models, and prove they were found right.

`runs.py` combines them into the three answers the app asks for.

## Is it right?

The hooks are checked against Hugging Face and TransformerLens. One test repeats a published result:
[Wang et al. 2022](https://arxiv.org/abs/2211.00593) found that switching off GPT-2's three "name
mover" heads lowers its preference for the right name by only about 5%, because backup heads take over.
Here it drops 6%, and 50% once the backups are off too.

Limits worth knowing:

- The named head groups and their jobs come from a study of GPT-2, so other models do not show them.
- In some models, such as Qwen, the guesses of the early layers are gibberish. That is what the logit
  lens gives there, not a bug.
- "Off" means mean ablation: the head gives its average output over the 40 sentences in
  `reference.txt`. Another average gives somewhat different numbers.
- Heads are measured one at a time. Heads that cover for each other look weak that way.
- In the 3D view, a machine "reads" the word that its helpful heads copy most from. That leaves out the
  first word, where heads rest when they have nothing to copy, and the MLP layers.
- Only attention heads can be switched off, not the MLP layers.

## Layout

```
start.py     Installs what is needed, starts the server and opens the page
backend/     FastAPI server, the interpretability code, and its reference tests
frontend/    React app: start page (/), layers (/layers), 3D view (/control),
             two models (/compare), speed lab (/speed)
tours/       The example sentences and the published heads behind them
docs/        Design and decisions
```
