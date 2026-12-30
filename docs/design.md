# Design

One app with a start page and four screens. They share one address bar, so a head you switch off in the layers is still
off in the 3D view, and copying the link copies what you see.

| Screen | Address | For |
|---|---|---|
| Start | `/` | What Headlight is, and which model to open: GPT-2 or your own. |
| Layers | `/layers` | One layer at a time, with every head. |
| 3D view | `/control` | Where the answer comes from, what each step does, and how sure the model is after it. |
| Compare | `/compare` | The same sentence on two models. |
| Speed | `/speed` | Three tricks that make models fast, each run by a button. |

Two earlier screens, Guess and the circuit map, were removed because they were not needed. Old links
with a sentence after `/` open the layers, and `/start` opens the start page.

## Where each screen gets its numbers

| Needs | Endpoint | Code |
|---|---|---|
| Next words, the guess at every layer, the answer with heads off | `/api/run` | `capture_residuals`, `logit_lens`, `heads_off` |
| Effect of all 144 heads, and where the strongest ones work | `/api/heads` | `answer_without`, `capture_attention` |
| How much each MLP writes | `/api/run` | `capture_writes` |
| Two models on one sentence | `/api/compare` | `compare.py` |
| The speed experiments | `/api/speed/cache`, `/draft`, `/bits` | `lab.py`, `speed/` |
| What each layer reads for the next word | `/api/heads` (`reads`) | `runs.py` |
| Arcs of one layer | `/api/attention` | `capture_attention` |

## The 3D view

A factory line. The sentence stands on a shelf, each machine takes a word from it through a pipe, and
the glass after the machine fills with the chance of the answer.

- **Machines:** at most six. Layers in a row that change little share one, so no layer is left out.
  `turns` in `line.ts` picks where a machine ends: where the chance of the answer jumps, or where a new
  best guess appears that lasts.
- **Pipes:** the word that the heads that help the answer copy most from. The first word is left out,
  because heads rest on it when they have nothing to copy.
- **Glasses:** the chance can go down as well as up, and often does in the last layer. Never write that
  every step helps.
- **It must not look like Layers.** A staircase with one step per layer was tried and dropped for that.
- `scene.ts` draws with three.js, which only this screen loads. All text is HTML on top of it, so it
  stays sharp and works without a mouse. If the browser cannot draw in 3D, the rest still works.

## Written for someone who has never heard of a language model

- Do not add explanations. If a label needs one, change the label. The start page is the one place
  that says what the app is.
- The same four short screen names, in the same place, on every screen.
- Show the sentence with its next word filled in, wherever there is room.
- Two technical words carry the app: layer and head. Heads are switched on and off, never "closed" or "ablated".
- Say what a group of heads does first, and its research name in small print.
- Show a change as "45% → 26%", not as points. Only the grid of all heads uses points.
- Layers are numbered from 0 everywhere, because head names such as 9.9 count that way.

## Rules

- Violet and dark gold are the first and the second model on `/compare` and `/speed`, and mean nothing else.
- One meaning per colour on every screen: orange is the answer, blue is the rival, green is information
  on the move.
- Every screen says at the bottom what "off" means: the head gives its average output.
- Give a head a job title only if a paper did. For every other head, say only what was measured.

## What the real GPT-2 says

Measured on Dec 25, 2026 with a throwaway script. "Off" means replaced by the average over 200 prompts
with three different names, the paper's method. The app averages over ordinary sentences instead, so
that it works for any prompt. There, Mary goes from 45% to 24% without the name movers.

| "Who gets the drink?" | Average logit difference, 200 prompts | Mary, this sentence | John, this sentence |
|---|---|---|---|
| All heads on | 2.90 | 45% | 6% |
| Name movers off | 2.78 (down 4%) | 26% | 5% |
| Name movers and backups off | 1.34 (down 54%) | 3% | 1% |

- The first drop matches [Wang et al. 2022](https://arxiv.org/abs/2211.00593), who report about 5%.
  `test_ablation.py` reproduces it.
- **The two measures tell different stories.** The gap between Mary and John barely moves, but Mary's own
  probability nearly halves, because other words such as "them" gain. Every result needs its measure
  named next to it.
- With the name movers off, Mary does not hold up in this sentence, and John does not catch up without
  the backups either, so the app writes its text from the real numbers.

| Sentence | Answer | Rival |
|---|---|---|
| The cat sat on the mat. The cat sat on the | mat 59% | floor 2% |
| The Louvre is a museum in | Paris 42% | London 1% |

"The Eiffel Tower is located in the city of" was tried first, but GPT-2 small gives Paris only 6% there,
barely ahead of London at 5%. The Louvre sentence replaces it.
