# Decisions

Newest first. Each one says what was picked, why, and what would change it.

## Layers: the open layer sits beside the rows, not between them

Opening a layer between the rows closed another one above, and when the page was scrolled less than
that panel's height, the clicked row jumped. Scrolling code cannot fix that, because a page cannot
scroll above its top. Now the rows never move. On narrow screens the open layer is below all the rows.

## Speed lab: write the tricks by hand, and report what this computer really does

Hugging Face can do all three with one argument. Writing them out keeps each one readable, and
`test_speed.py` checks the text against Hugging Face's own `generate`. The end marker is never picked,
so that every run writes the same number of pieces.

Nothing runs until you press a button, because it keeps the model busy for seconds. Timings are not
remembered, so a second press measures again. Drafting is timed twice in turns and the better try
counts, because the two ways are often close. With GPT-2 and DistilGPT-2 on a CPU it saved nothing worth
naming, and the screen says that instead of hiding it.

Rounding is the simplest kind, one step size for each output, and the weights are still stored in 32
bits. So it shows the loss in quality only. A speed-up would need a separate 8-bit or 4-bit engine.

## Two models: compare words, not pieces

Every model cuts text differently, so piece 5 of one is not piece 5 of the other. Next words are matched
by their text. If the other model needs several pieces for a word, the app says so instead of showing
the chance of the first piece. Layers are lined up by how far through the model they are, because models
differ in depth. Head ablation stays on the map: heads of two models have nothing to do with each other.

At most two models are loaded. Asking for a new one names every model that should stay, and all others
make room first.

## 3D view: three.js for the picture, HTML for the words

The first 3D view was plain CSS. The factory needs pipes, light, shadows and glass, which CSS cannot draw,
so it uses three.js. The library loads only when the 3D view opens, so the other screens stay as light
as they were. Words, numbers and machine buttons are HTML on top of the picture: they stay sharp, work
with the Tab key and a screen reader, and tests can click them. Without WebGL they still work.

## Bring your own model: three layouts and a self-test, not a list of names

Any model with a known layout may try. `check.py` then rebuilds its output from the parts and refuses it
if the result differs. Granite, for example, looks like Llama but rescales its logits, and is caught.
Two models at most are loaded, so memory use stays predictable. Only safetensors, never remote code.

## Small project: few screens

Built: next word, logit lens, attention, head ablation, own sentences, shareable links. Left out on
purpose: activation patching, sparse autoencoder features, user accounts. A 3D view was left out at first
and added on Dec 28, 2026. The guessing game and the circuit map were removed on Dec 29, 2026, because the
layers and the 3D view already show the same things.

## "Off" is the mean over ordinary sentences, with the first word kept apart

Zero is a value later layers never see. The paper's average needs a template with matching words, so it
cannot work for a sentence someone types. The first word has its own average because GPT-2 treats it
very differently.

## Attention arcs show what is copied, not only where a head looks

Idle heads rest most of their attention on the first word but copy little from it. Weighting by the
length of the copied vector (Kobayashi et al. 2020) removes that. Plain attention is one click away.

## The published result is tested over six templates and both name orders

One template alone gave anything from 9% down to 16% up. The paper's 5% is an average too.

## One model lock and a small result cache

Hooks change the model while it runs, so two requests must never overlap. Repeated questions are
answered from memory.

## Reference library: TransformerLens 4, through `TransformerBridge`

`HookedTransformer`, the class most tutorials use, no longer exists in version 4. The bridge wraps the
real Hugging Face model instead of copying its weights into another one.

It is only the reference. The app's own numbers come from hand-written hooks in `interp/`, so the two
can disagree, and the tests are there to catch it.

## Tests run on a tiny random GPT-2 first

It has the same code path as the real model, needs no download and takes milliseconds. Its weights are
scaled up so that reading the wrong layer or forgetting the final layer norm gives a clearly different
answer. A few tests marked `weights` repeat the check on the real GPT-2.

## The address bar holds the run

Sentence, open layer and switched-off heads live in the link. That gives shareable links for free, and
there is no second copy of the state to keep in step.

## Left out until something needs it

Zustand (the address bar covers it so far), shadcn/ui (no complex controls yet), a chart library, and
Docker. All are in the original stack plan.

## Package name

The Python package is `headlight-app`, because `headlight` on PyPI is an unrelated database tool. The
import name and the repository name are still `headlight`.
