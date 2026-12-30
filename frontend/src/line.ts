import type { HeadsResult, RunResult } from "./api/client";
import { shown } from "./format";

export const ANSWER = "#ffb454";
const RIVAL = "#7cc0ff";
export const PALE = "#e8ecf2";

export const guessColour = (token: string, run: RunResult) =>
  shown(token) === shown(run.answer.text)
    ? ANSWER
    : shown(token) === shown(run.rival.text)
      ? RIVAL
      : PALE;

/** One machine in the 3D view: a layer, or a few layers in a row that change little. */
export interface Stop {
  from: number;
  to: number;
  /** The layer that does most of its work. */
  main: number;
  /** The word it takes most from, for the word that comes next. A place in `words`. */
  reads?: number;
  /** The best guess after it. */
  guess: string;
  /** The chance of the answer before it and after it. */
  was: number;
  now: number;
}

/** Models cut long words into pieces. Here they are whole again, as lists of token places. */
export function words(tokens: string[]): number[][] {
  const found: number[][] = [];
  tokens.forEach((token, i) => {
    const glued = i > 0 && /^[\p{L}\p{N}]/u.test(token) && /[\p{L}\p{N}]$/u.test(tokens[i - 1]);
    if (glued) found[found.length - 1].push(i);
    else found.push([i]);
  });
  return found;
}

/**
 * The layers after which something clearly changed. The last one is always there.
 * A guess that lasts for several layers counts for more than one that is gone at once.
 */
export function turns({ guesses, answer }: RunResult, most = 6): number[] {
  const depth = guesses.length - 1;
  const best = guesses.map((words) => words[words.length - 1]);
  const scores = Array.from({ length: depth }, (_, layer) => {
    let score = 2 * Math.abs(answer.layers[layer + 1] - answer.layers[layer]);
    if (best[layer + 1].text !== best[layer].text && best[layer + 1].text.trim())
      for (let i = layer + 1; i <= depth && best[i].text === best[layer + 1].text; i++)
        score += best[i].p;
    return { layer, score };
  });
  return scores
    .slice(0, -1)
    .filter(({ score }) => score > 0.02)
    .sort((a, b) => b.score - a.score)
    .slice(0, most - 1)
    .map(({ layer }) => layer)
    .concat(depth - 1)
    .sort((a, b) => a - b);
}

/** The machines, from the first layer to the last, with none left out. */
export function line(ends: number[], run: RunResult, heads?: HeadsResult): Stop[] {
  const last = run.tokens.length - 1;
  const parts = words(run.tokens);
  const taken = (layer: number, word: number) =>
    parts[word].reduce((sum, token) => sum + (heads?.reads[layer]?.[token] ?? 0), 0);
  return ends.map((to, i) => {
    const from = i === 0 ? 0 : ends[i - 1] + 1;
    const layers = Array.from({ length: to - from + 1 }, (_, k) => from + k);
    // Heads rest on the first word when they have nothing to copy, so it says little.
    const totals = parts.map((_, word) =>
      word === 0 || word === parts.length - 1
        ? 0
        : layers.reduce((sum, layer) => sum + taken(layer, word), 0),
    );
    const top = Math.max(...totals);
    const reads = top > 0.005 ? totals.indexOf(top) : undefined;
    const work = layers.map((layer) => (reads === undefined ? 0 : taken(layer, reads)));
    return {
      from,
      to,
      main: Math.max(...work) > 0 ? layers[work.indexOf(Math.max(...work))] : to,
      reads,
      guess: run.guesses[to + 1][last].text,
      was: run.answer.layers[from],
      now: run.answer.layers[to + 1],
    };
  });
}

/** "Layer 9", or "Layers 0–4". */
export const layersOf = ({ from, to }: Stop) =>
  from === to ? `Layer ${to}` : `Layers ${from}–${to}`;
