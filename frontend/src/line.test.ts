import { expect, test } from "vitest";
import type { HeadsResult, RunResult } from "./api/client";
import { layersOf, line, turns, words } from "./line";
import { progress, spots } from "./scene";

/** The real numbers of GPT-2 for "When Mary and John went to the store, John gave a drink to". */
const BEST: [string, number][] = [
  ["destro", 0.74],
  ["get", 0.16],
  ["get", 0.16],
  ["be", 0.08],
  ["fill", 0.22],
  ["drink", 0.2],
  ["drink", 0.31],
  ["accompany", 0.27],
  ["the", 0.48],
  ["them", 0.84],
  ["them", 0.76],
  ["Mary", 0.61],
  ["Mary", 0.45],
];
const MARY = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.23, 0.61, 0.45];
const run = {
  tokens: ["When", " Mary", " lou", "vre", ",", " to"],
  answer: { text: " Mary", layers: MARY },
  rival: { text: " John" },
  guesses: BEST.map(([text, p]) => [{ id: 0, text, p }]).map((g) => [...Array(5).fill(g[0]), g[0]]),
} as unknown as RunResult;

test("a machine ends where something clearly changed", () => {
  expect(turns(run)).toEqual([4, 7, 8, 9, 10, 11]);
  expect(turns(run, 3)).toEqual([8, 10, 11]);
});

test("the machines cover every layer once and pass the chance on", () => {
  const stops = line(turns(run), run);
  expect(stops.map(layersOf)).toEqual([
    "Layers 0–4",
    "Layers 5–7",
    "Layer 8",
    "Layer 9",
    "Layer 10",
    "Layer 11",
  ]);
  for (const [i, stop] of stops.entries()) expect(stop.was).toBe(i ? stops[i - 1].now : MARY[0]);
  expect(stops.at(-1)?.now).toBe(0.45);
  // Nothing measured yet, so nothing is claimed.
  expect(stops[0].reads).toBeUndefined();
});

test("a machine reads whole words, and neither the first nor the last one", () => {
  expect(words(run.tokens)).toEqual([[0], [1], [2, 3], [4], [5]]);
  const reads = Array.from({ length: 12 }, () => [9, 0.05, 0.03, 0.03, 0, 9]);
  reads[2] = [9, 0.05, 0.2, 0.2, 0, 9];
  const [first] = line([4, 11], run, { reads } as unknown as HeadsResult);
  expect(first.reads).toBe(2);
  expect(first.main).toBe(2);
});

test("long sentences take a second shelf, and no two words share a place", () => {
  expect(spots(14, 6).rows).toBe(1);
  const long = spots(33, 6);
  expect(long.rows).toBe(3);
  expect(new Set(long.words.map(String)).size).toBe(33);
  expect(long.words[0][1]).toBeGreaterThan(long.words[32][1]);
});

test("a machine reads first, then lights up, then fills the glass", () => {
  expect(progress(2, 2)).toEqual({ pipe: 0, lamp: 0, glass: 0 });
  const half = progress(2.5, 2);
  expect(half.pipe).toBe(1);
  expect(half.glass).toBe(0);
  expect(progress(3, 2)).toEqual({ pipe: 1, lamp: 1, glass: 1 });
});
