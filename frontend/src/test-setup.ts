import { cleanup } from "@testing-library/react";
import { afterEach, beforeEach, vi } from "vitest";
import type {
  AttentionResult,
  BitsResult,
  CacheResult,
  CompareResult,
  DraftResult,
  HeadsResult,
  RunResult,
} from "./api/client";

/** Made-up numbers in the real shapes. The numbers themselves are tested in backend/tests. */
function model(
  path: string,
  body: { model: string; text: string; off: string[]; answer?: string | number },
) {
  const tokens = body.text.split(/(?= )/);
  if (path.endsWith("/run")) {
    const answer = String(body.answer ?? " blue");
    const after = body.off.length > 0 ? 0.24 : 0.45;
    const layers = Array.from({ length: body.model === GPT2 ? 13 : 31 }, (_, i) =>
      i < 10 ? 0.01 : after,
    );
    const next = [answer, " them", " the", " red"].map((text, i) => ({
      id: i,
      text,
      p: after / (i + 1),
    }));
    return {
      tokens,
      off: body.off,
      answer: { id: 0, text: answer, before: 0.45, after, layers },
      rival: { id: 3, text: " red", before: 0.1, after: 0.1, layers },
      next,
      next_before: next,
      mlp_share: layers.slice(1).map(() => tokens.map(() => 0.6)),
      guesses: layers.map((p, i) => tokens.map(() => ({ id: 0, text: i < 10 ? " a" : answer, p }))),
    } satisfies RunResult;
  }
  if (path.endsWith("/heads")) {
    const deep = body.model !== GPT2;
    const change = Array.from({ length: deep ? 30 : 12 }, () => Array<number>(12).fill(0));
    change[10][7] = 0.3;
    change[9][9] = -0.1;
    const to_word = tokens.length - 1;
    const stations = [
      { head: "10.7", change: 0.3, to_word, from_word: 1, share: 0.65 },
      { head: "9.9", change: -0.1, to_word, from_word: 0, share: 0.5 },
    ];
    if (body.off.length > 0) {
      change[11][2] = -0.2;
      stations.push({ head: "11.2", change: -0.2, to_word, from_word: 1, share: 0.4 });
    }
    // Late layers read the second word, early ones the third.
    const reads = change.map((_, layer) =>
      tokens.map((_, word) => (word === (layer < 9 ? 2 : 1) ? 0.1 : 0)),
    );
    return { base: 0.45, change, reads, stations } satisfies HeadsResult;
  }
  const row = tokens.map(() => 1 / tokens.length);
  const grid = Array.from({ length: 12 }, () => tokens.map(() => row));
  return { looks: grid, copies: grid } satisfies AttentionResult;
}

function compare(body: { models: string[]; text: string }) {
  const words = body.text.split(" ");
  return {
    says: [" Mary", " them"],
    next: [
      {
        text: " Mary",
        layers: [
          [0, 0.2, 0.45],
          [0.1, 0.3],
        ],
      },
      {
        text: " them",
        layers: [
          [0, 0.1, 0.2],
          [0.2, 0.6],
        ],
      },
      { text: " Reykjavik", layers: [null, [0, 0.05]] },
    ],
    words,
    chances: [
      words.map((_, i) => (i === 0 ? null : 0.2)),
      words.map((w, i) => (i === 0 ? null : w === "store," ? 0.9 : 0.3)),
    ],
  } satisfies CompareResult;
}

const cache = {
  text: " blue.",
  same: true,
  without: { seconds: [0.02, 0.04, 0.06], read: [6, 7, 8] },
  with_cache: { seconds: [0.02, 0.01, 0.01], read: [6, 1, 1] },
  cache_bytes: 6_340_000,
} satisfies CacheResult;

const draft = {
  length: 5,
  rounds: [
    { guesses: [" the", " deep", " red"], kept: 2, own: " blue" },
    { guesses: [" sea"], kept: 1, own: "." },
  ],
  same: true,
  seconds_alone: 1,
  seconds_together: 1.5,
} satisfies DraftResult;

const bits = {
  answer: " blue",
  places: 579,
  levels: [
    [32, 340e6, 1, 0.45, " blue sky"],
    [8, 85e6, 0.98, 0.44, " blue sky"],
    [3, 32e6, 0.29, 0.005, " the the"],
  ].map(([size, bytes, agrees, answer, text]) => ({
    bits: Number(size),
    bytes: Number(bytes),
    agrees: Number(agrees),
    answer: Number(answer),
    says: " blue",
    says_chance: Number(answer),
    text: String(text),
  })),
} satisfies BitsResult;

const GPT2 = "openai-community/gpt2";

beforeEach(() => {
  localStorage.clear();
  // jsdom knows the dialog element, but not how to open it.
  HTMLDialogElement.prototype.showModal = function () {
    this.open = true;
  };
  HTMLDialogElement.prototype.close = function () {
    this.open = false;
  };
  vi.stubGlobal("scrollTo", () => {});
  // No climb on its own, so that the tests decide when the 3D view plays.
  vi.stubGlobal("matchMedia", () => ({ matches: true }));
  vi.stubGlobal(
    "ResizeObserver",
    class {
      observe() {}
      disconnect() {}
    },
  );
  let names = [GPT2];
  let error: string | null = null;
  const health = () => ({
    device: "cpu",
    default_model: GPT2,
    loading: null,
    error,
    models: names.map((name) => ({
      name,
      label: name.split("/")[1],
      vocabulary: 50257,
      parameters: 1e8,
      ...(name === GPT2 ? { layers: 12, heads: 12 } : { layers: 30, heads: 9 }),
    })),
  });
  vi.stubGlobal("fetch", async (path: string, init?: RequestInit) => {
    const body = init && JSON.parse(String(init.body));
    if (path === "/api/model") {
      if (body.names.includes("bad/model"))
        error = "bad/model cannot be used: no safetensors weights.";
      else names = body.names;
      return Response.json({ names: body.names, health: health() });
    }
    if (path === "/api/speed/cache") return Response.json(cache);
    if (path === "/api/speed/bits") return Response.json(bits);
    if (path === "/api/speed/draft")
      return body.draft === "me/my-llm"
        ? Response.json({ detail: "different word pieces" }, { status: 400 })
        : Response.json(draft);
    if (path === "/api/compare") return Response.json(compare(body));
    return Response.json(body ? model(path, body) : health());
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});
