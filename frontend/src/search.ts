import { TOURS } from "./tours";

/**
 * What the address bar holds. All screens share it, so a head you switch off in the layers is
 * still off in the 3D view, and copying the link copies exactly what you see.
 */
export interface RunSearch {
  /** Name or folder of the model. Missing means the default one. */
  model?: string;
  /** The second model, on the screen that compares two. */
  versus?: string;
  tour?: string;
  /** Your own sentence. It wins over the tour. */
  text?: string;
  /** Open sheet in the layer stack. -1 is the input, before layer 0. */
  layer?: number;
  /** The head you picked in that layer. */
  head?: number;
  /** The word you follow, counted from 0. */
  word?: number;
  /** Heads that are switched off, such as ["9.9", "10.0"]. */
  off?: string[];
}

const HEAD = /^\d{1,3}\.\d{1,3}$/;

/** Drops anything that does not make sense instead of failing on a mistyped link. */
export function validateSearch(raw: Record<string, unknown>): RunSearch {
  const search: RunSearch = {};
  if (TOURS.some((t) => t.id === raw.tour)) search.tour = raw.tour as string;
  const model = String(raw.model ?? "").trim();
  if (model) search.model = model.slice(0, 500);
  const versus = String(raw.versus ?? "").trim();
  if (versus) search.versus = versus.slice(0, 500);
  const text = String(raw.text ?? "").trim();
  if (text) search.text = text.slice(0, 400);
  const layer = Number(raw.layer);
  if (raw.layer !== undefined && Number.isInteger(layer) && layer >= -1 && layer < 1000)
    search.layer = layer;
  const small = (value: unknown) => (/^\d{1,3}$/.test(String(value)) ? Number(value) : undefined);
  // A head without its layer could be any head.
  if (search.layer !== undefined && small(raw.head) !== undefined) search.head = small(raw.head);
  if (small(raw.word) !== undefined) search.word = small(raw.word);
  const off = (Array.isArray(raw.off) ? raw.off.join(",") : String(raw.off ?? "")).split(",");
  const heads = [...new Set(off.filter((h) => HEAD.test(h)))];
  if (heads.length > 0) search.off = heads;
  return search;
}

/** Everything that belongs to one sentence on one model. A new one starts clean. */
export const CLEAN: RunSearch = {
  layer: undefined,
  head: undefined,
  word: undefined,
  off: undefined,
};

/** Plain, readable links: ?tour=drink&off=9.9,10.0 */
export function parseSearch(text: string): Record<string, unknown> {
  return Object.fromEntries(new URLSearchParams(text));
}

export function stringifySearch(search: Record<string, unknown>): string {
  const pairs = Object.entries(search).filter(([, v]) => v !== undefined);
  const text = pairs
    .map(([k, v]) => `${k}=${Array.isArray(v) ? v.join(",") : encodeURIComponent(String(v))}`)
    .join("&");
  return text ? `?${text}` : "";
}

/** Switches a whole group off, or back on if all of it was already off. */
export function toggleHeads(off: string[], heads: string[]): string[] | undefined {
  const allOff = heads.every((h) => off.includes(h));
  const rest = off.filter((h) => !heads.includes(h));
  const next = allOff ? rest : [...rest, ...heads];
  return next.length > 0 ? next : undefined;
}
