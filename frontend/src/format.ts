export const percent = (p: number) =>
  p > 0 && p < 0.01 ? "<1%" : p > 0.99 && p < 1 ? ">99%" : `${Math.round(p * 100)}%`;

/** Tokens carry their leading space, and some are nothing but white space. */
export const shown = (token: string) => token.trim() || (token.includes("\n") ? "⏎" : "␣");

export function list(items: string[], most = 4): string {
  const cut = items.length > most;
  const some = cut ? items.slice(0, most - 1) : items;
  const last = cut ? `${items.length - some.length} more` : some.at(-1);
  const first = cut ? some : some.slice(0, -1);
  return first.length > 0 ? `${first.join(", ")} and ${last}` : (last ?? "");
}

export const sum = (values: number[]) => values.reduce((a, b) => a + b, 0);

export const seconds = (s: number) =>
  s < 1 ? `${Math.max(1, Math.round(s * 1000))} ms` : `${s.toFixed(1)} s`;

export function bytes(n: number): string {
  if (n >= 1e9) return `${(n / 1e9).toFixed(1)} GB`;
  return `${n >= 1e7 ? Math.round(n / 1e6) : (n / 1e6).toFixed(1)} MB`;
}
