import { useState } from "react";
import { type RunResult, useAttention } from "../api/client";
import { list, percent, shown } from "../format";
import { toggleHeads } from "../search";
import { Trouble } from "./ModelPicker";
import { Header, Sentence, ServerStatus, useNumbers, useRun } from "./shared";

const sheetName = (layer: number) => (layer === -1 ? "Start" : `Layer ${layer}`);

export function LayerStack() {
  const { model, label, text, shape, circuit, layer: asked, off, update } = useRun();
  const { run, error } = useNumbers();
  const depth = shape?.layers ?? 12;
  // Three quarters of the way down, most models have started to settle on an answer.
  const layer = Math.min(asked ?? Math.floor(depth * 0.75), depth - 1);
  // From the sentence down to the answer. -1 is the sentence, before any layer.
  const sheets = Array.from({ length: depth + 1 }, (_, i) => i - 1);
  const colour = (token: string) =>
    token === run?.answer.text
      ? "text-layers-answer"
      : token === run?.rival.text
        ? "text-[#7cc0ff]"
        : "";
  const says = run?.next[0].text;
  const answer = shown(run?.answer.text ?? circuit?.answer ?? "");
  // While new numbers load, the old ones are still up. Only speak about the heads they belong to.
  const change = run && run.off.length > 0 ? run.answer : undefined;
  // Before the first layer there is no guess worth reading.
  const guessAt = (l: number) => (l < 0 ? undefined : run?.guesses[l + 1].at(-1));
  const open = guessAt(layer);
  return (
    <div className="min-h-screen bg-layers-ground font-layers text-layers-text">
      <div className="mx-auto max-w-[1280px] px-7 py-5">
        <Header />
        <main className="py-8">
          <Sentence
            word={says}
            colour={says === run?.answer.text ? "var(--color-layers-answer)" : undefined}
          />
          <h1 className="text-[38px] leading-tight font-bold">
            {change
              ? `${says === change.text ? "It still says" : `Now it says “${shown(says ?? "")}” instead of`} “${answer}”`
              : answer
                ? `Watch ${label} get to “${answer}”, layer by layer`
                : `Watch ${label} pick the next word, layer by layer`}
          </h1>
          <p role="status" className="mt-1 max-w-[70ch] text-[17px] text-white/75">
            {change
              ? `You switched off ${run && run.off.length > 1 ? "heads" : "head"} ${list(run?.off ?? [])}. “${answer}” went from ${percent(change.before)} to ${percent(change.after)}.`
              : "Each layer shows the model’s best guess so far. Click one to open it."}
          </p>
          {off.length > 0 && (
            <button
              type="button"
              className="min-h-11 font-semibold underline"
              onClick={() => update({ off: undefined })}
            >
              Switch all heads on
            </button>
          )}
          {!run && (
            <div className="mt-6 text-lg font-semibold">
              <Trouble>{error?.message ?? `Running "${text}"`}</Trouble>
            </div>
          )}
          {/* Rows never move: the open layer is beside them, not between them. */}
          <div className="mt-6 grid items-start gap-4 lg:min-h-screen lg:grid-cols-[320px_minmax(0,1fr)]">
            <ol>
              {sheets.map((l) => {
                const guess = guessAt(l);
                const current = l === layer;
                return (
                  <li key={l} id={`layer-${l}`}>
                    <button
                      type="button"
                      aria-label={sheetName(l)}
                      aria-pressed={current}
                      onClick={() => update({ layer: l, head: undefined, word: undefined })}
                      className={`flex min-h-11 w-full items-center gap-3 border-t border-white/15 px-4 text-left font-semibold ${current ? "bg-[#f1f4f8] text-[#1a1e26]" : "bg-[#232a35] hover:bg-[#2d3643]"}`}
                    >
                      <span className="w-16">{sheetName(l)}</span>
                      {/* The pale open row needs dark text, so its guess is not coloured. */}
                      <span
                        className={`min-w-0 flex-1 truncate font-layers-mono ${guess && !current ? colour(guess.text) : ""}`}
                      >
                        {guess && shown(guess.text)}
                      </span>
                      <span
                        aria-hidden="true"
                        className={`h-3 w-16 rounded-sm ${guess ? "bg-current/10" : ""}`}
                      >
                        {guess && (
                          <span
                            className={`block h-full rounded-sm bg-current ${current ? "" : colour(guess.text)}`}
                            style={{ width: `${guess.p * 100}%` }}
                          />
                        )}
                      </span>
                      <span className="w-10 text-right font-layers-mono text-sm">
                        {guess && percent(guess.p)}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ol>
            {/* Never taller than the screen, so changing layers never changes the page's height. */}
            <section
              aria-label={`${sheetName(layer)}, open`}
              className="rounded-lg bg-[#f1f4f8] px-6 pt-5 pb-7 text-[#1a1e26] max-lg:min-h-screen lg:sticky lg:top-4 lg:max-h-[calc(100vh-2rem)] lg:overflow-y-auto"
            >
              <div className="flex items-baseline justify-between gap-4">
                <h2 className="text-[28px] font-bold">{sheetName(layer)}</h2>
                {open && (
                  <p className="font-layers-mono text-lg font-semibold">
                    {shown(open.text)} {percent(open.p)}
                  </p>
                )}
              </div>
              {run && <Sheet key={`${model} ${text} ${layer}`} run={run} layer={layer} />}
            </section>
          </div>
        </main>
        <footer className="flex flex-wrap justify-between gap-4 text-white/75">
          <ServerStatus />
          {circuit?.source && (
            <a href={circuit.source.url} className="underline">
              Head jobs from {circuit.source.label}
            </a>
          )}
        </footer>
      </div>
    </div>
  );
}

const SIZE = 19;
const CHAR = SIZE * 0.6;
const GAP = 14;
const LINE = 190;

function Sheet({ run, layer }: { run: RunResult; layer: number }) {
  const { model, text, shape, off, groups, head: picked, word, update } = useRun();
  const all = Array.from({ length: shape?.heads ?? 12 }, (_, h) => h);
  const { heads, headsNow } = useNumbers();
  const effects = (headsNow ?? heads)?.change[layer];
  const base = (headsNow ?? heads)?.base ?? 0;
  const without = (h: number) => {
    if (!effects) return "...";
    const [from, to] = [percent(base), percent(base + effects[h])];
    return from === to ? "no change" : `${from} → ${to}`;
  };
  const known = (h: string) => groups.find((g) => g.heads.includes(h));
  const [view, setView] = useState<"copies" | "looks">("copies");
  const grid = useAttention({ model, text }, off, layer).data?.[view];

  // Start with a head that has a known job here, or else the one that matters most.
  const named = all.filter((h) => known(`${layer}.${h}`));
  const choices = named.length > 0 ? named : all;
  const strongest = effects
    ? choices.reduce((a, b) => (Math.abs(effects[b]) > Math.abs(effects[a]) ? b : a))
    : choices[0];
  const head = picked !== undefined && picked < all.length ? picked : strongest;
  const id = `${layer}.${head}`;
  const station = [...(heads?.stations ?? []), ...(headsNow?.stations ?? [])].find(
    (s) => s.head === id,
  );
  const last = run.tokens.length - 1;
  const at = Math.min(word ?? station?.to_word ?? last, last);
  const row = grid?.[head][at];
  // The address bar also remembers which head this word belongs to.
  const follow = (i: number) => update({ layer, head, word: i });
  const isOff = off.includes(id);

  let x = 10;
  const boxes = run.tokens.map((token, i) => {
    const guess = shown(run.guesses[layer + 1][i].text);
    const label = shown(token);
    const width = Math.max(label.length * CHAR, guess.length * 8.4) + 12;
    const box = { label, guess, x, width, middle: x + width / 2 };
    x += width + GAP;
    return box;
  });
  const full = x - GAP + 10;

  return (
    <>
      <div className="mt-3 overflow-x-auto">
        <svg
          viewBox={`0 0 ${full} 262`}
          style={{ width: full, maxWidth: full > 1500 ? undefined : "100%" }}
          className="block font-layers-mono"
          role="img"
          aria-label={
            row
              ? `Head ${id} at ${boxes[at].label}: ${boxes
                  .filter((_, i) => row[i] >= 0.05)
                  .map((b) => `${b.label} ${percent(row[boxes.indexOf(b)])}`)
                  .join(", ")}`
              : "The sentence"
          }
        >
          {row?.map((share, i) => {
            if (i === at || share < 0.03) return null;
            const a = boxes[at].middle;
            const b = boxes[i].middle;
            const top = LINE - 8 - Math.min(165, 40 + Math.abs(a - b) * 0.3);
            return (
              <path
                // biome-ignore lint/suspicious/noArrayIndexKey: words repeat, their place does not
                key={i}
                d={`M${a} ${LINE - 6}C${a} ${top},${b} ${top},${b} ${LINE - 6}`}
                fill="none"
                stroke={isOff ? "#8a93a3" : "var(--color-signal)"}
                strokeDasharray={isOff ? "2 7" : undefined}
                strokeWidth={1.5 + share * 11}
                strokeLinecap="round"
                opacity={0.35 + share * 0.65}
              />
            );
          })}
          {boxes.map((b, i) => (
            // biome-ignore lint/suspicious/noArrayIndexKey: words repeat, their place does not
            <g key={i}>
              <rect
                x={b.x}
                y={LINE}
                width={b.width}
                height={34}
                rx={3}
                fill={i === at ? "#1a1e26" : "#e1e7ef"}
              />
              <text
                x={b.middle}
                y={LINE + 23}
                textAnchor="middle"
                fontSize={SIZE}
                fontWeight={600}
                fill={i === at ? "#fff" : "#1a1e26"}
              >
                {b.label}
              </text>
              {layer >= 0 && (
                <text x={b.middle} y={LINE + 56} textAnchor="middle" fontSize={14} fill="#3d4655">
                  {b.guess}
                </text>
              )}
              {row && row[i] >= 0.05 && i !== at && (
                <text
                  x={b.middle}
                  y={LINE - 12}
                  textAnchor="middle"
                  fontSize={14}
                  fontWeight={600}
                  stroke="#f1f4f8"
                  strokeWidth={5}
                  paintOrder="stroke"
                  fill="#1a1e26"
                >
                  {percent(row[i])}
                </text>
              )}
              {/* biome-ignore lint/a11y/useSemanticElements: a button cannot live inside an SVG */}
              <rect
                role="button"
                tabIndex={0}
                aria-label={`Word ${i + 1}, ${b.label}`}
                aria-pressed={i === at}
                x={b.x}
                y={LINE}
                width={b.width}
                height={64}
                fill="transparent"
                className="cursor-pointer"
                onClick={() => follow(i)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" || e.key === " ") {
                    e.preventDefault();
                    follow(i);
                  }
                }}
              />
            </g>
          ))}
        </svg>
      </div>
      <p className="mt-1 text-[15px] text-[#3d4655]">
        {layer >= 0 &&
          "Under each word: what the model thinks comes next. Click a word to see what it copies from."}
      </p>
      {layer < 0 ? (
        <p className="mt-4 text-[17px]">
          Nothing has run yet. Every word only knows itself and its place.
        </p>
      ) : (
        <>
          <div className="mt-4 flex flex-wrap items-center gap-x-6 gap-y-2">
            <h3 className="text-xl font-bold">
              Head {id}
              {known(id) && `: ${known(id)?.job}`}
              {isOff && ", switched off"}
            </h3>
            <button
              type="button"
              aria-pressed={isOff}
              onClick={() => update({ off: toggleHeads(off, [id]) })}
              className="min-h-11 rounded bg-[#1a1e26] px-4 font-semibold text-white"
            >
              {isOff ? "Switch on" : "Switch off"}
            </button>
            <div className="flex rounded border border-[#1a1e26]">
              {(["copies", "looks"] as const).map((v) => (
                <button
                  key={v}
                  type="button"
                  aria-pressed={view === v}
                  onClick={() => setView(v)}
                  className={`min-h-11 px-4 font-semibold ${view === v ? "bg-[#1a1e26] text-white" : ""}`}
                >
                  {v === "copies" ? "Copies from" : "Looks at"}
                </button>
              ))}
            </div>
            {view === "looks" && (
              <p className="flex-1 basis-[260px] text-[15px]">
                Heads with nothing to do often rest on the first word.
              </p>
            )}
          </div>
          <ul className="mt-4 grid grid-cols-[repeat(auto-fit,minmax(86px,1fr))] gap-1.5">
            {all
              .map((h) => ({ h, name: `${layer}.${h}` }))
              .map(({ h, name }) => (
                <li key={name}>
                  <button
                    type="button"
                    aria-pressed={h === head}
                    aria-label={`Show head ${name}`}
                    onClick={() => update({ layer, head: h, word: undefined })}
                    className={`min-h-12 w-full rounded px-1.5 text-left ${h === head ? "bg-[#1a1e26] text-white" : known(name) ? "bg-[#c9dcd7]" : "bg-[#e1e7ef]"}`}
                  >
                    <span className="block font-layers-mono font-semibold">{name}</span>
                    <span className="block text-[13px]">
                      {off.includes(name) ? "off" : without(h)}
                    </span>
                  </button>
                </li>
              ))}
          </ul>
          <p className="mt-2 text-[15px] text-[#3d4655]">
            How likely “{shown(run.answer.text)}” is without that head.
            {named.length > 0 && " Green heads have a known job here."}
          </p>
        </>
      )}
    </>
  );
}
