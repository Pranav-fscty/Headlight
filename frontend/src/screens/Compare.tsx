import { Link } from "@tanstack/react-router";
import { type ReactNode, useState } from "react";
import {
  type CompareResult,
  loadedModel,
  useCompare,
  useHealth,
  useLoadModel,
} from "../api/client";
import { percent, shown } from "../format";
import { CLEAN } from "../search";
import { ModelPicker, SUGGESTED, shortName } from "./ModelPicker";
import { Header, Sentence, ServerStatus, useRun } from "./shared";

const COLOURS = ["var(--color-first)", "var(--color-second)"];
const BASE = "rounded border border-white/25 hover:border-white";

export function Compare() {
  const { model, versus, text, off } = useRun();
  // A model next to itself has nothing to show.
  const second = versus === model ? undefined : versus;
  const pair = second ? [model, second] : [model];
  const { data, error } = useCompare(pair, text);
  const short = pair.map(shortName);
  // Two folders can both be called "final".
  const labels = short[0] === short[1] ? pair : short;
  return (
    <div className="min-h-screen bg-layers-ground font-layers text-layers-text">
      <div className="mx-auto max-w-[1400px] px-7 py-5">
        <Header
          models={
            <>
              <ModelPicker className={BASE} beside={second} />
              <ModelPicker className={BASE} slot="versus" beside={model} />
            </>
          }
        />
        <main className="py-8">
          <Sentence />
          {data && second ? (
            <Result key={`${pair} ${text}`} data={data} labels={labels} pair={pair} />
          ) : (
            <>
              <h1 className="text-[40px] leading-tight font-bold tracking-tight">
                Put two models side by side
              </h1>
              <div className="mt-4 text-lg">
                {second ? (
                  <Waiting pair={pair}>{error?.message ?? `Running "${text}" on both`}</Waiting>
                ) : (
                  <Suggestions />
                )}
              </div>
            </>
          )}
        </main>
        <footer className="border-t border-white/15 pt-4 text-[15px]">
          {off.length > 0 && (
            <p>Every head is on in this comparison, also the ones you switched off elsewhere.</p>
          )}
          <ServerStatus />
        </footer>
      </div>
    </div>
  );
}

function Suggestions() {
  const { model, label, update } = useRun();
  const load = useLoadModel();
  return (
    <>
      <p>Both read the same sentence. Pick what {label} should be compared with.</p>
      <ul className="mt-5 flex flex-wrap gap-3">
        {SUGGESTED.filter((s) => s.name !== model).map((s) => (
          <li key={s.name}>
            <button
              type="button"
              onClick={() => {
                load.mutate([model, s.name]);
                update({ versus: s.name });
              }}
              className="min-h-16 rounded-lg border border-white/25 px-5 py-2 text-left hover:border-white"
            >
              <span className="block font-bold">{shortName(s.name)}</span>
              <span className="block text-[15px] text-white/65">{s.note}</span>
            </button>
          </li>
        ))}
      </ul>
      <p className="mt-5">Or use your own, with “Pick the second model” at the top.</p>
    </>
  );
}

/** Why there is nothing to compare yet, and what to do about it. */
function Waiting({ pair, children }: { pair: string[]; children: string }) {
  const { data: health, isPending } = useHealth();
  const load = useLoadModel();
  if (isPending) return <p role="status">Looking for the model server.</p>;
  if (!health)
    return <p role="status">The model server is not running. The README shows how to start it.</p>;
  if (health.loading)
    return (
      <p role="status">
        Loading {shortName(health.loading)}. The first time, it also has to download.
      </p>
    );
  const missing = pair.filter((name) => !loadedModel(health, name));
  if (missing.length === 0) return <p role="status">{children}</p>;
  const names = missing.map(shortName).join(" and ");
  return (
    <div role="status">
      <p>
        {load.error?.message ??
          health.error ??
          `${names} still ${missing.length > 1 ? "have" : "has"} to load.`}
      </p>
      <button
        type="button"
        onClick={() => load.mutate(pair)}
        className="mt-4 min-h-11 rounded bg-layers-answer px-5 font-bold text-[#14171d]"
      >
        Load {names}
      </button>
    </div>
  );
}

interface ResultProps {
  data: CompareResult;
  labels: string[];
}

function Result({ data, labels, pair }: ResultProps & { pair: string[] }) {
  const [picked, setPicked] = useState(0);
  const [first, second] = data.says;
  const own = data.says.map(
    (word, m) => data.next.find((w) => w.text === word)?.layers[m]?.at(-1) ?? 0,
  );
  const agree = first === second;
  return (
    <>
      <h1 className="text-[40px] leading-tight font-bold tracking-tight text-balance">
        {agree
          ? `Both say “${shown(first)}”`
          : `${labels[0]} says “${shown(first)}”, ${labels[1]} says “${shown(second)}”`}
      </h1>
      <p className="mt-1 text-lg">
        {labels[0]} is {percent(own[0])} sure, {labels[1]} {percent(own[1])}.
      </p>
      <ul aria-label="Colours" className="mt-4 flex flex-wrap gap-x-8 gap-y-2">
        {labels.map((label, m) => (
          <li key={pair[m]} className="flex items-center gap-2 font-bold">
            <Dot model={m} />
            {label}
            <OpenLayers name={pair[m]} other={pair[1 - m]} label={label} />
          </li>
        ))}
      </ul>
      <div className="mt-8 grid items-start gap-5 lg:grid-cols-2">
        <NextWords data={data} labels={labels} picked={picked} pick={setPicked} />
        <Depth word={data.next[picked]} labels={labels} />
      </div>
      <Foresight data={data} labels={labels} />
    </>
  );
}

function OpenLayers({ name, other, label }: { name: string; other: string; label: string }) {
  const fallback = useHealth().data?.default_model;
  return (
    <Link
      to="/layers"
      // The other model stays in the link, so that coming back shows the same pair.
      search={(old) => ({
        ...old,
        ...CLEAN,
        model: name === fallback ? undefined : name,
        versus: other,
      })}
      className="py-2.5 font-normal underline"
      aria-label={`Open the layers of ${label}`}
    >
      See its layers
    </Link>
  );
}

function Dot({ model }: { model: number }) {
  return (
    <span
      aria-hidden="true"
      className="size-3.5 shrink-0 rounded-full"
      style={{ background: COLOURS[model] }}
    />
  );
}

function Section({ title, note, children }: { title: string; note: string; children: ReactNode }) {
  return (
    <section className="rounded-lg bg-[#171c25] p-5">
      <h2 className="text-2xl font-bold">{title}</h2>
      <p className="mt-1 max-w-[64ch] text-[15px]">{note}</p>
      {children}
    </section>
  );
}

function NextWords({
  data,
  labels,
  picked,
  pick,
}: ResultProps & { picked: number; pick: (i: number) => void }) {
  return (
    <Section
      title="What comes next"
      note="The first choices of both models, and how likely each one finds them. Click a word to follow it."
    >
      <ul className="mt-3">
        {data.next.map((w, i) => (
          <li key={w.text}>
            <button
              type="button"
              aria-pressed={i === picked}
              onClick={() => pick(i)}
              className={`grid w-full grid-cols-[11ch_1fr] items-center gap-4 border-t border-white/15 px-2 py-2 text-left ${i === picked ? "bg-white/10" : "hover:bg-white/5"}`}
            >
              <span className="truncate font-layers-mono text-lg font-bold">{shown(w.text)}</span>
              <span className="grid gap-0.5">
                {w.layers.map((layers, m) => {
                  const p = layers?.at(-1);
                  return (
                    <span key={labels[m]} className="flex items-center gap-2 text-sm">
                      <span className="sr-only">{labels[m]}: </span>
                      {p !== undefined && (
                        <span
                          aria-hidden="true"
                          className="h-3 min-w-0.5 rounded-r"
                          style={{ width: `${p * 82}%`, background: COLOURS[m] }}
                        />
                      )}
                      {p === undefined ? "needs several pieces for this word" : percent(p)}
                    </span>
                  );
                })}
              </span>
            </button>
          </li>
        ))}
      </ul>
    </Section>
  );
}

const WIDE = 620;
const HIGH = 300;
const PLOT = { left: 46, right: 590, top: 16, bottom: 262 };
const across = (share: number) => PLOT.left + share * (PLOT.right - PLOT.left);
const up = (p: number) => PLOT.bottom - p * (PLOT.bottom - PLOT.top);

/** Models differ in depth, so both run from their first layer to their last over the same width. */
function Depth({ word, labels }: { word: CompareResult["next"][number]; labels: string[] }) {
  const [at, setAt] = useState(1);
  const name = shown(word.text);
  return (
    <Section
      title={`On the way to “${name}”`}
      note={`The chance of ${name} if the model stopped early. Left is the input, right is the last layer.`}
    >
      <svg
        viewBox={`0 0 ${WIDE} ${HIGH}`}
        className="mt-3 block w-full"
        role="img"
        aria-label={`Chance of ${name} through the layers. The slider below reads it out.`}
        onPointerMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect();
          const x = ((event.clientX - box.left) / box.width) * WIDE;
          const share = (x - PLOT.left) / (PLOT.right - PLOT.left);
          setAt(Math.round(Math.max(0, Math.min(1, share)) * 100) / 100);
        }}
      >
        {[0, 0.5, 1].map((p) => (
          <g key={p}>
            <path d={`M${PLOT.left} ${up(p)}H${PLOT.right}`} stroke="#2b3340" />
            <text
              x={PLOT.left - 8}
              y={up(p) + 5}
              textAnchor="end"
              className="fill-white/65 text-sm"
            >
              {percent(p)}
            </text>
          </g>
        ))}
        <text x={PLOT.left} y={HIGH - 14} className="fill-white/65 text-sm">
          input
        </text>
        <text x={PLOT.right} y={HIGH - 14} textAnchor="end" className="fill-white/65 text-sm">
          last layer
        </text>
        <path d={`M${across(at)} ${PLOT.top}V${PLOT.bottom}`} stroke="#8a93a3" />
        {word.layers.map((layers, m) => {
          if (!layers) return null;
          const depth = layers.length - 1;
          const i = Math.round(at * depth);
          return (
            <g key={labels[m]}>
              <path
                d={`M${layers.map((p, l) => `${across(l / depth).toFixed(1)} ${up(p).toFixed(1)}`).join("L")}`}
                fill="none"
                stroke={COLOURS[m]}
                strokeWidth={2.5}
                strokeLinejoin="round"
                strokeLinecap="round"
              />
              <circle
                cx={across(i / depth)}
                cy={up(layers[i])}
                r={6}
                fill={COLOURS[m]}
                stroke="var(--color-layers-ground)"
                strokeWidth={2}
              />
            </g>
          );
        })}
      </svg>
      <input
        type="range"
        min={0}
        max={100}
        value={Math.round(at * 100)}
        onChange={(event) => setAt(Number(event.target.value) / 100)}
        aria-label="How far through the layers"
        className="mt-1 h-8 w-full accent-layers-answer"
      />
      <ul role="status" className="mt-1 grid gap-1">
        {word.layers.map((layers, m) => {
          const i = layers ? Math.round(at * (layers.length - 1)) : 0;
          return (
            <li key={labels[m]} className="flex items-center gap-2">
              <Dot model={m} />
              {layers
                ? `${labels[m]}, ${i === 0 ? "input" : `after ${i} of ${layers.length - 1} layers`}: ${percent(layers[i])}`
                : `${labels[m]} needs several pieces for this word, so it has no single line.`}
            </li>
          );
        })}
      </ul>
    </Section>
  );
}

/** The sentence itself: how well did each model see every word coming? */
function Foresight({ data, labels }: ResultProps) {
  const rows = data.words.flatMap((word, i) => {
    const [a, b] = data.chances.map((own) => own[i]);
    return a === null || b === null ? [] : [{ i, word, a, b }];
  });
  if (rows.length === 0) return null;
  const widest = rows.reduce((x, y) => (Math.abs(y.a - y.b) > Math.abs(x.a - x.b) ? y : x));
  return (
    <div className="mt-5">
      <Section
        title="Which words did they see coming?"
        note="The chance each model gave to the next word of your sentence, having read only the words before it. The first word has nothing before it, so it is left out."
      >
        <p className="mt-3 font-semibold">
          They differ most at “{widest.word}”: {labels[0]} gave it {percent(widest.a)}, {labels[1]}{" "}
          {percent(widest.b)}.
        </p>
        <table className="mt-3 w-full max-w-[1000px]">
          <thead>
            <tr className="text-left text-sm">
              <th className="min-w-[8ch] py-1 font-semibold">Word</th>
              <th className="w-full" aria-label="Both chances on one scale">
                <span className="flex justify-between px-2 font-normal text-white/65">
                  <span>0%</span>
                  <span>50%</span>
                  <span>100%</span>
                </span>
              </th>
              {labels.map((label) => (
                <th key={label} className="max-w-[14ch] truncate pl-4 text-right font-semibold">
                  {label}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {rows.map(({ i, word, a, b }) => (
              <tr
                key={i}
                title={`${word}: ${labels[0]} ${percent(a)}, ${labels[1]} ${percent(b)}`}
                className={`border-t border-white/15 hover:bg-white/5 ${i === widest.i ? "font-bold" : ""}`}
              >
                <th scope="row" className="max-w-[16ch] truncate py-1 text-left font-layers-mono">
                  {word}
                </th>
                <td aria-hidden="true" className="px-2">
                  <span className="relative block h-6">
                    <span
                      className="absolute top-1/2 h-0.5 -translate-y-1/2 bg-white/30"
                      style={{
                        left: `${Math.min(a, b) * 100}%`,
                        width: `${Math.abs(a - b) * 100}%`,
                      }}
                    />
                    {[a, b].map((p, m) => (
                      <span
                        key={labels[m]}
                        className={`absolute size-3.5 -translate-1/2 rounded-full border-2 border-[#171c25] ${m === 0 ? "top-[35%]" : "top-[65%]"}`}
                        style={{ left: `${p * 100}%`, background: COLOURS[m] }}
                      />
                    ))}
                  </span>
                </td>
                <td className="pl-4 text-right font-layers-mono">{percent(a)}</td>
                <td className="pl-4 text-right font-layers-mono">{percent(b)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </Section>
    </div>
  );
}
