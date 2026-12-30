import { Link } from "@tanstack/react-router";
import { lazy, type ReactNode, Suspense, useEffect, useState } from "react";
import { type HeadsResult, type RunResult, useModelRun } from "../api/client";
import { list, percent, shown } from "../format";
import { guessColour, layersOf, line, type Stop, turns, words } from "../line";
import { toggleHeads } from "../search";
import { Trouble } from "./ModelPicker";
import { Header, ServerStatus, useNumbers, useRun } from "./shared";

/** Loaded on its own, because the other screens need no 3D. */
const Factory = lazy(() => import("./Factory"));

const SIGNAL = "#35c79a";
const PALE = "#e8ecf2";
const QUIET = "#2b3340";

export function ControlRoom() {
  const { model, text, label } = useRun();
  const { run, error } = useNumbers();
  return (
    <div className="min-h-screen bg-layers-ground font-layers text-layers-text">
      <div className="mx-auto max-w-[1400px] px-7 py-5">
        <Header />
        <main className="py-6">
          {run ? (
            <Tour key={`${model} ${text}`} run={run} />
          ) : (
            <>
              <h1 className="text-[34px] leading-tight font-bold">
                How {label} finds the next word
              </h1>
              <div className="mt-4 text-lg font-semibold">
                <Trouble>{error?.message ?? `Running "${text}"`}</Trouble>
              </div>
            </>
          )}
        </main>
        <footer className="text-white/75">
          <ServerStatus />
        </footer>
      </div>
    </div>
  );
}

/** The head that helps the answer most in a layer, or else the one with the largest effect. */
function best(change: number[]): number {
  const lowest = Math.min(...change);
  return change.indexOf(lowest < 0 ? lowest : Math.max(...change));
}

const still = () =>
  typeof window.matchMedia !== "function" ||
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function Tour({ run }: { run: RunResult }) {
  const { model, text, label, circuit, layer: asked, head: picked, off, update } = useRun();
  const { heads: before, headsNow, error } = useNumbers();
  const heads = headsNow ?? before;
  // The machines stay the same when heads are switched off, so that you can see what changed.
  const whole = useModelRun({ model, text }, [], circuit?.answer, circuit?.rival).data ?? run;
  const stops = line(turns(whole), run, heads);
  const names = words(run.tokens).map((part) => part.map((i) => run.tokens[i]).join(""));
  const depth = run.guesses.length - 1;
  const [reduced] = useState(still);
  // Pressing Play asks for movement, even on a computer that has animations switched off.
  const [wanted, setWanted] = useState(false);
  const calm = reduced && !wanted;
  /** The step while it plays. Otherwise the address bar says where we are. */
  const [play, setPlay] = useState<number | undefined>(() =>
    asked === undefined && !calm ? 0 : undefined,
  );
  const open = stops.findIndex(({ to }) => (asked ?? depth) <= to);
  const step = Math.min(
    play ?? (asked === -1 ? 0 : (open < 0 ? stops.length - 1 : open) + 1),
    stops.length,
  );
  const ready = heads !== undefined || error !== null;

  useEffect(() => {
    // The line waits until the heads have been measured, because that says what each machine reads.
    if (play === undefined || !ready) return;
    const timer = setTimeout(
      () => setPlay(play < stops.length ? play + 1 : undefined),
      play === 0 ? 900 : 2600,
    );
    return () => clearTimeout(timer);
  }, [play, ready, stops.length]);

  const stop: Stop | undefined = stops[step - 1];
  const layer = !stop
    ? -1
    : play === undefined && asked !== undefined && asked >= stop.from && asked <= stop.to
      ? asked
      : stop.main;
  const effects = heads?.change[layer];
  const chosen = play === undefined ? picked : undefined;
  const head =
    effects && (chosen !== undefined && chosen < effects.length ? chosen : best(effects));
  const id = head === undefined ? undefined : `${layer}.${head}`;

  const go = (to: number) => {
    setPlay(undefined);
    update({ layer: to === 0 ? -1 : stops[to - 1].main, head: undefined, word: undefined });
  };
  const answer = shown(run.answer.text);
  const reads =
    stop &&
    layersOf(stop) +
      (stop.reads === undefined
        ? ""
        : ` ${stop.from === stop.to ? "reads" : "read"} “${shown(names[stop.reads])}”`);
  const [was, now] = [stop?.was ?? 0, stop?.now ?? 0].map((p) =>
    percent(p).replace("<", "under ").replace(">", "over "),
  );
  const moves =
    was === now
      ? `“${answer}” stays ${now.includes(" ") ? "" : "at "}${now}.`
      : `“${answer}” goes from ${was} to ${now}.`;
  const last = step === stops.length;

  return (
    <>
      <h1 className="text-[34px] leading-tight font-bold text-balance">
        {!stop ? "A sentence goes in" : last ? `${label} says “${shown(run.next[0].text)}”` : reads}
      </h1>
      <p
        role="status"
        aria-live={play === undefined ? "polite" : "off"}
        className="mt-1 min-h-7 text-[19px] text-white/80"
      >
        {!heads
          ? (error?.message ?? "Finding out which words matter.")
          : !stop
            ? `${depth} layers look for its next word.`
            : last
              ? `${reads}. ${moves}`
              : `Best guess now: “${shown(stop.guess)}”. ${moves}`}
      </p>
      <div className="mt-3 flex items-center gap-5">
        <button
          type="button"
          className="min-h-12 min-w-36 rounded-full bg-layers-answer px-6 text-lg font-bold text-[#14171d]"
          onClick={() => {
            if (play === undefined) {
              setWanted(true);
              setPlay(0);
            } else go(step);
          }}
        >
          {play === undefined ? "▶ Play" : "Pause"}
        </button>
        <span className="font-semibold">Start</span>
        <input
          type="range"
          min={0}
          max={stops.length}
          value={step}
          aria-label="Step"
          aria-valuetext={stop ? layersOf(stop) : "Start"}
          onChange={(e) => go(Number(e.target.value))}
          className="h-11 min-w-0 flex-1 accent-layers-answer"
        />
        <span className="font-semibold">Answer</span>
      </div>
      <div className="mt-4">
        <Suspense fallback={<div className="h-[560px]" />}>
          <Factory run={run} stops={stops} step={step} go={go} calm={calm} />
        </Suspense>
      </div>
      <p className="mt-2 flex items-center justify-center gap-2 text-white/80">
        <span className="h-4 w-2.5 rounded-sm bg-layers-answer" />
        chance of “{answer}” after each step
      </p>
      <div className="mt-5 grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_360px]">
        <Heads
          run={run}
          heads={heads}
          layer={layer}
          head={head}
          pick={(h) => {
            setPlay(undefined);
            update({ layer, head: h, word: undefined });
          }}
          toggle={() => {
            if (!id) return;
            setPlay(undefined);
            update({ off: toggleHeads(off, [id]), layer, head });
          }}
        />
        <Answer run={run} />
      </div>
    </>
  );
}

function Panel({ title, children }: { title: string; children: ReactNode }) {
  return (
    <section className="rounded-lg bg-[#171c25] p-5">
      <h2 className="text-xl font-bold">{title}</h2>
      {children}
    </section>
  );
}

function Bar({ name, p, colour }: { name: string; p: number; colour: string }) {
  return (
    <li className="grid grid-cols-[13ch_1fr_4ch] items-center gap-3">
      <span className="truncate">{name}</span>
      <span className="h-4 rounded-sm bg-white/10">
        <span
          className="block h-full rounded-sm transition-[width]"
          style={{ width: `${p * 100}%`, background: colour }}
        />
      </span>
      <span className="text-right font-layers-mono font-semibold">{percent(p)}</span>
    </li>
  );
}

interface HeadsProps {
  run: RunResult;
  heads?: HeadsResult;
  layer: number;
  head?: number;
  pick: (head: number) => void;
  toggle: () => void;
}

/** The heads of one layer as lamps, and what the picked one does for the answer. */
function Heads({ run, heads, layer, head, pick, toggle }: HeadsProps) {
  const { off, groups } = useRun();
  const answer = shown(run.answer.text);
  const change = heads?.change[layer];
  if (!heads || !change || head === undefined)
    return (
      <Panel title="Heads">
        <p className="mt-2 text-white/80">
          {layer < 0 ? "No layer has started yet." : "Trying every head."}
        </p>
      </Panel>
    );
  const most = Math.max(0.02, ...heads.change.flat().map(Math.abs));
  const id = `${layer}.${head}`;
  const closed = off.includes(id);
  const job = groups.find((g) => g.heads.includes(id))?.job;
  return (
    <Panel title={`Layer ${layer} has ${change.length} heads`}>
      <ul className="mt-3 flex flex-wrap gap-2">
        {change.map((c, h) => {
          const name = `${layer}.${h}`;
          const isOff = off.includes(name);
          const strength = Math.round(Math.min(1, Math.abs(c) / most) * 100);
          return (
            <li key={name}>
              <button
                type="button"
                aria-label={`Head ${name}${isOff ? ", off" : ""}`}
                aria-pressed={h === head}
                onClick={() => pick(h)}
                className={`grid size-11 place-items-center rounded-full font-layers-mono font-semibold ${h === head ? "outline-3 outline-offset-2 outline-white" : "hover:outline-2 hover:outline-white/50"}`}
                style={{
                  background: isOff
                    ? "transparent"
                    : `color-mix(in oklab, ${c < 0 ? SIGNAL : PALE} ${strength}%, ${QUIET})`,
                  boxShadow: isOff ? "inset 0 0 0 2px #6b778c" : undefined,
                  color: !isOff && strength > 45 ? "#14171d" : PALE,
                }}
              >
                {isOff ? "×" : h}
              </button>
            </li>
          );
        })}
      </ul>
      <ul className="mt-3 flex flex-wrap gap-x-5 text-[15px] text-white/80">
        <Swatch colour={SIGNAL}>helps “{answer}”</Swatch>
        <Swatch colour={PALE}>holds it back</Swatch>
      </ul>
      <div className="mt-4 border-t border-white/15 pt-4">
        <h3 className="text-lg font-bold">
          Head {id}
          {job && `: ${job}`}
        </h3>
        <ul className="mt-2 grid max-w-[560px] gap-1.5">
          {closed ? (
            <Bar
              name={`“${answer}” now`}
              p={run.answer.after}
              colour="var(--color-layers-answer)"
            />
          ) : (
            <>
              <Bar
                name={`“${answer}” with it`}
                p={heads.base}
                colour="var(--color-layers-answer)"
              />
              <Bar
                name="Without it"
                p={Math.max(0, heads.base + change[head])}
                colour="var(--color-layers-answer)"
              />
            </>
          )}
        </ul>
        <div className="mt-4 flex flex-wrap items-center gap-5">
          <button
            type="button"
            aria-pressed={closed}
            onClick={toggle}
            className="min-h-11 rounded bg-white px-5 font-semibold text-[#1a1e26]"
          >
            {closed ? "Switch on" : "Switch off"}
          </button>
          <Link
            to="/layers"
            search={(old) => ({ ...old, layer, head, word: undefined })}
            className="py-2.5 underline"
          >
            Open layer {layer}
          </Link>
        </div>
      </div>
    </Panel>
  );
}

function Swatch({ colour, children }: { colour: string; children: ReactNode }) {
  return (
    <li className="flex items-center gap-2">
      <span className="size-3.5 shrink-0 rounded-full" style={{ background: colour }} />
      <span>{children}</span>
    </li>
  );
}

function Answer({ run }: { run: RunResult }) {
  const { off, update } = useRun();
  const { text, before, after } = run.answer;
  return (
    <Panel title="What it says next">
      <ul className="mt-3 grid gap-1.5">
        {run.next.slice(0, 5).map((w) => (
          <Bar key={w.id} name={shown(w.text)} p={w.p} colour={guessColour(w.text, run)} />
        ))}
      </ul>
      {run.off.length > 0 && (
        <p role="status" className="mt-4">
          {run.off.length > 1 ? "Heads" : "Head"} {list(run.off)} off: “{shown(text)}”{" "}
          {percent(before)} → {percent(after)}
        </p>
      )}
      {off.length > 0 && (
        <button
          type="button"
          className="min-h-11 font-semibold underline"
          onClick={() => update({ off: undefined })}
        >
          Switch all heads on
        </button>
      )}
    </Panel>
  );
}
