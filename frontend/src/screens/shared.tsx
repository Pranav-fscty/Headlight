import { getRouteApi, Link, useNavigate } from "@tanstack/react-router";
import type { ReactNode } from "react";
import { loadedModel, useHeads, useHealth, useModelRun } from "../api/client";
import { shown } from "../format";
import { CLEAN, type RunSearch } from "../search";
import { TOURS, tourById } from "../tours";
import { ModelPicker, shortName } from "./ModelPicker";

const root = getRouteApi("__root__");
const GPT2 = "openai-community/gpt2";

/** The run on screen, read from the address bar, and a way to change part of it. */
export function useRun() {
  const search = root.useSearch();
  const navigate = useNavigate();
  const health = useHealth().data;
  const tour = search.text ? undefined : tourById(search.tour ?? "drink");
  const model = search.model ?? health?.default_model ?? GPT2;
  // The answers, head numbers and jobs in the tours are facts about GPT-2. Other models only borrow
  // the sentence.
  const circuit = model === GPT2 ? tour : undefined;
  return {
    model,
    label: shortName(model),
    /** Layers and heads of the model, once it has loaded. */
    shape: loadedModel(health, model),
    /** The second model, if two are being compared. */
    versus: search.versus,
    /** Missing when the sentence is the visitor's own. */
    tour,
    text: search.text ?? tour?.prompt ?? "",
    circuit,
    groups: circuit?.groups ?? [],
    layer: search.layer,
    head: search.head,
    word: search.word,
    off: search.off ?? [],
    update: (change: RunSearch) =>
      navigate({
        to: ".",
        search: (old: RunSearch) => ({ ...old, ...change }),
        replace: true,
        // Stay where you are on the page.
        resetScroll: false,
      }),
  };
}

/** Real numbers for the run on screen. */
export function useNumbers() {
  const { circuit, model, text, off } = useRun();
  const on = { model, text };
  const run = useModelRun(on, off, circuit?.answer, circuit?.rival);
  const answer = run.data?.answer.id;
  const heads = useHeads(on, [], answer, circuit?.show);
  // The model answers one question at a time, so let the quick one go first.
  const settled = off.length > 0 && !run.isPlaceholderData;
  const headsNow = useHeads(on, off, settled ? answer : undefined);
  return {
    run: run.data,
    /** The effect of each head with every other head on. */
    heads: heads.data,
    /** The effect of each head on top of the ones that are already off. */
    headsNow: off.length > 0 ? headsNow.data : heads.data,
    busy: run.isFetching || heads.isFetching || headsNow.isFetching,
    error: run.error ?? heads.error ?? headsNow.error,
  };
}

/** The screens, from the easiest to the most detailed. */
const SCREENS = [
  { to: "/layers", name: "Layers" },
  { to: "/control", name: "3D view" },
  { to: "/compare", name: "Compare" },
  { to: "/speed", name: "Speed" },
] as const;

const BUTTON = "rounded border border-white/25 hover:border-white";

interface HeaderProps {
  /** What picks the model. One button, unless two are being compared. */
  models?: ReactNode;
}

/** The same on every screen: where you are, which model, and which sentence. */
export function Header({ models }: HeaderProps) {
  return (
    <header className="grid gap-4">
      <div className="flex flex-wrap items-center gap-x-6 gap-y-2">
        <Link to="/" search={{}} className="py-2 text-2xl font-bold">
          Headlight
        </Link>
        <nav aria-label="Screens" className="flex flex-1 flex-wrap gap-x-1">
          {SCREENS.map((screen) => (
            <Link
              key={screen.to}
              to={screen.to}
              search
              activeOptions={{ exact: true, includeSearch: false }}
              className="flex min-h-11 items-center border-b-[3px] px-3 text-[17px]"
              activeProps={{ className: "font-bold border-layers-answer" }}
              inactiveProps={{ className: "border-transparent hover:underline" }}
            >
              {screen.name}
            </Link>
          ))}
        </nav>
        <div className="flex flex-wrap gap-2">{models ?? <ModelPicker className={BUTTON} />}</div>
      </div>
      <PromptPicker />
    </header>
  );
}

/** The sentence with its next word filled in, or a blank. */
export function Sentence({ word, colour }: { word?: string; colour?: string }) {
  const { text } = useRun();
  return (
    <p className="mb-3 text-[22px] leading-snug text-balance">
      {text}{" "}
      <b
        className="inline-block min-w-[3em] border-b-[3px] border-current text-center"
        style={{ color: colour }}
      >
        {word === undefined ? "\u00a0" : shown(word)}
      </b>
    </p>
  );
}

function PromptPicker() {
  const active = "rounded border border-white bg-white text-[#1a1e26]";
  const input = "rounded border border-white/25 bg-white/5 placeholder:text-white/60";
  const { tour, text, update } = useRun();
  return (
    <div className="flex flex-wrap items-center gap-2">
      <nav aria-label="Sentences" className="flex flex-wrap gap-2">
        {TOURS.map((t) => (
          <button
            key={t.id}
            type="button"
            aria-pressed={t === tour}
            // Heads and layers belong to one prompt, so a new prompt starts clean.
            onClick={() => update({ tour: t.id, text: undefined, ...CLEAN })}
            className={`min-h-11 px-4 font-semibold ${t === tour ? active : BUTTON}`}
          >
            {t.title}
          </button>
        ))}
      </nav>
      <form
        className="flex min-w-[260px] flex-1 gap-2"
        onSubmit={(event) => {
          event.preventDefault();
          const typed = String(new FormData(event.currentTarget).get("text")).trim();
          if (typed) update({ text: typed, tour: undefined, ...CLEAN });
        }}
      >
        <input
          key={tour ? "" : text}
          name="text"
          defaultValue={tour ? "" : text}
          aria-label="Your own sentence"
          placeholder="Or type the start of a sentence"
          maxLength={400}
          autoComplete="off"
          className={`min-h-11 min-w-0 flex-1 px-4 ${input}`}
        />
        <button type="submit" className={`min-h-11 px-4 font-semibold ${active}`}>
          Run
        </button>
      </form>
    </div>
  );
}

export function ServerStatus() {
  const { data } = useHealth();
  return (
    <p>
      {data?.models.length
        ? `Real numbers, live from ${data.models.map((m) => shortName(m.name)).join(" and ")}.`
        : "No model yet."}{" "}
      A head that is off gives its average output instead.
    </p>
  );
}
