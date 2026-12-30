import { useEffect, useRef, useState } from "react";
import { loadedModel, useHealth, useLoadModel } from "../api/client";
import { CLEAN } from "../search";
import { useRun } from "./shared";

const RECENT = "headlight.models";

/** Small enough for any laptop, and tried with this app. */
export const SUGGESTED = [
  { name: "HuggingFaceTB/SmolLM2-135M", note: "30 layers, 260 MB download" },
  { name: "EleutherAI/pythia-160m", note: "12 layers, 360 MB download" },
  { name: "Qwen/Qwen2.5-0.5B", note: "24 layers, 960 MB download" },
];

function recent(): string[] {
  try {
    const saved = JSON.parse(localStorage.getItem(RECENT) ?? "[]");
    return Array.isArray(saved) ? saved.filter((n) => typeof n === "string") : [];
  } catch {
    return [];
  }
}

/** The last part of a Hugging Face name or a folder. */
export const shortName = (name: string) =>
  name === "openai-community/gpt2" ? "GPT-2" : (name.split(/[\\/]/).filter(Boolean).at(-1) ?? name);

/** Points the address bar at a model. Layers and heads belong to one model, so they start clean. */
export function useShowModel() {
  const { update } = useRun();
  const fallback = useHealth().data?.default_model;
  return (name: string) => update({ model: name === fallback ? undefined : name, ...CLEAN });
}

interface PickerProps {
  className: string;
  /** Which of the two models this button is for. */
  slot?: "model" | "versus";
  /** The model that has to stay loaded next to the picked one. */
  beside?: string;
}

/** Loads a model and calls `done` once it is ready. */
export function useChooseModel(done: (name: string) => void, beside?: string) {
  const { data: health } = useHealth();
  const load = useLoadModel();
  /** The model we asked for and are waiting on. */
  const [waiting, setWaiting] = useState<string>();
  const [asked, setAsked] = useState(false);

  const fallback = health?.default_model;
  // biome-ignore lint/correctness/useExhaustiveDependencies: done is new on every render
  useEffect(() => {
    if (!waiting || health?.loading) return;
    setWaiting(undefined);
    if (!loadedModel(health, waiting)) return;
    if (waiting !== fallback)
      localStorage.setItem(
        RECENT,
        JSON.stringify([waiting, ...recent().filter((n) => n !== waiting)].slice(0, 6)),
      );
    done(waiting);
  }, [waiting, health, fallback]);

  const pick = (name: string) => {
    setAsked(true);
    // The server tidies the name, for example when someone pastes a link.
    const names = beside && beside !== name ? [beside, name] : [name];
    load.mutate(names, { onSuccess: (started) => setWaiting(started.names.at(-1)) });
  };
  const busy = load.isPending || Boolean(health?.loading);
  const problem = asked && !busy ? (load.error?.message ?? health?.error) : null;
  return { pick, busy, problem };
}

export function ModelPicker({ className, slot = "model", beside }: PickerProps) {
  const { model: first, versus, update } = useRun();
  const model = slot === "model" ? first : versus;
  const { data: health } = useHealth();
  const showFirst = useShowModel();
  const dialog = useRef<HTMLDialogElement>(null);
  const { pick, busy, problem } = useChooseModel((name) => {
    if (slot === "model") showFirst(name);
    else update({ versus: name });
    dialog.current?.close();
  }, beside);
  const fallback = health?.default_model;

  const known = recent();
  const options = [
    ...(fallback ? [{ name: fallback, note: "the default" }] : []),
    ...known.filter((n) => n !== fallback).map((name) => ({ name, note: "used before" })),
    ...SUGGESTED.filter((s) => s.name !== fallback && !known.includes(s.name)),
  ];
  return (
    <>
      <button
        type="button"
        aria-haspopup="dialog"
        onClick={() => dialog.current?.showModal()}
        className={`min-h-11 max-w-[260px] truncate px-4 font-semibold ${className}`}
      >
        {health?.loading && health.loading !== beside
          ? `Loading ${shortName(health.loading)}`
          : model
            ? `${slot === "model" ? "Model" : "Second model"}: ${shortName(model)}`
            : "Pick the second model"}
      </button>
      <dialog
        ref={dialog}
        aria-label="Pick a model"
        className="m-auto max-h-[90vh] w-[min(620px,calc(100vw-32px))] rounded-2xl border border-white/15 bg-[#171c25] p-7 font-layers text-layers-text backdrop:bg-black/70"
      >
        <div className="flex items-start justify-between gap-4">
          <h2 className="text-3xl font-bold">Pick a model</h2>
          <button
            type="button"
            className="min-h-11 px-2 font-semibold underline"
            onClick={() => dialog.current?.close()}
          >
            Close
          </button>
        </div>
        <form
          className="mt-4"
          onSubmit={(event) => {
            event.preventDefault();
            const typed = String(new FormData(event.currentTarget).get("name")).trim();
            if (typed) pick(typed);
          }}
        >
          <label htmlFor={`${slot}-name`} className="font-bold">
            Your own model
          </label>
          <p className="text-[15px]">
            Its name or link on Hugging Face, or the full path of a folder on this computer.
          </p>
          <div className="mt-2 flex gap-2">
            <input
              id={`${slot}-name`}
              name="name"
              autoComplete="off"
              spellCheck={false}
              placeholder="name/model or C:\models\mine"
              className="min-h-11 min-w-0 flex-1 rounded-lg border border-white/25 bg-white/5 px-3 placeholder:text-white/50"
            />
            <button
              type="submit"
              disabled={busy}
              className="min-h-11 rounded-lg bg-layers-answer px-5 font-bold text-[#14171d] disabled:opacity-50"
            >
              Load
            </button>
          </div>
        </form>
        <p role="status" className={`mt-3 min-h-6 font-semibold ${problem ? "text-red-400" : ""}`}>
          {health?.loading
            ? `Loading ${health.loading}. The first time, it has to download.`
            : problem}
        </p>
        <ul className="mt-2">
          {options.map((o) => (
            <li key={o.name} className="border-t border-white/15">
              <button
                type="button"
                disabled={busy}
                aria-current={o.name === model}
                onClick={() => pick(o.name)}
                className="flex min-h-13 w-full flex-wrap items-center justify-between gap-x-4 px-2 py-2 text-left enabled:hover:bg-white/10 disabled:opacity-50"
              >
                <span className="font-bold break-all">
                  {shortName(o.name)}
                  {o.name === model && " (in use)"}
                </span>
                <span className="text-[15px] text-white/65">{o.note}</span>
              </button>
            </li>
          ))}
        </ul>
        <p className="mt-4 border-t border-white/15 pt-3 text-[15px] text-white/70">
          Works with GPT-2, Pythia, and models built like Llama, in safetensors format. Chat
          services such as ChatGPT cannot be opened up like this, and neither can GGUF files.
        </p>
      </dialog>
    </>
  );
}

/** Shown in place of the numbers while there are none. */
export function Trouble({ children }: { children: string }) {
  const { model } = useRun();
  const { data: health, isPending } = useHealth();
  const load = useLoadModel();
  const show = useShowModel();
  if (isPending) return <p role="status">Looking for the model server.</p>;
  if (!health)
    return <p role="status">The model server is not running. The README shows how to start it.</p>;
  if (health.loading && !loadedModel(health, model))
    return (
      <p role="status">
        Loading {shortName(health.loading)}. The first time, it also has to download.
      </p>
    );
  const other = health.models[0];
  if (other && !loadedModel(health, model))
    return (
      <div role="status">
        <p>
          This page is about {shortName(model)}, but {other.label} is loaded.
        </p>
        {(load.error || health.error) && (
          <p className="mt-2 text-base">{load.error?.message ?? health.error}</p>
        )}
        <div className="mt-3 flex flex-wrap gap-6">
          <button type="button" className="min-h-11 underline" onClick={() => load.mutate([model])}>
            Load {shortName(model)}
          </button>
          <button type="button" className="min-h-11 underline" onClick={() => show(other.name)}>
            Use {other.label}
          </button>
        </div>
      </div>
    );
  if (!other) return <p role="status">{health.error ?? "No model is loaded."}</p>;
  return <p role="status">{children}</p>;
}
