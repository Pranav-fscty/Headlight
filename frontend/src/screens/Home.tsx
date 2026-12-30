import { Link, useNavigate } from "@tanstack/react-router";
import { useHealth } from "../api/client";
import factory from "../assets/factory.jpg";
import { SUGGESTED, shortName, useChooseModel } from "./ModelPicker";
import { ServerStatus } from "./shared";

const SCREENS = [
  {
    to: "/control",
    name: "3D view",
    text: "Watch the sentence go through the model like a factory line, step by step.",
  },
  {
    to: "/layers",
    name: "Layers",
    text: "See the model’s best guess after every layer, and switch parts of it off.",
  },
  {
    to: "/compare",
    name: "Compare",
    text: "Give two models the same sentence and see where they differ.",
  },
  {
    to: "/speed",
    name: "Speed",
    text: "Try the three tricks that make language models answer fast.",
  },
] as const;

/** The front door: what Headlight is, and which model to open. */
export function Home() {
  const navigate = useNavigate();
  const { data: health, isPending } = useHealth();
  const fallback = health?.default_model ?? "openai-community/gpt2";
  const open = (name: string) =>
    navigate({ to: "/control", search: name === fallback ? {} : { model: name } });
  const { pick, busy, problem } = useChooseModel(open);
  return (
    <div className="min-h-screen bg-[radial-gradient(ellipse_at_70%_0%,#232c42_0%,#0b0d11_60%)] font-layers text-layers-text">
      <div className="mx-auto max-w-[1200px] px-7 py-6">
        <p className="text-2xl font-bold">Headlight</p>
        <main>
          <section className="grid items-center gap-10 py-12 lg:grid-cols-[minmax(0,5fr)_minmax(0,6fr)]">
            <div>
              <h1 className="text-[46px] leading-[1.1] font-bold text-balance">
                See how a language model picks its{" "}
                <span className="text-layers-answer">next word</span>
              </h1>
              <p className="mt-4 max-w-[52ch] text-xl text-white/80">
                Chatbots write one word at a time. Headlight opens up a real model on your computer
                and shows which words it looks at, how its guess changes on the way, and what
                happens when you switch parts of it off.
              </p>
            </div>
            <img
              src={factory}
              alt="The 3D view: machines that read words from a sentence and fill glasses"
              width={1200}
              height={473}
              className="w-full rounded-xl border border-white/15 shadow-[0_0_80px_rgb(255_180_84/0.15)]"
            />
          </section>

          <h2 className="text-2xl font-bold">Choose a model to look inside</h2>
          <div className="mt-4 grid gap-5 lg:grid-cols-2">
            <section className="flex flex-col rounded-xl border border-layers-answer/60 bg-[#171c25] p-6">
              <h3 className="text-xl font-bold">Start with {shortName(fallback)}</h3>
              <p className="mt-2 flex-1 text-white/75">
                A small model that runs on any laptop, with three example sentences ready. Best for
                a first look.
              </p>
              <button
                type="button"
                disabled={busy}
                onClick={() => pick(fallback)}
                className="mt-5 min-h-12 self-start rounded-full bg-layers-answer px-8 text-lg font-bold text-[#14171d] disabled:opacity-50"
              >
                Start
              </button>
            </section>
            <section className="rounded-xl border border-white/15 bg-[#171c25] p-6">
              <h3 className="text-xl font-bold">Use your own model</h3>
              <form
                className="mt-2"
                onSubmit={(event) => {
                  event.preventDefault();
                  const typed = String(new FormData(event.currentTarget).get("name")).trim();
                  if (typed) pick(typed);
                }}
              >
                <label htmlFor="home-model" className="text-white/75">
                  A name or link from Hugging Face, or the folder of a model on this computer.
                </label>
                <div className="mt-3 flex gap-2">
                  <input
                    id="home-model"
                    name="name"
                    autoComplete="off"
                    spellCheck={false}
                    placeholder="name/model or C:\models\mine"
                    className="min-h-11 min-w-0 flex-1 rounded-lg border border-white/25 bg-white/5 px-3 placeholder:text-white/50"
                  />
                  <button
                    type="submit"
                    disabled={busy}
                    className="min-h-11 rounded-lg bg-white px-5 font-bold text-[#1a1e26] disabled:opacity-50"
                  >
                    Load
                  </button>
                </div>
              </form>
              <p className="mt-4 text-sm text-white/65">Or try one of these:</p>
              <ul className="mt-1 flex flex-wrap gap-2">
                {SUGGESTED.map((s) => (
                  <li key={s.name}>
                    <button
                      type="button"
                      disabled={busy}
                      title={s.note}
                      onClick={() => pick(s.name)}
                      className="min-h-11 rounded-full border border-white/25 px-4 font-semibold enabled:hover:border-white disabled:opacity-50"
                    >
                      {shortName(s.name)}
                    </button>
                  </li>
                ))}
              </ul>
            </section>
          </div>
          <p
            role="status"
            className={`mt-3 min-h-6 font-semibold ${problem ? "text-red-400" : ""}`}
          >
            {!health && !isPending
              ? "The model server is not running. The README shows how to start it."
              : health?.loading
                ? `Loading ${shortName(health.loading)}. The first time, it has to download.`
                : problem}
          </p>

          <h2 className="mt-8 text-2xl font-bold">What you can do</h2>
          <ul className="mt-4 grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            {SCREENS.map((s) => (
              <li key={s.to}>
                <Link
                  to={s.to}
                  className="block h-full rounded-xl border border-white/15 bg-[#171c25] p-5 hover:border-white/60"
                >
                  <b className="text-lg">{s.name}</b>
                  <span className="mt-1 block text-white/70">{s.text}</span>
                </Link>
              </li>
            ))}
          </ul>
        </main>
        <footer className="mt-10 border-t border-white/15 pt-4 text-white/65">
          <ServerStatus />
        </footer>
      </div>
    </div>
  );
}
