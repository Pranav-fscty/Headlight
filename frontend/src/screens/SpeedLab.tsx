import { Fragment, type ReactNode, useState } from "react";
import {
  type BitsResult,
  type CacheResult,
  type DraftResult,
  loadedModel,
  useExperiment,
  useHealth,
  useLoadModel,
} from "../api/client";
import { bytes, percent, seconds, shown, sum } from "../format";
import { CLEAN } from "../search";
import { ModelPicker, shortName, Trouble } from "./ModelPicker";
import { Header, ServerStatus, useRun } from "./shared";

const BASE = "rounded border border-white/25 hover:border-white";
const BUTTON =
  "min-h-11 rounded bg-layers-answer px-5 font-bold text-[#14171d] disabled:opacity-50";

/** Two sizes of one family, tried with this app. The big one comes first. */
const PAIRS = [
  { big: "openai-community/gpt2", small: "distilbert/distilgpt2", note: "350 MB download" },
  {
    big: "HuggingFaceTB/SmolLM2-360M",
    small: "HuggingFaceTB/SmolLM2-135M",
    note: "990 MB download",
  },
  {
    big: "openai-community/gpt2-large",
    small: "distilbert/distilgpt2",
    note: "3.6 GB download",
  },
];

export function SpeedLab() {
  const { model, label, shape, versus, text, off } = useRun();
  const run = `${model} ${text}`;
  return (
    <div className="min-h-screen bg-layers-ground font-layers text-layers-text">
      <div className="mx-auto max-w-[1400px] px-7 py-5">
        <Header
          models={<ModelPicker className={BASE} beside={versus === model ? undefined : versus} />}
        />
        <main className="py-8">
          <h1 className="text-[40px] leading-tight font-bold tracking-tight text-balance">
            What makes a language model fast?
          </h1>
          <p className="mt-1 max-w-[70ch] text-lg">
            Three tricks that nearly every AI service uses. Try each one on {label}, which carries
            on from “{text}”.
          </p>
          {shape ? (
            // A new sentence or model clears the old results.
            <Fragment key={run}>
              <Cache />
              <Draft key={versus} />
              <Bits />
            </Fragment>
          ) : (
            <div className="mt-8 text-lg">
              <Trouble>Waiting for the model.</Trouble>
            </div>
          )}
        </main>
        <footer className="border-t border-white/15 pt-4 text-[15px]">
          {off.length > 0 && (
            <p>Every head is on in the speed lab, also the ones you switched off elsewhere.</p>
          )}
          <ServerStatus />
        </footer>
      </div>
    </div>
  );
}

interface TrickProps {
  title: string;
  code: string;
  /** What it is, and the button that runs it. */
  intro: ReactNode;
  busy?: string | false;
  error?: string;
  children?: ReactNode;
}

function Trick({ title, code, intro, busy, error, children }: TrickProps) {
  return (
    <section
      aria-label={title}
      aria-busy={Boolean(busy)}
      className="mt-5 grid gap-x-12 gap-y-6 rounded-lg bg-[#171c25] p-5 lg:grid-cols-[340px_1fr]"
    >
      <div>
        <h2 className="text-2xl font-bold">{title}</h2>
        <div className="mt-2 grid justify-items-start gap-4">{intro}</div>
        <p className="mt-4 text-sm text-white/65">
          The code: <span className="font-layers-mono break-all">headlight/speed/{code}</span>
        </p>
      </div>
      <div className="min-w-0">
        <p role="status" className={error ? "font-semibold text-red-400" : ""}>
          {busy || error}
        </p>
        {!busy && children}
      </div>
    </section>
  );
}

function Finding({ title, children }: { title: string; children: ReactNode }) {
  return (
    <>
      <h3 className="text-[28px] leading-tight font-bold text-balance">{title}</h3>
      <p className="mt-1 max-w-[70ch]">{children}</p>
    </>
  );
}

function Cache() {
  const { model, text, label } = useRun();
  const { mutate, data, isPending, error } = useExperiment("cache", { model, text });
  return (
    <Trick
      title="Remember earlier work"
      code="cache.py"
      busy={isPending && "Writing the same text twice, once without the memory and once with it."}
      error={error?.message}
      intro={
        <>
          <p>
            For every new word piece, the model looks back at all the earlier ones. It can work them
            all out again each time, or keep what it already worked out. That memory is called the{" "}
            <b>KV cache</b>.
          </p>
          <button type="button" className={BUTTON} disabled={isPending} onClick={() => mutate({})}>
            {data ? "Time it again" : "Time both ways"}
          </button>
        </>
      }
    >
      {data && <CacheFinding data={data} label={label} />}
    </Trick>
  );
}

function CacheFinding({ data, label }: { data: CacheResult; label: string }) {
  const [slow, fast] = [data.without, data.with_cache].map((way) => ({
    time: sum(way.seconds),
    read: sum(way.read),
  }));
  const gain = slow.time / fast.time;
  return (
    <>
      <Finding
        title={
          gain >= 1.1
            ? `Remembering made ${label} ${gain.toFixed(1)} times faster`
            : "No real difference in time here"
        }
      >
        {seconds(fast.time)} instead of {seconds(slow.time)} for {data.with_cache.read.length} word
        pieces. Without the memory it read {slow.read.toLocaleString("en")} pieces in total, with it{" "}
        {fast.read.toLocaleString("en")}. The price is {bytes(data.cache_bytes)} of memory, which
        grows with every piece.
        {gain < 1.1 && " On a fast computer, a text this short takes no time to read again."}
        {data.same
          ? " Both ways wrote exactly the same text."
          : " Tiny rounding differences made the two texts drift apart."}
      </Finding>
      <Times data={data} />
      <Continuation>{data.text}</Continuation>
    </>
  );
}

function Continuation({ children }: { children: string }) {
  const { text } = useRun();
  return (
    <details className="mt-3">
      <summary className="min-h-11 cursor-pointer py-2.5 underline">What it wrote</summary>
      <p className="max-w-[75ch] whitespace-pre-wrap">
        <b>{text}</b>
        {children}
      </p>
    </details>
  );
}

const WIDE = 760;
const HIGH = 270;
const PLOT = { left: 62, right: 630, top: 16, bottom: 226 };

/** A round number at or above the largest value, so that the axis has clean labels. */
function ceiling(value: number): number {
  const unit = 10 ** Math.floor(Math.log10(value));
  return (([1, 2, 4, 6, 8, 10].find((n) => n * unit >= value) ?? 10) * unit) as number;
}

function Times({ data }: { data: CacheResult }) {
  const count = data.with_cache.seconds.length;
  const [at, setAt] = useState(count - 1);
  const lines = [
    { name: "without", ms: data.without.seconds.map((s) => s * 1000), dash: "7 5" },
    { name: "with memory", ms: data.with_cache.seconds.map((s) => s * 1000), dash: undefined },
  ];
  const top = ceiling(Math.max(...lines.flatMap((l) => l.ms)));
  const x = (i: number) => PLOT.left + (i / Math.max(1, count - 1)) * (PLOT.right - PLOT.left);
  const y = (ms: number) => PLOT.bottom - (ms / top) * (PLOT.bottom - PLOT.top);
  const label = (ms: number) => (top < 10 ? ms.toFixed(1) : String(Math.round(ms)));
  // The names stand at the ends of the lines. Keep them apart when the lines end close together.
  const ends = lines.map((l) => y(l.ms[count - 1]));
  const gap = Math.max(0, 20 - Math.abs(ends[0] - ends[1])) / 2;
  const names = ends.map((end, i) => end + (end <= ends[1 - i] && i === 0 ? -gap : gap));
  return (
    <figure className="mt-5 max-w-[860px]">
      <figcaption className="font-bold">Milliseconds for each new word piece</figcaption>
      <svg
        viewBox={`0 0 ${WIDE} ${HIGH}`}
        className="mt-2 block w-full"
        role="img"
        aria-label="Time for each word piece, both ways. The slider below reads it out."
        onPointerMove={(event) => {
          const box = event.currentTarget.getBoundingClientRect();
          const px = ((event.clientX - box.left) / box.width) * WIDE;
          const share = (px - PLOT.left) / (PLOT.right - PLOT.left);
          setAt(Math.round(Math.max(0, Math.min(1, share)) * (count - 1)));
        }}
      >
        {[0, top / 2, top].map((ms) => (
          <g key={ms}>
            <path d={`M${PLOT.left} ${y(ms)}H${PLOT.right}`} stroke="#2b3340" />
            <text
              x={PLOT.left - 8}
              y={y(ms) + 5}
              textAnchor="end"
              className="fill-white/65 text-sm"
            >
              {label(ms)}
            </text>
          </g>
        ))}
        <text x={PLOT.left} y={HIGH - 18} className="fill-white/65 text-sm">
          1st piece
        </text>
        <text x={PLOT.right} y={HIGH - 18} textAnchor="end" className="fill-white/65 text-sm">
          {count}th
        </text>
        <path d={`M${x(at)} ${PLOT.top}V${PLOT.bottom}`} stroke="#8a93a3" />
        {lines.map((line, i) => (
          <g key={line.name}>
            <path
              d={`M${line.ms.map((ms, n) => `${x(n).toFixed(1)} ${y(ms).toFixed(1)}`).join("L")}`}
              fill="none"
              stroke={i === 0 ? "#8a93a3" : "var(--color-layers-text)"}
              strokeWidth={i === 0 ? 2 : 2.5}
              strokeDasharray={line.dash}
              strokeLinejoin="round"
            />
            <circle
              cx={x(at)}
              cy={y(line.ms[at])}
              r={5}
              fill={i === 0 ? "#8a93a3" : "var(--color-layers-text)"}
              stroke="var(--color-layers-ground)"
              strokeWidth={2}
            />
            <text x={PLOT.right + 10} y={names[i] + 5} className="fill-layers-text text-[15px]">
              {line.name}
            </text>
          </g>
        ))}
      </svg>
      <input
        type="range"
        min={0}
        max={count - 1}
        value={at}
        onChange={(event) => setAt(Number(event.target.value))}
        aria-label="Which word piece"
        className="h-8 w-full accent-layers-answer"
      />
      <p role="status">
        Piece {at + 1}: {label(lines[0].ms[at])} ms without ({data.without.read[at]} read),{" "}
        {label(lines[1].ms[at])} ms with memory ({data.with_cache.read[at]} read).
      </p>
    </figure>
  );
}

function Draft() {
  const { model, versus, text } = useRun();
  const { data: health } = useHealth();
  const small = versus === model ? undefined : versus;
  const [ahead, setAhead] = useState(3);
  const { mutate, data, isPending, error, variables } = useExperiment("draft", {
    model,
    draft: small,
    text,
  });
  const ready = small !== undefined && loadedModel(health, small) !== undefined;
  const run = (n: number) => mutate({ ahead: n });
  return (
    <Trick
      title="Let a small model draft"
      code="draft.py"
      busy={isPending && "Writing the text alone and with the draft, twice each."}
      error={error?.message}
      intro={
        <>
          <p>
            A small model guesses the next few pieces. The big one checks them all in one go and
            keeps them up to the first mistake. This is called <b>speculative decoding</b>, and the
            text stays the big model’s own.
          </p>
          {small && ready ? (
            <>
              <p>
                <b>{shortName(small)}</b> drafts for <b>{shortName(model)}</b>.
              </p>
              <label className="w-full">
                Guess ahead: <b>{ahead}</b>
                <input
                  type="range"
                  min={1}
                  max={10}
                  value={ahead}
                  onChange={(event) => setAhead(Number(event.target.value))}
                  className="mt-1 block h-8 w-full accent-layers-answer"
                />
              </label>
              <button
                type="button"
                className={BUTTON}
                disabled={isPending}
                onClick={() => run(ahead)}
              >
                {data ? "Run it again" : "Run the draft"}
              </button>
              <ModelPicker className={BASE} slot="versus" beside={model} />
            </>
          ) : (
            <ModelPicker className={BASE} slot="versus" beside={model} />
          )}
        </>
      }
    >
      {!ready && <PickPair small={small} />}
      {ready && small && data && (
        <DraftFinding
          data={data}
          ahead={(variables as { ahead: number }).ahead}
          big={shortName(model)}
          small={shortName(small)}
          device={health?.device ?? "cpu"}
        />
      )}
    </Trick>
  );
}

/** No second model yet. Both have to cut text into the same pieces, so offer pairs that do. */
function PickPair({ small }: { small?: string }) {
  const { model, update } = useRun();
  const { data: health } = useHealth();
  const load = useLoadModel();
  const problem = load.error?.message ?? health?.error;
  if (health?.loading)
    return (
      <p role="status">
        Loading {shortName(health.loading)}. The first time, it also has to download.
      </p>
    );
  return (
    <>
      {problem && <p className="mb-3 font-semibold text-red-400">{problem}</p>}
      {small && (
        <button
          type="button"
          className={`${BUTTON} mb-5`}
          onClick={() => load.mutate([model, small])}
        >
          Load {shortName(small)}
        </button>
      )}
      <p>
        Both models have to cut text into the same word pieces, so take two sizes from one family.
        These work:
      </p>
      <ul className="mt-3 flex flex-wrap gap-3">
        {PAIRS.map((pair) => (
          <li key={pair.big}>
            <button
              type="button"
              onClick={() => {
                load.mutate([pair.big, pair.small]);
                update({
                  // Heads and layers belong to one model.
                  ...(pair.big === model ? {} : CLEAN),
                  model: pair.big === health?.default_model ? undefined : pair.big,
                  versus: pair.small,
                });
              }}
              className="min-h-16 rounded-lg border border-white/25 px-5 py-2 text-left hover:border-white"
            >
              <span className="block font-bold">
                {shortName(pair.small)} drafts for {shortName(pair.big)}
              </span>
              <span className="block text-[15px] text-white/65">{pair.note}</span>
            </button>
          </li>
        ))}
      </ul>
    </>
  );
}

interface DraftFindingProps {
  data: DraftResult;
  ahead: number;
  big: string;
  small: string;
  device: string;
}

function DraftFinding({ data, ahead, big, small, device }: DraftFindingProps) {
  const [alone, together] = [data.seconds_alone, data.seconds_together];
  const guessed = sum(data.rounds.map((r) => r.guesses.length));
  const kept = sum(data.rounds.map((r) => r.kept));
  const gain = alone / together;
  return (
    <>
      <Finding title={`${big} ran ${data.rounds.length} times instead of ${data.length}`}>
        {small} guessed {ahead} ahead, and {guessed > 0 ? percent(kept / guessed) : "0%"} of its
        guesses were kept.{" "}
        {gain >= 1.1
          ? `That took ${seconds(together)} instead of ${seconds(alone)}.`
          : `But it ${gain > 0.9 ? "saved almost no time" : "was slower"} here: ${seconds(together)} with the draft, ${seconds(alone)} alone. Drafting takes time too, and ${device === "cpu" ? "on a CPU, " : ""}checking several pieces costs more than writing one.`}{" "}
        {data.same
          ? "The text is exactly what the big model writes alone."
          : "Tiny rounding differences changed the text a little."}
      </Finding>
      <ul aria-label="Colours" className="mt-4 flex flex-wrap gap-x-6 gap-y-1 text-[15px]">
        <li>
          <Piece from="small">guessed by {small}</Piece>
        </li>
        <li>
          <Piece from="big">written by {big}</Piece>
        </li>
        <li>
          <s className="text-white/65">wrong guess</s>
        </li>
      </ul>
      <p className="mt-3 max-w-[75ch] text-lg leading-9">
        {data.rounds.map((round, i) => (
          // biome-ignore lint/suspicious/noArrayIndexKey: rounds never move
          <Fragment key={i}>
            {round.guesses.slice(0, round.kept).map((word, g) => (
              // biome-ignore lint/suspicious/noArrayIndexKey: guesses never move
              <Piece key={g} from="small">
                {visible(word)}
              </Piece>
            ))}
            {round.kept < round.guesses.length && (
              <s className="text-white/65">{visible(round.guesses[round.kept])}</s>
            )}
            <Piece from="big">{visible(round.own)}</Piece>
          </Fragment>
        ))}
      </p>
      <p className="mt-3 max-w-[70ch] text-[15px] text-white/65">
        Small models like these often repeat themselves, and repeats are easy to guess. Expect fewer
        kept guesses on livelier text.
      </p>
    </>
  );
}

/** A line break inside a sentence of coloured pieces would tear it apart. */
const visible = (piece: string) => piece.replace(/\n/g, "⏎");

function Piece({ from, children }: { from: "big" | "small"; children: ReactNode }) {
  return (
    <span
      className={`border-b-4 ${from === "big" ? "border-first font-bold" : "border-second"}`}
      data-from={from}
    >
      {children}
    </span>
  );
}

function Bits() {
  const { model, text, label } = useRun();
  const { mutate, data, isPending, error } = useExperiment("bits", { model, text });
  return (
    <Trick
      title="Round the numbers"
      code="bits.py"
      busy={isPending && "Asking the same questions at six sizes. Larger models take a minute."}
      error={error?.message}
      intro={
        <>
          <p>
            A model is a huge list of numbers, normally 32 bits each. Round them, and the model gets
            smaller, but also a little wrong. This is called <b>quantization</b>.
          </p>
          {!data && (
            <button
              type="button"
              className={BUTTON}
              disabled={isPending}
              onClick={() => mutate({})}
            >
              Round the numbers
            </button>
          )}
        </>
      }
    >
      {data && <BitsFinding data={data} label={label} />}
    </Trick>
  );
}

function BitsFinding({ data, label }: { data: BitsResult; label: string }) {
  const full = data.levels[0];
  const answer = shown(data.answer);
  // The smallest size that still mostly behaves like the full model.
  const good = data.levels.filter((l) => l.bits < 32 && l.agrees >= 0.9).at(-1);
  return (
    <>
      <Finding
        title={
          good
            ? `${label} still works at ${percent(good.bytes / full.bytes)} of its size`
            : `${label} changes a lot even at 8 bits`
        }
      >
        {good &&
          `With ${good.bits} bits, it makes the same choice ${percent(good.agrees)} of the time. `}
        Tested at {data.places} places in 40 ordinary sentences. Headlight only imitates the
        rounding, so nothing runs faster here.
      </Finding>
      <div className="mt-5 overflow-x-auto">
        <table className="w-full min-w-[720px] text-left">
          <thead>
            <tr className="align-bottom text-sm">
              <th className="py-1 pr-4 font-semibold">Bits</th>
              <th className="pr-6 text-right font-semibold">Size of its layers</th>
              <th className="w-[30%] pr-6 font-semibold">Same choice as the full model</th>
              <th className="pr-6 text-right font-semibold whitespace-nowrap">
                Chance of “{answer}”
              </th>
              <th className="font-semibold">How it carries on</th>
            </tr>
          </thead>
          <tbody>
            {data.levels.map((level) => (
              <tr key={level.bits} className="border-t border-white/15 align-top hover:bg-white/5">
                <th scope="row" className="py-2 pr-4 text-lg font-bold">
                  {level.bits}
                </th>
                <td className="py-2 pr-6 text-right whitespace-nowrap">{bytes(level.bytes)}</td>
                <td className="py-2 pr-6">
                  <span className="flex items-center gap-2">
                    <span
                      aria-hidden="true"
                      className="h-3.5 min-w-0.5 rounded-r bg-layers-answer"
                      style={{ width: `${level.agrees * 75}%` }}
                    />
                    {percent(level.agrees)}
                  </span>
                </td>
                <td className="py-2 pr-6 text-right">{percent(level.answer)}</td>
                <td className="py-2 text-[15px] break-words">{visible(level.text).trim()}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}
