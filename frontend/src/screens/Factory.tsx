import { type PointerEvent, useEffect, useRef, useState } from "react";
import type { RunResult } from "../api/client";
import { percent, shown } from "../format";
import { ANSWER, guessColour, layersOf, PALE, type Stop, words } from "../line";
import { build, type Frame, progress, type Factory as Scene, spots, VIEW } from "../scene";

interface FactoryProps {
  run: RunResult;
  stops: Stop[];
  /** Where the line stands: 0 is before the first machine, 1 is after it. */
  step: number;
  go: (step: number) => void;
  /** No movement, for people who asked their computer for that. */
  calm: boolean;
}

/**
 * The model as a factory line. The sentence stands on the shelf, every machine takes a word from
 * it, and the glass behind the machine shows how sure the model is of the answer by then.
 * The picture is WebGL. The labels are HTML on top, so they stay sharp and can be read aloud.
 */
export default function Factory({ run, stops, step, go, calm }: FactoryProps) {
  const text = words(run.tokens).map((part) => part.map((i) => run.tokens[i]).join(""));
  const outer = useRef<HTMLDivElement>(null);
  const frame = useRef<HTMLDivElement>(null);
  const canvas = useRef<HTMLCanvasElement>(null);
  const labels = useRef<HTMLDivElement>(null);
  const scene = useRef<Scene>(null);
  const [failed, setFailed] = useState(false);
  const [view, setView] = useState(VIEW);
  const grab = useRef<{ x: number; y: number; turn: number; tilt: number; moved: boolean }>(null);

  const plan = JSON.stringify({
    words: text.length,
    answer: ANSWER,
    stops: stops.map(({ reads, was, now }) => ({
      reads,
      colour: reads === undefined ? PALE : guessColour(text[reads], run),
      was,
      now,
    })),
  });
  const now = useRef({ step, calm, view });
  now.current = { step, calm, view };
  const seen = useRef(0);

  useEffect(() => {
    const [box, screen, layer] = [frame.current, canvas.current, labels.current];
    if (!box || !screen || !layer) return;
    const drawn = JSON.parse(plan);
    const draw = (f: Frame) => {
      seen.current = f.at;
      hang(layer, f, drawn.words, drawn.stops);
    };
    let made: Scene;
    try {
      // Switching a head off changes the plan, and must not start the line again.
      made = build(screen, drawn, draw, seen.current);
    } catch {
      setFailed(true);
      return;
    }
    scene.current = made;
    const resize = () => {
      const high = Math.max(440, Math.min(720, box.clientWidth * 0.5, window.innerHeight - 330));
      box.style.height = `${high}px`;
      made.size(box.clientWidth, high);
    };
    made.look(now.current.view);
    resize();
    made.go(now.current.step, now.current.calm);
    const observer = new ResizeObserver(resize);
    observer.observe(box);
    return () => {
      observer.disconnect();
      made.stop();
      scene.current = null;
    };
  }, [plan]);
  useEffect(() => scene.current?.go(step, calm), [step, calm]);
  useEffect(() => scene.current?.look(view), [view]);
  useEffect(() => {
    // On a phone only part of the line fits, so move along with it.
    const box = outer.current;
    const hidden = box ? box.scrollWidth - box.clientWidth : 0;
    if (hidden > 0)
      box?.scrollTo({ left: (hidden * step) / stops.length, behavior: calm ? "auto" : "smooth" });
  }, [step, stops.length, calm]);

  const place = (event: PointerEvent<HTMLElement>): [number, number] => {
    const box = event.currentTarget.getBoundingClientRect();
    return [event.clientX - box.left, event.clientY - box.top];
  };
  const drag = (event: PointerEvent<HTMLDivElement>) => {
    const from = grab.current;
    if (!from) {
      const over = scene.current?.pick(...place(event)) !== undefined;
      event.currentTarget.style.cursor = over ? "pointer" : "";
      return;
    }
    const [x, y] = [event.clientX - from.x, event.clientY - from.y];
    if (!from.moved && Math.hypot(x, y) < 5) return;
    if (!from.moved) event.currentTarget.setPointerCapture(event.pointerId);
    from.moved = true;
    // Never behind the shelf, where the sentence would hide the machines.
    setView({
      turn: Math.max(-50, Math.min(50, from.turn - x * 0.2)),
      tilt: Math.max(4, Math.min(50, from.tilt + y * 0.2)),
    });
  };

  return (
    <div ref={outer} className="overflow-x-auto rounded-lg">
      <div
        ref={frame}
        data-testid="scene"
        className="relative min-w-[860px] cursor-grab overflow-hidden rounded-lg bg-[radial-gradient(ellipse_at_50%_35%,#1c2333_0%,#0b0d11_75%)] font-layers-mono select-none active:cursor-grabbing"
        style={{ height: 560 }}
        onPointerDown={(event) => {
          grab.current = { x: event.clientX, y: event.clientY, ...view, moved: false };
          // A finger scrolls the page instead of turning the factory.
          if (event.pointerType === "touch") grab.current = null;
        }}
        onPointerMove={drag}
        onPointerUp={(event) => {
          const moved = grab.current?.moved;
          grab.current = null;
          if (moved || (event.target as Element).closest("button")) return;
          const hit = scene.current?.pick(...place(event));
          if (hit !== undefined) go(hit + 1);
        }}
        onPointerCancel={() => {
          grab.current = null;
        }}
      >
        <canvas ref={canvas} className="absolute inset-0 size-full" />
        {failed && (
          <p className="absolute inset-0 grid place-items-center p-6 text-center font-layers text-xl">
            This browser can’t draw in 3D. The buttons and numbers still work.
          </p>
        )}
        <div
          ref={labels}
          className={
            failed ? "hidden" : "pointer-events-none absolute inset-0 *:absolute *:top-0 *:left-0"
          }
        >
          {text.map((word, i) => (
            <span
              // biome-ignore lint/suspicious/noArrayIndexKey: words repeat, their place does not
              key={`w${i}`}
              data-word={i}
              className="rounded border border-[#596274] bg-[#141922] px-[0.5em] py-[0.25em] font-semibold whitespace-nowrap"
              style={{ color: guessColour(word, run) }}
            >
              {shown(word)}
            </span>
          ))}
          {stops.map((stop, i) =>
            stop.reads === undefined ? null : (
              <span
                key={`f${stop.to}`}
                data-parcel={i}
                aria-hidden="true"
                className="rounded px-[0.5em] py-[0.25em] font-semibold whitespace-nowrap text-[#14100a]"
                style={{
                  background: guessColour(text[stop.reads], run),
                  boxShadow: `0 0 24px ${guessColour(text[stop.reads], run)}`,
                  opacity: 0,
                }}
              >
                {shown(text[stop.reads])}
              </span>
            ),
          )}
          {stops.map((stop, i) => {
            const colour = guessColour(stop.guess, run);
            const end = i === stops.length - 1;
            return [
              <span
                key={`g${stop.to}`}
                data-guess={i}
                className={`rounded-md border px-[0.6em] py-[0.25em] font-semibold whitespace-nowrap ${end ? "text-[1.7em]" : ""}`}
                style={
                  end
                    ? {
                        background: colour,
                        borderColor: colour,
                        color: "#14100a",
                        boxShadow: `0 0 50px color-mix(in srgb, ${colour} 45%, transparent)`,
                      }
                    : { background: "#1d2431", borderColor: "#596274", color: colour }
                }
              >
                {shown(stop.guess)}
              </span>,
              <span
                key={`p${stop.to}`}
                data-chance={i}
                className="font-layers text-[1.3em] font-bold text-layers-answer"
              />,
              <button
                key={`m${stop.to}`}
                type="button"
                data-machine={i}
                aria-pressed={step === i + 1}
                onClick={() => go(i + 1)}
                className="pointer-events-auto rounded px-2 py-1 font-layers leading-tight whitespace-nowrap hover:bg-white/10 aria-pressed:bg-white/15"
              >
                <b className="block text-[1.05em]">{layersOf(stop)}</b>{" "}
                {stop.reads !== undefined && (
                  <span className="text-white/80">
                    {stop.from === stop.to ? "reads" : "read"}{" "}
                    <span style={{ color: guessColour(text[stop.reads], run) }}>
                      “{shown(text[stop.reads])}”
                    </span>
                  </span>
                )}
              </button>,
            ];
          })}
        </div>
        {(view.tilt !== VIEW.tilt || view.turn !== VIEW.turn) && (
          <button
            type="button"
            className="absolute top-3 right-3 min-h-11 rounded border border-white/25 bg-[#0f131b] px-4 font-layers font-semibold hover:border-white"
            onClick={() => setView(VIEW)}
          >
            Reset view
          </button>
        )}
      </div>
    </div>
  );
}

/** Puts every label where its part of the factory is now. Runs on every frame, so no React. */
function hang(
  layer: HTMLElement,
  { at, project, along, unit }: Frame,
  count: number,
  stops: { was: number; now: number }[],
) {
  const place = spots(count, stops.length);
  const size = Math.max(12, Math.min(19, unit * 0.3));
  layer.style.fontSize = `${size}px`;
  for (const label of layer.children as HTMLCollectionOf<HTMLElement>) {
    const { word, guess, chance, machine, parcel } = label.dataset;
    const i = Number(word ?? guess ?? chance ?? machine ?? parcel);
    const [mx] = place.machines[i] ?? [0];
    const [gx] = place.glasses[i] ?? [0];
    let show = 1;
    let [x, y] = [0, 0];
    if (word !== undefined) {
      [x, y] = project(place.words[i]);
      const letters = label.textContent.length * 0.6 + 1.2;
      label.style.fontSize = `${Math.min(size, (place.cell * unit * 0.88) / letters)}px`;
    } else if (parcel !== undefined) {
      // A copy of the word slides down the pipe into the machine.
      const { pipe } = progress(at, i);
      [x, y] = along(i, pipe);
      show = pipe > 0.02 && pipe < 0.98 ? 1 : 0;
    } else if (guess !== undefined) {
      // The guess hops out of the machine and lands above the glass.
      const { glass } = progress(at, i);
      const high = i === stops.length - 1 ? 2.85 : 2.55;
      [x, y] = project([
        mx + (gx - mx) * glass,
        2.1 + (high - 2.1) * glass + Math.sin(glass * Math.PI) * 0.9,
        0,
      ]);
      show = Math.min(1, glass * 4);
    } else if (chance !== undefined) {
      [x, y] = project([gx, -0.42, 1]);
      const { lamp, glass } = progress(at, i);
      show = lamp;
      label.textContent = percent(stops[i].was + (stops[i].now - stops[i].was) * glass);
    } else {
      [x, y] = project([mx, -0.8, 2.1]);
      show = 0.45 + 0.55 * progress(at, i).pipe;
    }
    label.style.opacity = String(show);
    label.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
  }
}
