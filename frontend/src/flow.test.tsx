import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { createMemoryHistory, RouterProvider } from "@tanstack/react-router";
import { cleanup, fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import { makeRouter } from "./router";

function open(url: string) {
  const history = createMemoryHistory({ initialEntries: [url] });
  render(
    <QueryClientProvider client={new QueryClient()}>
      <RouterProvider router={makeRouter(history)} />
    </QueryClientProvider>,
  );
  return history;
}

const heading = (name: RegExp) => screen.findByRole("heading", { level: 1, name });

test("a shared link opens what it points at, even on a first visit", async () => {
  open("/?tour=fact");
  await heading(/get to “Paris”/);
});

test("the app opens on a start page, and old addresses still work", async () => {
  const history = open("/");
  await heading(/picks its next word/);
  await userEvent.click(await screen.findByRole("button", { name: "Start" }));
  await heading(/GPT-2 says “Mary”/);
  expect(history.location.pathname).toBe("/control");
  await userEvent.click(screen.getByRole("link", { name: "Headlight" }));
  await heading(/picks its next word/);
  cleanup();
  const old = open("/?tour=fact&layer=9");
  await heading(/get to “Paris”/);
  expect(old.location.href).toBe("/layers?tour=fact&layer=9");
});

test("your own model can be picked on the start page", async () => {
  const history = open("/");
  await userEvent.type(await screen.findByRole("textbox"), "me/my-llm{Enter}");
  await heading(/my-llm says “blue”/);
  expect(history.location.href).toBe("/control?model=me%2Fmy-llm");
});

test("clicking a layer does not jump to the top of the page", async () => {
  const jumps = vi.fn();
  vi.stubGlobal("scrollTo", jumps);
  open("/layers?tour=drink");
  const row = await screen.findByRole("button", { name: "Layer 3" });
  jumps.mockClear(); // Opening the page itself scrolls to the top once.
  await userEvent.click(row);
  await screen.findByRole("heading", { level: 2, name: "Layer 3" });
  expect(jumps).not.toHaveBeenCalled();
});

test("switching heads off says what changed, and can be undone", async () => {
  const history = open("/?tour=drink&off=9.6,9.9,10.0");
  await heading(/still says “Mary”/);
  expect(screen.getByText(/heads 9\.6, 9\.9 and 10\.0. “Mary” went from 45% to 24%/)).toBeTruthy();
  await userEvent.click(await screen.findByRole("button", { name: "Show head 9.9" }));
  expect(screen.getByRole("heading", { level: 3, name: /9\.9.*switched off/ })).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Layer 10" }));
  expect(await screen.findByRole("heading", { level: 2, name: "Layer 10" })).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Show head 10.0" }));
  await userEvent.click(screen.getByRole("button", { name: "Switch on" }));
  expect(history.location.search).toBe("?tour=drink&off=9.6,9.9&layer=10&head=0");
  await userEvent.click(screen.getByRole("button", { name: "Switch all heads on" }));
  await heading(/get to “Mary”/);
  expect(history.location.search).toBe("?tour=drink&layer=10&head=0");
});
test("changing the sentence clears the switched-off heads", async () => {
  const history = open("/?tour=drink&layer=9&off=9.9");
  await userEvent.click(await screen.findByRole("button", { name: "Where did the cat sit?" }));
  await heading(/get to “mat”/);
  expect(history.location.search).toBe("?tour=repeat");
});

test("your own sentence runs, and its link can be shared", async () => {
  const history = open("/?tour=drink&off=9.9");
  await userEvent.type(
    await screen.findByLabelText("Your own sentence"),
    "The sky & sea are{Enter}",
  );
  await heading(/get to “blue”/);
  expect(history.location.search).toBe("?text=The%20sky%20%26%20sea%20are");
  cleanup();
  open(history.location.href);
  await heading(/get to “blue”/);
  expect(screen.getByDisplayValue("The sky & sea are")).toBeTruthy();
});

test("the server status names the model", async () => {
  open("/");
  expect(await screen.findByText(/live from GPT-2/)).toBeTruthy();
});

test("a visitor can bring their own model", async () => {
  const history = open("/?tour=drink&off=9.9");
  await userEvent.click(await screen.findByRole("button", { name: "Model: GPT-2" }));
  await userEvent.type(screen.getByLabelText("Your own model"), "me/my-llm{Enter}");
  await heading(/my-llm get to “blue”/);
  expect(history.location.search).toBe("?tour=drink&model=me%2Fmy-llm");
  await userEvent.click(screen.getByRole("link", { name: "Layers" }));
  expect(await screen.findByRole("button", { name: "Layer 29" })).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Model: my-llm" }));
  expect(screen.getByText("used before")).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: /^GPT-2/ }));
  expect(await screen.findByRole("button", { name: "Layer 11" })).toBeTruthy();
  expect(history.location.search).toBe("?tour=drink");
});

test("a model that cannot be used says why, and the old one stays", async () => {
  open("/?tour=drink");
  await userEvent.click(await screen.findByRole("button", { name: "Model: GPT-2" }));
  await userEvent.type(screen.getByLabelText("Your own model"), "bad/model{Enter}");
  expect(await screen.findByText(/no safetensors weights/)).toBeTruthy();
  await heading(/GPT-2 get to “Mary”/);
});

test("a link to another model asks before loading it", async () => {
  open("/?tour=drink&model=me%2Fmy-llm");
  expect(await screen.findByText(/This page is about my-llm/)).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Load my-llm" }));
  await heading(/my-llm get to “blue”/);
});

test("the 3D view says what every machine reads, and heads can be switched off", async () => {
  const history = open("/?tour=drink");
  await userEvent.click(await screen.findByRole("link", { name: "3D view" }));
  await heading(/GPT-2 says “Mary”/);
  // Layers in a row that change nothing share a machine, and none is left out.
  // The first visit loads the 3D code, which takes a moment.
  const early = { name: /Layers 0–9 read “and”/ };
  await userEvent.click(await screen.findByRole("button", early, { timeout: 4000 }));
  await heading(/Layers 0–9 read “and”/);
  expect(screen.getByText("Best guess now: “Mary”. “Mary” goes from 1% to 45%.")).toBeTruthy();
  fireEvent.change(screen.getByRole("slider", { name: "Step" }), { target: { value: "0" } });
  await heading(/A sentence goes in/);
  expect(history.location.search).toBe("?tour=drink&layer=-1");
  await userEvent.click(screen.getByRole("button", { name: /Layers 10–11 read “Mary”/ }));
  expect(await screen.findByRole("heading", { name: "Layer 10 has 12 heads" })).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Head 10.7" }));
  await userEvent.click(screen.getByRole("button", { name: "Switch off" }));
  expect(await screen.findByText(/Head 10\.7 off: “Mary” 45% → 24%/)).toBeTruthy();
  await userEvent.click(screen.getByRole("link", { name: "Open layer 10" }));
  await heading(/still says “Mary”/);
  expect(history.location.search).toBe("?tour=drink&layer=10&head=7&off=10.7");
});

test("play runs the line, and it stops where you want", async () => {
  const history = open("/control?tour=drink");
  await heading(/GPT-2 says “Mary”/);
  await screen.findByRole("heading", { name: /has 12 heads/ });
  await userEvent.click(screen.getByRole("button", { name: "▶ Play" }));
  await heading(/A sentence goes in/);
  await screen.findByRole("heading", { level: 1, name: /Layers 0–9 read/ }, { timeout: 3000 });
  await userEvent.click(screen.getByRole("button", { name: "Pause" }));
  expect(history.location.search).toBe("?tour=drink&layer=0");
  expect(screen.getByRole("button", { name: "▶ Play" })).toBeTruthy();
});

test("the 3D view takes any model", async () => {
  open("/control?tour=drink&model=me%2Fmy-llm");
  await userEvent.click(await screen.findByRole("button", { name: "Load my-llm" }));
  await heading(/my-llm says “blue”/);
  expect(await screen.findByRole("button", { name: /Layers 10–29/ })).toBeTruthy();
});

test("two models answer the same sentence, side by side", async () => {
  const history = open("/?tour=drink&off=9.9");
  await userEvent.click(await screen.findByRole("link", { name: "Compare" }));
  await heading(/Put two models side by side/);
  await userEvent.click(screen.getByRole("button", { name: "Pick the second model" }));
  await userEvent.type(screen.getAllByLabelText("Your own model")[1], "me/my-llm{Enter}");
  await heading(/GPT-2 says “Mary”, my-llm says “them”/);
  expect(history.location.search).toBe("?tour=drink&off=9.9&versus=me%2Fmy-llm");
  expect(screen.getByText("GPT-2 is 45% sure, my-llm 60%.")).toBeTruthy();
  expect(screen.getByText(/differ most at “store,”: GPT-2 gave it 20%, my-llm 90%/)).toBeTruthy();
  expect(screen.getByText(/also the ones you switched off/)).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: /^Reykjavik/ }));
  expect(screen.getByRole("heading", { name: "On the way to “Reykjavik”" })).toBeTruthy();
  expect(screen.getByText(/GPT-2 needs several pieces/)).toBeTruthy();
  // Its layers open at once, because both models stay loaded.
  await userEvent.click(screen.getByRole("link", { name: "Open the layers of my-llm" }));
  await heading(/Watch my-llm get to/);
  await userEvent.click(screen.getByRole("link", { name: "Compare" }));
  await heading(/my-llm says/);
});

test("a shared comparison offers to load what is missing", async () => {
  open("/compare?tour=drink&model=me%2Fone&versus=you%2Ftwo");
  await userEvent.click(await screen.findByRole("button", { name: "Load one and two" }));
  await heading(/one says “Mary”, two says “them”/);
});

test("a second model that cannot be used says why, and the first one stays", async () => {
  open("/compare?tour=drink&versus=bad%2Fmodel");
  await userEvent.click(await screen.findByRole("button", { name: "Load model" }));
  expect((await screen.findAllByText(/no safetensors weights/)).length).toBeGreaterThan(0);
  await userEvent.click(screen.getByRole("link", { name: "Layers" }));
  await heading(/GPT-2 get to “Mary”/);
});

test("one click on a suggestion loads it next to the first model", async () => {
  open("/compare?tour=drink");
  await userEvent.click(await screen.findByRole("button", { name: /^SmolLM2-135M/ }));
  await heading(/GPT-2 says “Mary”, SmolLM2-135M says “them”/);
});

test("the speed lab times the cache and rounds the weights", async () => {
  open("/?tour=fact&off=9.9");
  await userEvent.click(await screen.findByRole("link", { name: "Speed" }));
  await heading(/makes a language model fast/);
  expect(screen.getByText(/also the ones you switched off/)).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Time both ways" }));
  expect(await screen.findByText("Remembering made GPT-2 3.0 times faster")).toBeTruthy();
  expect(screen.getByText(/40 ms instead of 120 ms/)).toBeTruthy();
  expect(screen.getByText(/Piece 3: 60 ms without \(8 read\), 10 ms with/)).toBeTruthy();
  await userEvent.click(screen.getByRole("button", { name: "Round the numbers" }));
  expect(await screen.findByText("GPT-2 still works at 25% of its size")).toBeTruthy();
  // A new sentence must not keep the old numbers.
  await userEvent.click(screen.getByRole("button", { name: "Where did the cat sit?" }));
  expect(screen.queryByText(/times faster/)).toBeNull();
});

test("a small model drafts, and slow drafts are called slow", async () => {
  const history = open("/speed?tour=fact");
  await userEvent.click(
    await screen.findByRole("button", { name: /^distilgpt2 drafts for GPT-2/ }),
  );
  await userEvent.click(await screen.findByRole("button", { name: "Run the draft" }));
  expect(await screen.findByText("GPT-2 ran 2 times instead of 5")).toBeTruthy();
  expect(screen.getByText(/was slower here: 1.5 s with the draft, 1.0 s alone/)).toBeTruthy();
  expect(screen.getByText(/75% of its guesses were kept/)).toBeTruthy();
  expect(screen.getByText("red", { exact: false, selector: "s" })).toBeTruthy();
  expect(history.location.search).toBe("?tour=fact&versus=distilbert%2Fdistilgpt2");
});

test("a drafter from another family is refused with a reason", async () => {
  open("/speed?tour=fact&versus=me%2Fmy-llm");
  await userEvent.click(await screen.findByRole("button", { name: "Load my-llm" }));
  await userEvent.click(await screen.findByRole("button", { name: "Run the draft" }));
  expect(await screen.findByText("different word pieces")).toBeTruthy();
});
