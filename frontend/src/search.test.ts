import { expect, test } from "vitest";
import { parseSearch, stringifySearch, toggleHeads, validateSearch } from "./search";

test("a link survives the round trip and stays readable", () => {
  const run = { tour: "drink", layer: 9, off: ["9.9", "10.0"] };
  const link = stringifySearch(run);
  expect(link).toBe("?tour=drink&layer=9&off=9.9,10.0");
  expect(validateSearch(parseSearch(link))).toEqual(run);
});

test("head 10.10 is not mistaken for 10.1", () => {
  expect(validateSearch(parseSearch("?off=10.10,10.1"))).toEqual({ off: ["10.10", "10.1"] });
});

test("nonsense in a link is dropped", () => {
  expect(validateSearch(parseSearch("?tour=nope&layer=1000&off=9.x,x,,3.0"))).toEqual({
    off: ["3.0"],
  });
  expect(validateSearch(parseSearch("?layer=-1"))).toEqual({ layer: -1 });
});

test("a group switches off together and back on together", () => {
  expect(toggleHeads(["9.9"], ["9.6", "9.9"])).toEqual(["9.6", "9.9"]);
  expect(toggleHeads(["2.2", "9.6", "9.9"], ["9.6", "9.9"])).toEqual(["2.2"]);
  expect(toggleHeads(["9.6"], ["9.6"])).toBeUndefined();
});

test("a head needs its layer, and a word has to be a number", () => {
  expect(validateSearch({ layer: "9", head: "0", word: "3" })).toEqual({
    layer: 9,
    head: 0,
    word: 3,
  });
  expect(validateSearch({ head: "4", word: "x" })).toEqual({});
});
