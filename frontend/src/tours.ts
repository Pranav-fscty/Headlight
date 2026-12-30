import drink from "../../tours/drink.json";
import fact from "../../tours/fact.json";
import repeat from "../../tours/repeat.json";

export interface HeadGroup {
  id: string;
  name: string;
  heads: string[];
  job: string;
}

export interface Tour {
  id: string;
  title: string;
  prompt: string;
  /** With its leading space, because " Mary" and "Mary" are different tokens. */
  answer: string;
  rival: string;
  source: { label: string; url: string } | null;
  groups: HeadGroup[];
  /** Heads to measure even when their own effect is small. */
  show: string[];
}

export const TOURS: Tour[] = [drink, repeat, fact];

export function tourById(id: string): Tour {
  return TOURS.find((t) => t.id === id) ?? (drink as Tour);
}
