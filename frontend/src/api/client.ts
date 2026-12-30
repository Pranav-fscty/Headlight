import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import type { components } from "./schema";

type Schemas = components["schemas"];
export type Health = Schemas["Health"];
export type RunResult = Schemas["RunResult"];
export type HeadsResult = Schemas["HeadsResult"];
export type AttentionResult = Schemas["AttentionResult"];
export type CompareResult = Schemas["CompareResult"];
export type CacheResult = Schemas["CacheResult"];
export type DraftResult = Schemas["DraftResult"];
export type BitsResult = Schemas["BitsResult"];
type LoadStarted = Schemas["LoadStarted"];

async function call<T>(path: string, body?: object): Promise<T> {
  const response = await fetch(
    path,
    body && {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    },
  );
  if (!response.ok) {
    const { detail } = await response.json().catch(() => ({ detail: null }));
    throw new Error(
      typeof detail === "string" ? detail : `The server answered ${response.status}.`,
    );
  }
  return response.json() as Promise<T>;
}

const settled = (health?: Health) => health && health.models.length > 0 && !health.loading;

/** The model with this name, if it is loaded. */
export const loadedModel = (health: Health | undefined, name: string) =>
  health?.models.find((m) => m.name === name);

export function useHealth() {
  return useQuery({
    queryKey: ["health"],
    queryFn: () => call<Health>("/api/health"),
    refetchInterval: (query) => (settled(query.state.data) ? 15_000 : 1_000),
    retry: false,
  });
}

/** Starts loading what is missing, and lets go of the rest. Follow it with useHealth. */
export function useLoadModel() {
  const client = useQueryClient();
  return useMutation({
    mutationFn: (names: string[]) => call<LoadStarted>("/api/model", { names }),
    onSuccess: ({ health }) => client.setQueryData(["health"], health),
  });
}

/** One sentence on one model. */
export interface Subject {
  model: string;
  text: string;
}

/**
 * Asks the model once it has loaded. Results never go stale, because the same question always gets
 * the same answer. While heads are switched on or off, the old numbers stay up until the new ones
 * arrive. A new sentence starts empty.
 */
function useModel<T extends object>(path: string, { model, text }: Subject, body: object | null) {
  const ready = loadedModel(useHealth().data, model) !== undefined;
  return useQuery<T>({
    queryKey: [path, model, text, body],
    queryFn: () => call<T>(`/api/${path}`, { model, text, ...body }),
    enabled: ready && body !== null,
    staleTime: Number.POSITIVE_INFINITY,
    retry: false,
    placeholderData: (old, query) =>
      query?.queryKey[1] === model && query?.queryKey[2] === text ? old : undefined,
  });
}

export function useModelRun(on: Subject, off: string[], answer?: string, rival?: string) {
  return useModel<RunResult>("run", on, { off, answer, rival });
}

/** Pass no answer to wait. Takes a few seconds, because it switches off every head in turn. */
export function useHeads(on: Subject, off: string[], answer?: number, show: string[] = []) {
  return useModel<HeadsResult>("heads", on, answer === undefined ? null : { off, answer, show });
}

/** Layer -1 is the input, which has no heads. */
export function useAttention(on: Subject, off: string[], layer: number) {
  return useModel<AttentionResult>("attention", on, layer < 0 ? null : { off, layer });
}

/** The same sentence on two models. Waits until both have loaded. */
export function useCompare(models: string[], text: string) {
  const health = useHealth().data;
  return useQuery({
    queryKey: ["compare", models, text],
    queryFn: () => call<CompareResult>("/api/compare", { models, text }),
    enabled: new Set(models).size === 2 && models.every((name) => loadedModel(health, name)),
    staleTime: Number.POSITIVE_INFINITY,
    retry: false,
  });
}

interface Experiments {
  cache: CacheResult;
  draft: DraftResult;
  bits: BitsResult;
}

/** The speed lab only runs when asked, because it keeps the computer busy and times itself. */
export function useExperiment<K extends keyof Experiments>(kind: K, body: object) {
  return useMutation({
    mutationFn: (more: object = {}) =>
      call<Experiments[K]>(`/api/speed/${kind}`, { ...body, ...more }),
  });
}
