// Minimal typings for the DSH peer packages, used only for typechecking this repo; the DSH runtime provides them.
declare module "@deepseek-ai/cordis" {
  export interface Context {
    on(event: "tools/execute", listener: (exec: { name: string; callId: string; agent?: {session: {id: string}} }, next: () => Promise<{isError: boolean; value?: unknown}>) => Promise<unknown>): () => void;
    on(event: "tools/pre-execute", listener: (exec: { name: string; agent?: {session: {id: string}} }, next: () => Promise<{kind: string}>) => Promise<unknown>): () => void;
    on(event: "agent/pre-step", listener: (payload: {step: number}, next: () => Promise<unknown>) => Promise<unknown>): () => void;
    on<Args extends unknown[]>(event: string, listener: (...args: Args) => unknown, options?: { prepend?: boolean }): () => void;
    tools: { get?(name: string, agent: unknown): unknown; register(tool: unknown, options?: { when?: (context: { agent?: { ctx?: Context; session: { id: string } } }) => boolean }): () => void };
    get(name: "agentPresets"): { composedPreset(ctx: Context): string | undefined } | undefined;
    provide(name: string, value: unknown): void;
    effect(setup: () => () => Promise<void>): () => Promise<void>;
  }
}
declare module "@deepseek-ai/schemastery" {
  interface Schema<T = unknown> {
    (value: unknown): T;
    required(): Schema<T>;
    default(v: unknown): Schema<T>;
  }
  const Schema: {
    array<T>(item: Schema<T>): Schema<T[]>;
    object<T extends Record<string, Schema>>(o: T): Schema<{ [K in keyof T]: ReturnType<T[K]> }>;
    string(): Schema<string>;
    number(): Schema<number>;
    natural(): Schema<number>;
    boolean(): Schema<boolean>;
    union<T>(xs: T[]): Schema<T>;
  };
  export default Schema;
  export type { Schema };
}
declare module "@deepseek-ai/dsh-tools" {
  export type ParameterSchemaSpec = Record<string, unknown>;
  export function defineTool(def: Record<string, unknown>): unknown;
}
declare module "@deepseek-ai/dsh-llm" {
  export function createUserMessage(m: unknown): unknown;
}
