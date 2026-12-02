// Minimal typings for the DSH peer packages, used only for typechecking this repo; the DSH runtime provides them.
declare module "@deepseek-ai/cordis" {
  export interface Context {
    on(event: string, listener: (...args: any[]) => any, options?: { prepend?: boolean }): () => void;
    tools: { register(tool: unknown, options?: { when?: (context: { agent?: { ctx?: Context; session: { id: string } } }) => boolean }): () => void };
    get(name: "agentPresets"): { composedPreset(ctx: Context): string | undefined } | undefined;
    provide(name: string, value: unknown): void;
    effect(setup: () => () => Promise<void>): () => Promise<void>;
  }
}
declare module "@deepseek-ai/schemastery" {
  interface Schema<T = any> {
    (value: unknown): T;
    required(): Schema<T>;
    default(v: unknown): Schema<T>;
  }
  const Schema: {
    array<T>(item: Schema<T>): Schema<T[]>;
    object(o: Record<string, Schema>): Schema<any>;
    string(): Schema<string>;
    number(): Schema<number>;
    boolean(): Schema<boolean>;
    union(xs: unknown[]): Schema<any>;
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
