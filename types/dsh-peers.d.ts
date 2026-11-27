// Minimal typings for the DSH peer packages, used only for typechecking this repo; the DSH runtime provides them.
declare module "@deepseek-ai/cordis" {
  export interface Context {
    on(event: string, listener: (...args: any[]) => any): () => void;
    tools: { register(tool: unknown): () => void };
  }
}
declare module "@deepseek-ai/schemastery" {
  interface Schema<T = any> {
    required(): Schema<T>;
    default(v: unknown): Schema<T>;
  }
  const Schema: {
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
  export function defineTool(def: Record<string, unknown>): unknown;
}
declare module "@deepseek-ai/dsh-llm" {
  export function createUserMessage(m: unknown): unknown;
}
