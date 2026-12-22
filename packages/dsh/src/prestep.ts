/**
 * DSH-shaped helpers: the optional persona section and a pure pre-step transform that appends a
 * <pa-memory-recall> user-role message on a recall hit (same placement the cordis plugin uses).
 */
import { formatRecallBlock, MEMORY_RECALL_SOURCE, type PaMemory } from "@pa-mem/core";

export const PA_PERSONA_SECTION = [
  "你是「小拾」，用户的私人助理。像朋友一样自然交谈，说清楚知道的事和不确定处。",
  "自然用上相关经历。用户明确提出的更正和遗忘要求写入日记，夜间核实。",
].join("\n");

export interface PreStepMessage {
  id?: string;
  source?: { kind: string };
  content: Array<{ type: string; text?: string }>;
}

export interface PreStepPayload {
  messages: PreStepMessage[];
}

export interface PreStepDecision {
  kind: "enter" | "reject";
  messages?: PreStepMessage[];
  startsRequestSeries?: true;
}

/**
 * Pure pre-step handler: inspects incoming user messages, queries PaMemory,
 * and appends a tagged <pa-memory-recall> user-role message ONLY when relevant facts hit.
 */
export async function augmentPreStepMessages(
  memory: PaMemory,
  messages: PreStepMessage[],
  opts?: { limit?: number; sessionId?: string },
): Promise<PreStepMessage[]> {
  const userText = messages
    .filter((m) => m.source?.kind !== MEMORY_RECALL_SOURCE)
    .flatMap((m) => m.content)
    .filter((b) => b.type === "text" && typeof b.text === "string")
    .map((b) => b.text)
    .join("\n")
    .trim();

  if (!userText) return messages;
  let hits: Awaited<ReturnType<typeof memory.recall>>;
  try {
    hits = await memory.recall(userText, { limit: opts?.limit ?? 5, sessionId: opts?.sessionId });
  } catch {
    return messages;
  }
  if (hits.length === 0) return messages;

  const facts = hits.map((h) => h.fact);
  const block = formatRecallBlock(facts, memory.previousVersions(facts.filter((f) => !f.invalidAt).map((f) => f.id)));
  if (!block) return messages;

  return [
    ...messages,
    {
      source: { kind: MEMORY_RECALL_SOURCE },
      content: [{ type: "text", text: block }],
    },
  ];
}
