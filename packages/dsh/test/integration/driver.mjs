import { appendFileSync } from "node:fs";
import { createServer } from "node:http";
import { createUserMessage } from "@deepseek-ai/dsh-llm";
import { defineTool } from "@deepseek-ai/dsh-tools";

export const inject = ["agents", "tools"];

export function apply(ctx) {
  ctx.tools.register(defineTool({
    name: "im_send",
    description: "Fixture for sending a message to the user",
    parameters: { text: { type: "string", required: true }, options: { type: "array", items: { type: "string" } } },
    output: { schema: { type: "string" }, render: (_args, text) => [{ type: "text", text }] },
    async execute() { return "sent"; },
  }));
  ctx.on("session/event", (session, event) => {
    if (event.type === "turn/end") {
      appendFileSync(process.env.SMOKE_TURNS, JSON.stringify({ sessionId: session.id, ...event.data }) + "\n");
    }
  });
  const server = createServer(async (req, res) => {
    const agent = ctx.agents.get("pa-main");
    if (!agent) {
      res.writeHead(503).end();
      return;
    }
    let text = "";
    for await (const chunk of req) text += chunk;
    const kind = req.url === "/event" ? "pa-agentmsg" : "user";
    const message = createUserMessage({ source: { kind }, content: [{ type: "text", text }] });
    if (req.method === "POST") agent.steer(message);
    res.end(agent.status);
  });
  server.listen(Number(process.env.SMOKE_DRIVER_PORT), "127.0.0.1");
  ctx.on("dispose", () => server.close());
}
