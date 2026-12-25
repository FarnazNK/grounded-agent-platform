import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";
import ts from "typescript";

const source = readFileSync(new URL("../src/live.ts", import.meta.url), "utf8");
const js = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext },
}).outputText;
const { askHandbook, readable } = await import("data:text/javascript;base64," + Buffer.from(js).toString("base64"));

const result = {
  answer: "You get 20 days. [source: time-off.md]", refusal: false, grounded: true,
  citations: ["time-off.md"], chunks: [], latency: { total_ms: 5 },
};
const reply = (status, body) => { globalThis.fetch = async () => new Response(body, { status }); };

test("answers are shown without markers or redaction codes", () => {
  assert.equal(readable(result.answer), "You get 20 days.");
  assert.equal(readable("Answer derived from tenant-scoped corpus only: Email [REDACTED_EMAIL]. [source: a.md]"), "Email (contact details hidden).");
});

test("the question is sent and the result returned", async () => {
  let sent;
  globalThis.fetch = async (url, init) => { sent = { url, init }; return new Response(JSON.stringify({ result })); };
  assert.deepEqual(await askHandbook("How many vacation days?"), result);
  assert.equal(sent.url, "/api/demo/ask");
  assert.deepEqual(JSON.parse(sent.init.body), { question: "How many vacation days?" });
});

test("failures give a message a visitor can act on", async () => {
  reply(429, "{}");
  await assert.rejects(askHandbook("abc"), /Wait a minute/);
  reply(500, "oops");
  await assert.rejects(askHandbook("abc"), /not available/);
  reply(200, "<html></html>");
  await assert.rejects(askHandbook("abc"), /not available/);
  reply(200, JSON.stringify({ result: { answer: "x" } }));
  await assert.rejects(askHandbook("abc"), /not available/);
  globalThis.fetch = async () => { throw new TypeError("network"); };
  await assert.rejects(askHandbook("abc"), /did not respond/);
});
