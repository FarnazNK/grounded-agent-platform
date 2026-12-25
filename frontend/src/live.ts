export type LiveResult = {
  answer: string;
  refusal: boolean;
  generation_provider?: string | null;
  grounded: boolean;
  citations: string[];
  chunks: { chunk_id: string; source_name: string; content: string }[];
  latency: { total_ms: number };
};

/** Turn API text into something a visitor can read: no citation markers or redaction codes. */
export function readable(text: string): string {
  return text
    .replace(/^Answer derived from tenant-scoped corpus only:\s*/, "")
    .replace(/\s*\[source:[^\]]*\]/gi, "")
    .replace(/\[REDACTED_[A-Z_]+\]/g, "(contact details hidden)")
    .trim();
}

export function isLiveResult(value: unknown): value is LiveResult {
  const r = value as LiveResult | null;
  return !!r && typeof r.answer === "string" && typeof r.refusal === "boolean"
    && typeof r.grounded === "boolean" && typeof r.latency?.total_ms === "number"
    && Array.isArray(r.citations) && r.citations.every(c => typeof c === "string")
    && Array.isArray(r.chunks) && r.chunks.every(c => typeof c?.source_name === "string" && typeof c.content === "string");
}

/** Ask the hosted service. Throws an Error whose message can be shown to the visitor. */
export async function askHandbook(question: string): Promise<LiveResult> {
  let response: Response;
  try {
    response = await fetch("/api/demo/ask", {
      method: "POST", credentials: "omit", cache: "no-store",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }), signal: AbortSignal.timeout(30000),
    });
  } catch {
    throw new Error("The service did not respond. Check your connection and try again.");
  }
  if (response.status === 429) throw new Error("Too many questions right now. Wait a minute and try again.");
  if (response.status === 422) throw new Error("Please ask a question between 3 and 300 characters long.");
  const data = response.ok ? await response.json().catch(() => null) : null;
  if (!isLiveResult(data?.result)) throw new Error("The service is not available right now. Try again in a few minutes.");
  return data.result;
}
