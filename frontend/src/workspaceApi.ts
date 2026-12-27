// Keep the workspace bearer token in memory. Never persist it in browser storage.
export type Role = "viewer" | "editor" | "admin";
export type Membership = { workspace: { id: string; name: string; slug: string; index_version: number }; organization: { id: string; name: string }; role: Role };
export type User = { user_id: string; email: string };
export type DocumentInfo = { id: string; workspace_id: string; source_name: string; media_type: string; file_size: number; status: "pending" | "processing" | "ready" | "failed" | "deleted"; updated_at: string; error_message: string | null };
export type Job = { id: string; status: string; error_message: string | null };
export type DocumentReply = { document: DocumentInfo; job: Job | null };
export type Query = { request_id: string; answer: string; citations: string[]; chunks: { chunk_id: string; source_name: string; content: string; fused_score: number; vector_score: number | null; lexical_score: number | null }[]; refusal: boolean; grounded: boolean; grounding_issue: string | null; sanitized_query: string | null; generation_provider: string | null; cached: boolean; latency: { total_ms: number; retrieval_ms: number; llm_ms: number; rerank_ms: number }; usage: { prompt_tokens: number; completion_tokens: number } };
type Fact<T> = { value: T; quote: string };
export type Extraction = { document_id: string; status: "valid"; schema: "policy_facts"; data: { policy_name: Fact<string>; applies_to: Fact<string>[]; numeric_limits: { label: string; value: number; unit: string; quote: string }[]; approval_required: Fact<boolean> | null }; attempts: number; provider: string; latency_ms: number };
export class ApiError extends Error {
  constructor(public status: number, message: string) { super(message); this.name = "ApiError"; }
}
export async function request<T>(path: string, token?: string, init: RequestInit = {}): Promise<T> {
  const headers = new Headers(init.headers);
  headers.set("Accept", "application/json");
  if (token) headers.set("Authorization", "Bearer " + token);
  if (typeof init.body === "string") headers.set("Content-Type", "application/json");
  let res: Response;
  try {
    res = await fetch("/api/workspace" + path, { ...init, headers, credentials: "omit", cache: "no-store", redirect: "error", signal: init.signal ?? AbortSignal.timeout(65000) });
  } catch (e) {
    if (init.signal?.aborted) throw e;
    throw new ApiError(0, "The service did not respond. Check your connection. Before retrying a document change, refresh the library.");
  }
  const body = await res.json().catch(() => null);
  if (!res.ok) {
    const fallback: Record<number, string> = { 401: "Your sign-in is invalid or has expired.", 403: "You do not have permission for this action.", 422: "The request could not be validated.", 429: "Too many requests. Please try again later." };
    throw new ApiError(res.status, typeof body?.message === "string" ? body.message : fallback[res.status] ?? "The service returned an error (" + res.status + ").");
  }
  if (!body || typeof body !== "object") throw new ApiError(0, "The service returned an unexpected response.");
  return body as T;
}
const scope = (id: string) => "?workspace_id=" + encodeURIComponent(id);
const docPath = (id: string) => "/documents/" + encodeURIComponent(id);
const json = (body: unknown): RequestInit => ({ method: "POST", body: JSON.stringify(body) });
export const api = {
  login: (email: string, password: string) => request<{ access_token: string; token_type: string }>("/auth/login", undefined, json({ email, password })),
  me: (token: string) => request<User>("/auth/me", token),
  memberships: (token: string) => request<{ workspaces: Membership[] }>("/workspaces", token),
  documents: (token: string, workspace: string, signal?: AbortSignal) => request<{ documents: DocumentInfo[] }>("/documents" + scope(workspace), token, { signal }),
  upload: (token: string, workspace: string, file: File) => {
    const body = new FormData();
    const mime: Record<string,string> = { txt: "text/plain", md: "text/markdown", pdf: "application/pdf", json: "application/json" };
    const ext = file.name.split(".").pop()?.toLowerCase() ?? "";
    body.append("file", mime[ext] ? new File([file], file.name, {type: mime[ext]}) : file);
    return request<DocumentReply>("/documents/upload" + scope(workspace), token, { method: "POST", body });
  },
  reindex: (token: string, workspace: string, id: string) => request<DocumentReply>(docPath(id) + "/reindex" + scope(workspace), token, { method: "POST" }),
  remove: (token: string, workspace: string, id: string) => request<DocumentReply>(docPath(id) + scope(workspace), token, { method: "DELETE" }),
  ask: (token: string, workspace: string, query: string) => request<{ result: Query }>("/query", token, json({ workspace_id: workspace, query })),
  extract: (token: string, workspace: string, id: string) => request<Extraction>(docPath(id) + "/extract", token, json({ workspace_id: workspace, schema: "policy_facts" })),
  job: (token: string, workspace: string, id: string) => request<{job: Job}>("/ingestions/" + encodeURIComponent(id) + scope(workspace), token),
};
