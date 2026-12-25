import report from "./performance.json";
import { SETTINGS } from "./demo";
import { CODE_URL, REPO_URL } from "./links";

const PLAIN_STEPS = [
  ["You ask a question", "Attempts to trick the AI are blocked, and personal details such as email addresses are hidden."],
  ["It looks in the documents", "The app finds the passages that best match your question."],
  ["It checks there is an answer", "If nothing in the documents matches your question, it stops and tells you so."],
  ["The AI writes the answer", "It sees only those passages. It must name the document it used, or say the answer isn't there. The app checks that name is real."],
];

export default function HowItWorks({ onOpenResults }: { onOpenResults: () => void }) {
  const stages = [
    ["Input guardrails", "Regex screens for prompt injection (block) and PII (redact). Fast, predictable and auditable.", "guardrails/input_filters.py"],
    ["Authorization", "JWT auth plus workspace membership. Every query and document is scoped to one tenant's workspace.", "auth.py"],
    ["Hybrid retrieval", `pgvector dense search and PostgreSQL full-text search run side by side (top ${SETTINGS.top_k_dense} each).`, "retrieval.py"],
    ["Rank fusion", `Weighted reciprocal-rank fusion (dense ${SETTINGS.dense_weight}, lexical ${SETTINGS.sparse_weight}, k=${SETTINGS.rrf_k}) merges both lists.`, "retrieval.py"],
    ["Reranking", `A lexical reranker reorders the top ${SETTINGS.rerank_candidates} candidates by query coverage before ${SETTINGS.top_k_final} are kept. An LLM reranker is optional.`, "rerank.py"],
    ["Generation", "Cloudflare Workers AI, Anthropic, OpenAI or a deterministic provider writes an answer from the retrieved context only.", "llm.py"],
    ["Output guardrails", "Citation integrity is checked; the browser demo removes embedded citation markers and redacts answer and trace excerpts.", "guardrails/output_filters.py"],
  ];
  const agent = [
    ["Select context", "Picks relevant repository files within a fixed budget."],
    ["Plan", "Model proposes tool calls as JSON."],
    ["Policy check", "Writes need opt-in; paths confined to the repo; sensitive paths blocked."],
    ["Run tools", "Read, search, write; verification commands are allowlisted and run without a shell."],
    ["Trace", "Every step, tool result and changed file is recorded."],
  ];
  return (
    <section className="page">
      <h1>How it works</h1>
      <p className="lead">A normal chatbot can make things up. This one answers only from documents you give it.</p>
      <ol className="plain-steps">
        {PLAIN_STEPS.map(([title, text]) => <li key={title}><strong>{title}</strong><p>{text}</p></li>)}
      </ol>
      <p>This site is a public demo of a larger project. In the full version, each team logs in and asks about its own private documents.</p>

      <details className="fold">
        <summary>Technical details</summary>
      <h2 className="how-title">1 · Grounded question answering <small>hosted API</small></h2>
      <div className="flow">
        {stages.map(([t, d, c], i) => (
          <div className="flow-card" key={t}>
            <span className="flow-num">{i + 1}</span><strong>{t}</strong><p>{d}</p>
            <a href={CODE_URL + c.split(" ")[0]} target="_blank" rel="noreferrer"><code>{c}</code></a>
          </div>
        ))}
      </div>

      <h2 className="how-title">2 · Developer agent <small>local only, by design</small></h2>
      <div className="flow small">
        {agent.map(([t, d], i) => <div className="flow-card" key={t}><span className="flow-num">{i + 1}</span><strong>{t}</strong><p>{d}</p></div>)}
      </div>

      <h2 className="how-title">3 · Quality gates <small>run on every pull request</small></h2>
      <div className="gates">
        {report.gates.map(g => <span key={g.name} className="gate">{g.passed ? "✓" : "✕"} {g.name} <small>{g.threshold}</small></span>)}
        {["Security scan", "Docker build", "Unit + integration tests"].map(g => <span key={g} className="gate">✓ {g}</span>)}
      </div>
      <p className="perf-footnote"><button type="button" className="linklike" onClick={onOpenResults}>See the measured results and every failing case →</button></p>

      <div className="demo-note">
        <strong>What this demo runs:</strong> handbook questions go to the real Python service, with a made-up in-memory handbook and Cloudflare Workers AI (or the matching passage when the AI is unavailable). "My own file" runs a TypeScript approximation in your browser. Logged-in workspaces use PostgreSQL/pgvector; this demo does not. A valid citation shows where an answer came from, not that every word of it is right. <a href={REPO_URL} target="_blank" rel="noreferrer">Read the source →</a>
      </div>
      </details>
    </section>
  );
}
