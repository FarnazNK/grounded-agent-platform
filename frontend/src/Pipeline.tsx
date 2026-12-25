import type { QueryResult, Step } from "./demo";

const STATUS_LABEL: Record<Step["status"], string> = { pass: "Passed", block: "Stopped", sanitize: "Redacted", info: "Done" };

export default function Pipeline({ result }: { result: QueryResult }) {
  return (
    <div className="pipeline">
      <ol className="steps">
        {result.steps.map((s, i) => (
          <li key={s.id} className={"step " + s.status}>
            <span className="step-dot">{s.status === "block" ? "✕" : s.status === "sanitize" ? "!" : i + 1}</span>
            <div className="step-body">
              <div className="step-head"><strong>{s.title}</strong><span className={"pill " + s.status}>{STATUS_LABEL[s.status]}</span><span className="step-ms">{s.ms.toFixed(2)} ms</span></div>
              <p>{s.detail}</p>
              <code>{s.code}</code>
            </div>
          </li>
        ))}
      </ol>
      {result.candidates.length > 0 && (
        <div className="candidates">
          <div className="candidates-title">Retrieval candidates <small>— fused from both searches, then reranked</small></div>
          <div className="cand-row cand-head"><span>CHUNK</span><span>DENSE RANK</span><span>LEXICAL RANK</span><span>RERANK SCORE</span></div>
          {result.candidates.slice(0, 8).map(c => (
            <div className={"cand-row" + (c.selected ? " selected" : "")} key={c.chunk_id}>
              <span className="cand-name">{c.selected ? "✓ " : ""}{c.source_name}<small>{c.content.slice(0, 70)}…</small></span>
              <span>{c.dense_rank ?? "—"}</span>
              <span>{c.lexical_rank ?? "—"}</span>
              <span title={`Fused score ${c.fused_score.toFixed(2)}`}><span className="bar"><span style={{ width: `${Math.round((c.rerank_score ?? c.fused_score) * 100)}%` }} /></span>{(c.rerank_score ?? c.fused_score).toFixed(2)}</span>
            </div>
          ))}
        </div>
      )}
    </div>
  );
}
