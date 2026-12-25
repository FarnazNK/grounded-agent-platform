import report from "./performance.json";

const REPO_URL = "https://github.com/FarnazNK/grounded-agent-platform";

type Count = { passed: number; total: number } | null;

const MISS_LABEL: Record<string, string> = {
  wrong_source: "Cited the wrong document",
  answered_unsupported: "Answered a question the documents don't support",
  did_not_abstain: "Answered instead of saying the documents don't cover it",
  refused_answerable: "Refused an answerable question",
  refused_unlabelled: "Refused a question the set doesn't label for refusal",
};

function pct(value: number | null | undefined) {
  return value == null ? "—" : value.toFixed(2);
}

function ratio(count: Count) {
  return count ? `${count.passed} of ${count.total}` : "—";
}

export default function Performance() {
  const sets = report.sets;
  const tuning = sets.find(s => s.id === "hr_full");
  const holdout = sets.find(s => s.id === "hr_holdout");
  const refusal = sets.find(s => s.id === "refusal_holdout");
  const failedGates = report.gates.filter(g => !g.passed).length;

  const headline = [
    { label: `Retrieval recall@${report.config.top_k}`, value: pct(holdout?.retrieval_recall), note: `held-out set, ${holdout?.answerable} answerable questions` },
    { label: "Correct document cited", value: pct(holdout?.citation_correctness), note: "held-out set, never tuned against" },
    { label: "Unsupported questions refused", value: ratio(refusal?.refused_when_unsupported ?? null), note: "refusal held-out set" },
    { label: "Query latency p95", value: `${report.latency.p95_ms} ms`, note: `${report.latency.requests} requests, cache cleared` },
  ];

  return (
    <section className="documents-area perf">
      <div className="page-heading">
        <div>
          <span className="eyebrow">MEASURED, NOT CLAIMED</span>
          <h1>Test results</h1>
          <p>
            How often it finds the right document, and how often it correctly refuses. Results from the evaluation suite that runs on every pull request, over a {report.config.corpus_documents}-document policy corpus.
            CI regenerates these numbers and fails if this page is out of date. Measured on {report.measured_on} at commit{" "}
            <a href={`${REPO_URL}/commit/${report.source_commit}`} target="_blank" rel="noreferrer"><code>{report.source_commit}</code></a>.
          </p>
        </div>
      </div>

      <div className="perf-cards">
        {headline.map(h => (
          <div className="perf-card" key={h.label}>
            <span className="perf-label">{h.label}</span>
            <strong>{h.value}</strong>
            <small>{h.note}</small>
          </div>
        ))}
      </div>

      <div className="demo-note perf-scope">
        <strong>What these numbers measure:</strong> retrieval, reranking, citations, refusals and guardrails, using the backend's deterministic
        providers (reranker: <code>{report.config.reranker}</code>). They don't measure the wording of answers from a hosted model; that is
        what the real-model evaluation with an LLM judge is for (<code>scripts/run_model_eval.py</code>). Latency is in-process, without a
        network or a hosted model.
      </div>

      <h2 className="how-title">Evaluation sets</h2>
      <div className="perf-table" role="table" aria-label="Evaluation results by set">
        <div className="perf-row perf-head" role="row">
          <span>SET</span><span>QUESTIONS</span><span>RECALL@{report.config.top_k}</span><span>MRR</span><span>CORRECT CITATION</span>
          <span>REFUSED WHEN UNSUPPORTED</span><span>ANSWERABLE REFUSED</span>
        </div>
        {sets.map(s => (
          <div className="perf-row" role="row" key={s.id}>
            <span className="perf-set"><strong>{s.label}</strong><small>{s.role}</small></span>
            <span>{s.cases}</span>
            <span>{pct(s.retrieval_recall)}</span>
            <span>{pct(s.mrr)}</span>
            <span>{pct(s.citation_correctness)}</span>
            <span>{ratio(s.refused_when_unsupported)}{s.abstained_when_not_covered ? <small>said "not covered": {ratio(s.abstained_when_not_covered)}</small> : null}</span>
            <span>{s.answerable_refused ? `${s.answerable_refused.count} of ${s.answerable_refused.total}` : "—"}</span>
          </div>
        ))}
      </div>
      {tuning && holdout && (
        <p className="perf-footnote">
          The tuning set scores higher than the held-out set ({pct(tuning.citation_correctness)} vs {pct(holdout.citation_correctness)} correct
          citations). The held-out number is the one to trust.
        </p>
      )}

      <h2 className="how-title">CI gates <small>{failedGates === 0 ? "all passing" : `${failedGates} failing`}</small></h2>
      <div className="perf-table gates-table" role="table" aria-label="CI gates">
        <div className="perf-row perf-head" role="row"><span>GATE</span><span>THRESHOLD</span><span>CURRENT</span><span>STATUS</span></div>
        {report.gates.map(g => (
          <div className="perf-row" role="row" key={g.name}>
            <span>{g.name}</span>
            <span><code>{g.threshold}</code></span>
            <span>{g.value ?? report.latency.p95_ms}</span>
            <span><span className={"pill " + (g.passed ? "ready" : "failed")}>{g.passed ? "Passing" : "Failing"}</span></span>
          </div>
        ))}
      </div>

      <h2 className="how-title">Where it still fails <small>{report.misses.length} cases</small></h2>
      <p className="perf-footnote">
        Every case the system gets wrong, straight from the reports. Most come from two known gaps: the evidence gate checks keywords rather than
        meaning, so questions close to a covered topic still get answered; and similar policies sometimes outrank the right one.
      </p>
      <div className="perf-table misses-table" role="table" aria-label="Failing cases">
        <div className="perf-row perf-head" role="row"><span>QUESTION</span><span>WHAT WENT WRONG</span><span>SET</span></div>
        {report.misses.map(m => (
          <div className="perf-row" role="row" key={m.dataset + m.case_id}>
            <span>{m.question}</span>
            <span>{MISS_LABEL[m.kind] ?? m.kind}</span>
            <span><code>{m.dataset}</code></span>
          </div>
        ))}
      </div>

      <div className="demo-note">
        Reproduce locally with <code>make performance-report</code>. Datasets are in{" "}
        <a href={`${REPO_URL}/tree/feature/react-workspace-ui/data/eval_datasets`} target="_blank" rel="noreferrer"><code>data/eval_datasets</code></a>;
        the per-case reports are uploaded as artifacts on every CI run.
      </div>
    </section>
  );
}
