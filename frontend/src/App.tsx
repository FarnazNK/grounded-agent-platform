import { useEffect, useRef, useState } from "react";
import {
  runPipeline, SAMPLE_DOCUMENTS, SUGGESTIONS,
  type DemoDocument, type QueryResult, type StepStatus,
} from "./demo";

const REPO = "https://github.com/FarnazNK/grounded-agent-platform";
const PAGES = { ask: "Workbench", documents: "Source library", how: "Architecture" };
type Page = keyof typeof PAGES;
type Run = { question: string; result: QueryResult };

const SCENARIOS = [
  { label: "Find an answer", question: SUGGESTIONS[0], hint: "Follow a citation to its source" },
  { label: "Watch a search retry", question: "What is RRF?", hint: "See how the agent recovers missing evidence" },
  { label: "Check privacy", question: SUGGESTIONS[1], hint: "See contact details redacted" },
  { label: "Trigger a refusal", question: SUGGESTIONS[2], hint: "See the input guard stop a request" },
];
const STATUS: Record<StepStatus, string> = {
  pass: "Passed", info: "Complete", sanitize: "Redacted", block: "Stopped",
};

function currentPage(): Page {
  const hash = window.location.hash;
  if (hash === "#documents") return "documents";
  if (hash === "#how") return "how";
  return "ask";
}

function Trace({ result }: { result: QueryResult }) {
  return (
    <details className="trace">
      <summary>Pipeline trace <span>{result.steps.length} steps · {result.latency.total_ms.toFixed(1)} ms in browser</span></summary>
      <ol className="steps">
        {result.steps.map((step) => (
          <li key={step.id}>
            <div><strong>{step.title}</strong><span className={`state ${step.status}`}>{STATUS[step.status]}</span></div>
            <p>{step.detail}</p>
            <code>{step.code}</code>
          </li>
        ))}
      </ol>
      {result.candidates.length > 0 && (
        <div className="table-scroll" tabIndex={0} role="region" aria-label="Retrieval rankings">
          <table>
            <caption>Retrieval rankings · latest search</caption>
            <thead><tr><th scope="col">Source</th><th scope="col">Dense rank</th><th scope="col">Lexical rank</th><th scope="col">Fused score</th></tr></thead>
            <tbody>{result.candidates.slice(0, 8).map((candidate) => (
              <tr key={candidate.chunk_id}>
                <th scope="row">{candidate.source_name}{candidate.selected && <small>Used in answer</small>}</th>
                <td>{candidate.dense_rank ?? "—"}</td>
                <td>{candidate.lexical_rank ?? "—"}</td>
                <td>{candidate.fused_score.toFixed(2)}</td>
              </tr>
            ))}</tbody>
          </table>
        </div>
      )}
    </details>
  );
}

function Review({ run }: { run: Run }) {
  const { result, question } = run;
  const [activeCitation, setActiveCitation] = useState(0);
  const citationTitle = useRef<HTMLHeadingElement>(null);
  const selected = result.citations[activeCitation];
  const outcome = result.blocked ? "Blocked by input guard" : result.refusal ? "Insufficient evidence" : "Grounded answer";

  function openCitation(index: number) {
    setActiveCitation(index);
    citationTitle.current?.focus();
  }

  return (
    <div className="review">
      <article className="answer">
        <span className={`state ${result.refusal ? "block" : "pass"}`}>{outcome}</span>
        <h2 className="run-question">{question}</h2>
        <div className="answer-copy">
          {result.answer.split(/(\[source: [^\]]+\])/g).map((part, index) => {
            const number = result.citations.indexOf(part.slice(9, -1));
            return index % 2 === 1 && number >= 0
              ? <button key={index} type="button" className="reference" aria-label={`Inspect source ${number + 1}: ${result.citations[number]}`} onClick={() => openCitation(number)}>{number + 1}</button>
              : part;
          })}
        </div>
        <Trace result={result} />
      </article>
      <aside className="evidence" aria-label="Answer evidence">
        <h3 ref={citationTitle} tabIndex={-1}>Source evidence <span>{result.citations.length}</span></h3>
        {selected ? <>
          <div className="source-list">
            {result.citations.map((source, index) => (
              <button key={source} type="button" aria-pressed={index === activeCitation} onClick={() => setActiveCitation(index)}>
                <span>{index + 1}</span>{source}
              </button>
            ))}
          </div>
          <div className="passages" aria-live="polite">
            {result.chunks.filter((chunk) => chunk.source_name === selected).map((chunk) => <blockquote key={chunk.chunk_id}>{chunk.content}</blockquote>)}
          </div>
        </> : <p>{result.blocked ? "The input guard stopped this run before retrieval." : "No passage met the evidence threshold for this question."}</p>}
      </aside>
    </div>
  );
}

export default function App() {
  const [page, setPage] = useState(currentPage);
  const [documents, setDocuments] = useState(SAMPLE_DOCUMENTS);
  const [runs, setRuns] = useState<Run[]>([]);
  const [selectedRun, setSelectedRun] = useState(0);
  const [question, setQuestion] = useState("");
  const [notice, setNotice] = useState<{ text: string; error?: boolean }>();
  const upload = useRef<HTMLInputElement>(null);
  const heading = useRef<HTMLHeadingElement>(null);
  const resultRegion = useRef<HTMLDivElement>(null);
  const focusResult = useRef(false);

  useEffect(() => {
    const handleHash = () => {
      if (window.location.hash === "#main") return;
      setPage(currentPage());
      requestAnimationFrame(() => heading.current?.focus());
    };
    window.addEventListener("hashchange", handleHash);
    return () => window.removeEventListener("hashchange", handleHash);
  }, []);

  useEffect(() => {
    if (focusResult.current) {
      resultRegion.current?.focus();
      focusResult.current = false;
    }
  }, [runs, selectedRun]);

  function send(value: string) {
    const text = value.trim();
    if (!text) return;
    const result = runPipeline(text, documents);
    focusResult.current = true;
    setRuns((previous) => [{ question: text, result }, ...previous]);
    setSelectedRun(0);
    setQuestion("");
  }

  async function addFile(file?: File) {
    if (upload.current) upload.current.value = "";
    if (!file) return;
    if (!/\.(txt|md)$/i.test(file.name) || file.size > 200 * 1024) {
      setNotice({ text: "Choose a .txt or .md file up to 200 KB.", error: true });
      return;
    }
    try {
      const text = (await file.text()).trim();
      if (!text) {
        setNotice({ text: "This file contains no text.", error: true });
        return;
      }
      const document: DemoDocument = { id: crypto.randomUUID(), text, source_name: file.name, status: "local", file_size: file.size, updated_at: new Date().toISOString() };
      setDocuments((previous) => [document, ...previous.filter((item) => item.status !== "local" || item.source_name !== file.name)]);
      setNotice({ text: `${file.name} is ready to query.` });
    } catch {
      setNotice({ text: "The browser couldn’t read this file. Try adding it again.", error: true });
    }
  }

  return (
    <>
      <a href="#main" className="skip">Skip to content</a>
      <header className="masthead">
        <div className="frame mast-inner">
          <a className="brand" href="#ask"><span className="mark" aria-hidden="true" />Grounded Agent</a>
          <nav aria-label="Main navigation">
            {(Object.entries(PAGES) as [Page, string][]).map(([key, label]) => (
              <a key={key} href={`#${key}`} aria-current={page === key ? "page" : undefined}>{label}</a>
            ))}
          </nav>
          <a className="repo" href={REPO}>GitHub <span aria-hidden="true">↗</span></a>
        </div>
      </header>
      <main id="main" className="frame" tabIndex={-1}>
        {page === "ask" && <>
          <div className="intro">
            <div><p className="mode"><i /> Browser demo · no API calls</p>
              <h1 ref={heading} tabIndex={-1}>Inspect the <em>evidence.</em></h1>
              <p className="lede">Ask a question, read the source passages, and see how the retrieval pipeline reached its answer.</p>
            </div>
            <a className="library-link" href="#documents"><strong>{documents.length}</strong><span>Documents in this session <b aria-hidden="true">↗</b></span></a>
          </div>
          <div className="workspace">
            <section className="query" aria-labelledby="question-label">
              <form onSubmit={(event) => { event.preventDefault(); send(question); }}>
                <label id="question-label" htmlFor="question">Ask the documents</label>
                <textarea id="question" value={question} onChange={(event) => setQuestion(event.target.value)} rows={3} maxLength={500} placeholder="What would you like to verify?" />
                <div className="form-footer"><span>{question.length}/500</span><button className="action" disabled={!question.trim()}>Run query <span aria-hidden="true">↗</span></button></div>
              </form>
              <h2 className="section-label">Try a scenario</h2>
              <div className="scenarios">
                {SCENARIOS.map(({ label, hint, question: example }) => (
                  <button key={label} type="button" onClick={() => send(example)}><strong>{label}</strong><span>{hint}</span><b aria-hidden="true">↗</b></button>
                ))}
              </div>
            </section>
            <section className="output" aria-labelledby="output-label">
              <div className="output-header"><h2 id="output-label">Query review</h2>
                {runs.length > 1 && <label className="history">Previous runs
                  <select aria-label="Select a run" value={selectedRun} onChange={(event) => {
                    focusResult.current = true;
                    setSelectedRun(Number(event.target.value));
                  }}>
                    {runs.map((run, index) => <option key={runs.length - index} value={index}>{runs.length - index}. {run.question}</option>)}
                  </select>
                </label>}
              </div>
              <div className="run-region" ref={resultRegion} tabIndex={-1} aria-label="Query result">
                {runs.length ? <Review key={runs.length - selectedRun} run={runs[selectedRun]} /> : (
                  <div className="empty-result">
                    <div className="evidence-preview" aria-hidden="true"><i /><i /><i /></div>
                    <h3>Ready to review a query</h3>
                    <p>Run a scenario to see the answer, its source excerpts, and the checks it passed through.</p>
                  </div>
                )}
              </div>
            </section>
          </div>
        </>}
        {page === "documents" && <section className="subpage">
          <div className="page-heading"><div><h1 ref={heading} tabIndex={-1}>Source library</h1><p className="lede">Read the sample sources or add a text file to this browser session.</p></div>
            <button className="action" type="button" onClick={() => upload.current?.click()}>Add a file</button>
            <input ref={upload} hidden type="file" accept=".txt,.md" onChange={(event) => void addFile(event.target.files?.[0])} />
          </div>
          {notice && <p className={notice.error ? "notice error" : "notice"} role={notice.error ? "alert" : "status"}>{notice.text}</p>}
          <div className="library">{documents.map((document) => (
            <details key={document.id}>
              <summary><strong>{document.source_name}</strong><span>{document.status === "local" ? "Session file" : "Sample"} · {(document.file_size / 1024).toFixed(1)} KB</span></summary>
              <p>{document.text}</p>
            </details>
          ))}</div>
          <a className="back" href="#ask">← Back to Workbench</a>
        </section>}
        {page === "how" && <section className="subpage">
          <h1 ref={heading} tabIndex={-1}>Architecture</h1>
          <p className="lede">The workbench runs a deterministic retrieval pipeline in your browser. The hosted API connects the same stages to its own storage and model providers.</p>
          <dl className="architecture">
            <div><dt>Screen the question</dt><dd>Input checks can stop a prompt or redact personal information before retrieval.</dd></div>
            <div><dt>Find relevant passages</dt><dd>Dense and lexical searches rank passages independently. Weighted rank fusion combines the two lists. If evidence is weak, the workbench can expand a known acronym and run one follow-up search.</dd></div>
            <div><dt>Check the evidence</dt><dd>An evidence threshold determines whether the available passages can support an answer.</dd></div>
            <div><dt>Validate the response</dt><dd>The browser assembles a response from selected passages, verifies source references and redacts personal information.</dd></div>
          </dl>
          <h2 className="architecture-heading">Hosted service and developer tools</h2>
          <dl className="architecture">
            <div><dt>Workspace isolation</dt><dd>The hosted API uses authenticated workspace membership to scope document access.</dd></div>
            <div><dt>Local developer agent</dt><dd>LangGraph coordinates planning, policy checks and tool execution. Run traces record tool outcomes and changed files.</dd></div>
            <div><dt>Quality checks</dt><dd>Repository workflows run retrieval evaluations, security checks and builds. The timings in this workbench describe your browser run.</dd></div>
          </dl>
          <p><a href={`${REPO}/tree/main/src/rag_agent`}>View backend source ↗</a></p>
        </section>}
        <footer className="footer"><span>Grounded Agent Platform</span><span>Deterministic retrieval demo</span></footer>
      </main>
    </>
  );
}
