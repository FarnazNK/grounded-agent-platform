import { useEffect, useRef, useState, type FormEvent, type ReactNode } from "react";
import { api, ApiError, type Membership, type User, type DocumentInfo, type Job, type Query, type Extraction } from "./workspaceApi";
import Performance from "./Performance";
import { readable } from "./live";

type Session = { token: string; user: User; memberships: Membership[] };
type Page = "overview" | "ask" | "documents" | "upload" | "extract" | "results" | "settings" | "developer";
const NAV: { id: Page; label: string; icon: string }[] = [
  {id:"overview",label:"Overview",icon:"▦"},{id:"ask",label:"Ask assistant",icon:"◌"},{id:"documents",label:"Documents",icon:"▤"},{id:"upload",label:"Add document",icon:"+"},{id:"extract",label:"Extract key facts",icon:"≡"},{id:"results",label:"Evaluation results",icon:"✓"},{id:"developer",label:"Developer tools",icon:"⌘"},{id:"settings",label:"Workspace settings",icon:"⚙"},
];
const message = (e:unknown) => e instanceof Error ? e.message : "Something went wrong.";
const size = (bytes:number) => bytes<1024 ? bytes+" B" : (bytes/1024).toFixed(1)+" KB";
function Status({value}:{value:string}) {return <span className={"status status-"+value}>{value}</span>;}
function Empty({children}:{children:ReactNode}) {return <div className="surface empty-state">{children}</div>;}
export default function Workspace({session,onSignOut,onPublic}:{session:Session;onSignOut:(expired?:boolean)=>void;onPublic:()=>void}) {
  const [selected,setSelected]=useState(session.memberships[0]?.workspace.id??""); const [page,setPage]=useState<Page>("overview");
  const membership=session.memberships.find(m=>m.workspace.id===selected);
  return <div className="workspace-shell"><aside className="workspace-sidebar">
    <div className="workspace-brand"><span className="brand-mark" aria-hidden="true">G</span><strong>Grounded Agent</strong></div>
    <label className="workspace-picker">Active workspace<select value={selected} onChange={e=>{setSelected(e.target.value);setPage("overview");}} disabled={!session.memberships.length}>
      {!session.memberships.length&&<option value="">No workspaces</option>}
      {session.memberships.map(m=><option key={m.workspace.id} value={m.workspace.id}>{m.workspace.name} · {m.role}</option>)}
    </select></label>
    <nav aria-label="Workspace navigation"><p className="nav-label">Ask &amp; documents</p>
      {NAV.map((n,i)=><div key={n.id}>{i===5&&<p className="nav-label">Quality &amp; administration</p>}<button className="workspace-nav" aria-current={page===n.id?"page":undefined} disabled={!membership&&n.id!=="results"&&n.id!=="developer"} onClick={()=>setPage(n.id)}><span aria-hidden="true">{n.icon}</span>{n.label}</button></div>)}
    </nav><div className="sidebar-footer"><strong>{session.user.email}</strong><small>{membership?.role??"No workspace access"}</small><button className="text-button" onClick={onPublic}>Public demo (sign out)</button><button className="text-button" onClick={()=>onSignOut()}>Sign out</button></div>
  </aside><main className="workspace-main">
    {page==="results"?<Performance/>:page==="developer"?<section><h1>Developer tools</h1><p className="muted">Run the repository-aware agent locally. Hosted execution is not available.</p><div className="surface content-card"><h2>Review code locally</h2><p>Planner and reviewer are read-only. The coder needs explicit permission to edit. The default deterministic model performs a dry run; configure a supported model for model-driven tool use.</p><pre>rag-agent dev-team --repo . --task "Review request authentication"</pre><a href="https://github.com/FarnazNK/grounded-agent-platform/blob/feature/react-workspace-ui/docs/developer-agent.md" target="_blank" rel="noreferrer">Developer-agent guide ↗</a></div></section>:null}
    <div hidden={page==="results"||page==="developer"}>{membership?<WorkspaceContent key={membership.workspace.id} membership={membership} token={session.token} page={page} navigate={setPage} onExpired={()=>onSignOut(true)}/>:<Empty><h1>No workspace access</h1><p>Contact your administrator to request membership.</p></Empty>}</div>
  </main></div>;
}
function WorkspaceContent({membership,token,page,navigate,onExpired}:{membership:Membership;token:string;page:Page;navigate:(p:Page)=>void;onExpired:()=>void}) {
  const id=membership.workspace.id; const canEdit=membership.role!=="viewer";
  const [docs,setDocs]=useState<DocumentInfo[]>([]); const [loaded,setLoaded]=useState(false); const [loading,setLoading]=useState(false);
  const [error,setError]=useState(""); const [notice,setNotice]=useState(""); const [busy,setBusy]=useState("");
  const [search,setSearch]=useState(""); const [filter,setFilter]=useState("all"); const [file,setFile]=useState<File|null>(null);
  const [job,setJob]=useState<Job|null>(null); const [question,setQuestion]=useState(""); const [answers,setAnswers]=useState<Query[]>([]);
  const [extractId,setExtractId]=useState(""); const [extraction,setExtraction]=useState<Extraction|null>(null);
  const [deleteId,setDeleteId]=useState<string|null>(null);
  const alive=useRef(true); const expired=useRef(onExpired); expired.current=onExpired;
  function fail(e:unknown) {if(!alive.current)return; if(e instanceof ApiError&&e.status===401){expired.current();return;}setError(message(e));}
  async function refresh(signal?:AbortSignal) {
    setLoading(true);setError("");
    try {const r=await api.documents(token,id,signal);if(!Array.isArray(r.documents)||r.documents.some(d=>d.workspace_id!==id))throw new Error("Unexpected document response.");if(alive.current&&!signal?.aborted){setDocs(r.documents.filter(d=>d.status!=="deleted"));setLoaded(true);}}
    catch(e){if(!signal?.aborted){setLoaded(false);setDocs([]);fail(e);}}
    finally{if(alive.current&&!signal?.aborted)setLoading(false);}
  }
  useEffect(()=>{alive.current=true;const c=new AbortController();void refresh(c.signal);return()=>{alive.current=false;c.abort();};},[token,id]);
  async function action(label:string,run:()=>Promise<void>) {
    if(busy||loading)return;setBusy(label);setError("");setNotice("");
    try {await run();}catch(e){fail(e);}finally{if(alive.current)setBusy("");}
  }
  async function changeDocument(run:()=>Promise<{document:DocumentInfo;job:Job|null}>,verb:string) {
    await action(verb,async()=>{const result=await run();if(!alive.current)return;setJob(result.job);setAnswers([]);setExtraction(null);setDeleteId(null);
      await refresh();if(!alive.current)return;
      if(result.job?.status==="failed"||result.document.status==="failed")setError(result.job?.error_message??result.document.error_message??"Document processing failed.");
      else setNotice(verb==="Removing"?"Document removed.":result.job?.status==="duplicate"?"This document is already indexed.":"Request completed. Check the document status.");
    });
  }
  function ask(e:FormEvent){e.preventDefault();const q=question.trim();if(!q)return;void action("Looking for an answer",async()=>{const {result}=await api.ask(token,id,q);if(alive.current){setAnswers(a=>[result,...a]);setQuestion("");}});}
  const ready=docs.filter(d=>d.status==="ready");
  const filtered=docs.filter(d=>d.source_name.toLowerCase().includes(search.toLowerCase())&&(filter==="all"||d.status===filter));
  const locked=!!busy||loading;
  return <section className="workspace-content">
    <div className="workspace-context"><span>{membership.organization.name} / {membership.workspace.name}</span><Status value={membership.role}/></div>
    {error&&<div className="alert" role="alert">{error}</div>}{notice&&<p className="notice" role="status">{notice}</p>}{busy&&<p className="notice" role="status">{busy}…</p>}
    {page==="overview"&&<><div className="workspace-title"><div><h1>Workspace overview</h1><p className="muted">Find information in your team's documents.</p></div><button className="primary" onClick={()=>navigate("ask")}>Ask workspace</button></div>
      <div className="overview-grid">{[{label:"Documents",count:docs.length},{label:"Ready to search",count:ready.length},{label:"Needs attention",count:docs.filter(d=>d.status==="failed").length}].map(s=><div className="surface overview-card" key={s.label}><span>{s.label}</span><strong>{loaded?s.count:"—"}</strong></div>)}</div>
      <div className="surface content-card"><h2>What would you like to do?</h2><div className="workflow-grid"><button onClick={()=>navigate("ask")}><strong>Ask your documents →</strong><span>Find an answer and see its supporting sources.</span></button><button onClick={()=>navigate("documents")}><strong>Browse documents →</strong><span>See what's available in this workspace.</span></button><button disabled={!canEdit} onClick={()=>navigate("extract")}><strong>Extract key facts →</strong><span>Review policy details with source quotations.</span></button></div></div>
      <div className="surface content-card"><div className="section-title"><h2>Recently updated documents</h2><button className="text-button" onClick={()=>navigate("documents")}>View all →</button></div>
      {!loaded?<p className="muted">{loading?"Loading documents…":"Document list unavailable."}</p>:docs.length===0?<p>No documents yet. {canEdit?"Add a document to get started.":"Ask your administrator to add documents."}</p>:docs.slice().sort((a,b)=>b.updated_at.localeCompare(a.updated_at)).slice(0,5).map(d=><div className="document-line" key={d.id}><span>{d.source_name}</span><Status value={d.status}/></div>)}</div></>}
    {page==="documents"&&<><div className="workspace-title"><div><h1>Documents</h1><p className="muted">Manage the sources available for answers.</p></div><button className="primary" disabled={!canEdit} onClick={()=>navigate("upload")}>Add document</button></div>
      <div className="surface content-card"><div className="toolbar"><input aria-label="Search documents" placeholder="Search by file name" value={search} onChange={e=>setSearch(e.target.value)}/><select aria-label="Filter documents" value={filter} onChange={e=>setFilter(e.target.value)}>{["all","ready","pending","processing","failed"].map(s=><option key={s} value={s}>{s==="all"?"All statuses":s}</option>)}</select><button className="secondary" disabled={locked} onClick={()=>void refresh()}>Refresh</button></div>
      {!loaded?<p>{loading?"Loading…":"Unable to load documents. Refresh to retry."}</p>:filtered.length===0?<p>{docs.length?"No documents match your filters.":"No documents yet."}</p>:<div className="document-list">{filtered.map(d=><div key={d.id} className="document-item"><div><strong>{d.source_name}</strong><p className="muted">{size(d.file_size)} · Updated {new Date(d.updated_at).toLocaleDateString()}</p>{d.error_message&&<p className="muted">{d.error_message}</p>}</div><Status value={d.status}/>{canEdit&&<div className="button-row"><button className="secondary" disabled={locked||d.status==="processing"||d.status==="pending"} onClick={()=>void changeDocument(()=>api.reindex(token,id,d.id),"Reindexing")}>Reindex</button><button className="text-button danger" disabled={locked} onClick={()=>setDeleteId(d.id)}>Remove</button></div>}
      {deleteId===d.id&&<div className="confirm-row"><p>Remove this document from the workspace index?</p><button className="secondary" disabled={locked} onClick={()=>setDeleteId(null)}>Cancel</button><button className="danger-button" disabled={locked} onClick={()=>void changeDocument(()=>api.remove(token,id,d.id),"Removing")}>Confirm removal</button></div>}</div>)}</div>}</div></>}
    {page==="upload"&&<><h1>Add a document</h1><p className="muted">Upload a document to your shared workspace. This is not the private browser-only search.</p>
      {!canEdit?<Empty>You have read-only access. Ask an editor or administrator to upload documents.</Empty>:<div className="surface content-card"><form className="stack-form" onSubmit={e=>{e.preventDefault();if(file)void changeDocument(()=>api.upload(token,id,file),"Uploading and indexing");}}>
        <label className="upload-zone"><strong>Choose a file</strong><span>PDF, Markdown, text or JSON. The server checks file size and content.</span><input type="file" accept=".pdf,.md,.txt,.json" required disabled={locked} onChange={e=>setFile(e.target.files?.[0]??null)}/></label>
        {file&&<p>{file.name} · {size(file.size)}</p>}<p className="note">Indexing is part of the upload request. Do not submit the same file again while waiting.</p>
        <button className="primary" disabled={locked||!file}>{busy?"Processing request…":"Upload and index"}</button>
      </form>{job&&<div className="job-result"><strong>Latest document operation</strong><p>Job {job.id} · <Status value={job.status}/></p>{job.error_message&&<p>{job.error_message}</p>}<button className="secondary" disabled={locked} onClick={()=>void action("Checking status",async()=>{const r=await api.job(token,id,job.id);if(alive.current)setJob(r.job);await refresh();})}>Check status</button></div>}<button className="text-button" onClick={()=>navigate("documents")}>Go to document library →</button></div>}</>}
    {page==="ask"&&<><h1>Ask your documents</h1><p className="muted">Each question is independent. Answers are kept only for this session and workspace.</p>
      <div className="assistant-layout"><div><form className="surface content-card stack-form" onSubmit={ask}><label>Your question<textarea rows={3} maxLength={2000} value={question} onChange={e=>setQuestion(e.target.value)} placeholder="What would you like to know?" disabled={locked}/></label><button className="primary" disabled={locked||!question.trim()||!loaded||!ready.length}>Ask workspace</button>{loaded&&!ready.length&&<p className="note">Add or index documents before asking.</p>}</form>
      {answers.length===0?<Empty><h2>Answers will appear here</h2><p>Ask a specific question about the documents in this workspace.</p></Empty>:answers.map(a=><article className="surface content-card answer" key={a.request_id}>
        <div className="section-title"><h2>{a.sanitized_query||"Workspace answer"}</h2><Status value={a.refusal?"refused":a.grounded?"sources-found":"unverified"}/></div>
        <p className="answer-text">{readable(a.answer)}</p><p className="note">{a.refusal?"The service declined this question.":a.grounded?"The cited sources passed the service's citation check. Verify the claims against the passages.":"The citation check did not confirm grounding."}</p>
        {a.citations.length>0&&<p><strong>Cited sources:</strong> {a.citations.join(", ")}</p>}
        <details><summary>Supporting passages ({a.chunks.length})</summary>{a.chunks.map(c=><blockquote key={c.chunk_id}><strong>{c.source_name}</strong>{readable(c.content)}</blockquote>)}</details>
        <details><summary>Technical details</summary><p>Request: {a.request_id} · Provider: {a.generation_provider??"not reported"} · {a.latency.total_ms} ms · Cached: {String(a.cached)} · Tokens: {a.usage.prompt_tokens} in / {a.usage.completion_tokens} out</p>{a.grounding_issue&&<p>Grounding issue: {a.grounding_issue}</p>}</details>
      </article>)}</div><aside className="surface content-card evidence-aside"><h2>Source &amp; evidence</h2><p className="muted">Passages retrieved for the most recent answer.</p>{answers[0]?.chunks.length?answers[0].chunks.map(c=><blockquote key={c.chunk_id}><strong>{c.source_name}</strong><p>{readable(c.content)}</p></blockquote>):<p>No passages to inspect yet.</p>}</aside></div></>}
    {page==="extract"&&<><h1>Extract key facts</h1><p className="muted">Extract policy names, applicable groups, numeric limits and approval requirements with supporting quotations.</p>
      {!canEdit?<Empty>Extraction requires editor or administrator access.</Empty>:<div className="surface content-card"><form className="stack-form" onSubmit={e=>{e.preventDefault();if(extractId)void action("Extracting policy facts",async()=>{setExtraction(null);const r=await api.extract(token,id,extractId);if(alive.current)setExtraction(r);});}}>
        <label>Document<select value={extractId} disabled={locked} onChange={e=>{setExtractId(e.target.value);setExtraction(null);}}><option value="">Select a ready document</option>{ready.map(d=><option key={d.id} value={d.id}>{d.source_name}</option>)}</select></label>
        <p className="note">Extraction saves validated facts to the selected document. It may use the configured AI provider.</p><button className="primary" disabled={locked||!ready.some(d=>d.id===extractId)}>Extract policy facts</button>
      </form>{extraction&&<div className="extraction-result"><h2>Extracted facts</h2><p className="notice">Passed schema and quotation validation. Review the meaning and accuracy of each field.</p><dl><dt>Policy name</dt><dd>{extraction.data.policy_name.value}<blockquote>{extraction.data.policy_name.quote}</blockquote></dd>
      <dt>Applies to</dt>{extraction.data.applies_to.map((f,i)=><dd key={i}>{f.value}<blockquote>{f.quote}</blockquote></dd>)}{!extraction.data.applies_to.length&&<dd>Not extracted</dd>}
      <dt>Numeric limits</dt>{extraction.data.numeric_limits.map((f,i)=><dd key={i}>{f.label}: {f.value} {f.unit}<blockquote>{f.quote}</blockquote></dd>)}{!extraction.data.numeric_limits.length&&<dd>Not extracted</dd>}
      <dt>Approval required</dt><dd>{extraction.data.approval_required?extraction.data.approval_required.value?"Yes":"No":"Not extracted"}{extraction.data.approval_required&&<blockquote>{extraction.data.approval_required.quote}</blockquote>}</dd></dl><details><summary>Technical details</summary><p>Provider: {extraction.provider} · Attempts: {extraction.attempts} · {extraction.latency_ms} ms</p></details></div>}</div>}</>}
    {page==="settings"&&<><h1>Workspace settings</h1><p className="muted">Your current membership and permissions.</p><div className="surface content-card"><dl><dt>Organization</dt><dd>{membership.organization.name}</dd><dt>Workspace</dt><dd>{membership.workspace.name}</dd><dt>Your role</dt><dd>{membership.role}</dd><dt>Document permissions</dt><dd>{canEdit?"Read, upload, reindex, remove and extract":"Read and ask questions"}</dd></dl><p>Membership administration is not available in this interface. Contact your administrator.</p></div></>}
  </section>;
}
