import { useLayoutEffect, useState, type FormEvent } from "react";
import Ask from "./Ask";
import HowItWorks from "./HowItWorks";
import Performance from "./Performance";
import Workspace from "./Workspace";
import { api, type Membership, type User } from "./workspaceApi";
import { REPO_URL } from "./links";
import "./redesign.css";
type Session = { token: string; user: User; memberships: Membership[] };
type Page = "ask" | "how" | "results" | "login" | "workspace";
function SignIn({ onLogin, onBack }: { onLogin: (s: Session) => void; onBack: () => void }) {
  const [email,setEmail] = useState(""); const [password,setPassword] = useState(""); const [show,setShow] = useState(false);
  const [busy,setBusy] = useState(false); const [error,setError] = useState("");
  async function submit(e: FormEvent) {
    e.preventDefault(); if (busy) return; setBusy(true); setError("");
    try {
      const { access_token: token } = await api.login(email.trim(), password);
      if (!token || typeof token !== "string") throw new Error("Unexpected sign-in response.");
      const [user, { workspaces: memberships }] = await Promise.all([api.me(token), api.memberships(token)]);
      if (!user.email || !Array.isArray(memberships)) throw new Error("Unexpected workspace response.");
      setPassword(""); onLogin({token,user,memberships});
    } catch (e) { setError(e instanceof Error ? e.message : "Sign-in failed."); }
    finally { setBusy(false); }
  }
  return <section className="login-wrap">
    <button className="text-button" onClick={onBack} disabled={busy}>← Back to public demo</button>
    <div className="surface login-card"><span className="brand-mark" aria-hidden="true">G</span>
      <h1>Sign in to your workspace</h1><p className="muted">Access the documents your organization has shared with you.</p>
      <form className="stack-form" onSubmit={submit}>
        <label>Work email<input type="email" autoComplete="username" required value={email} onChange={e=>setEmail(e.target.value)} disabled={busy}/></label>
        <label>Password<input type={show?"text":"password"} autoComplete="current-password" required minLength={8} maxLength={256} value={password} onChange={e=>setPassword(e.target.value)} disabled={busy}/></label>
        <label className="check-label"><input type="checkbox" checked={show} onChange={e=>setShow(e.target.checked)}/> Show password</label>
        {error && <p className="alert" role="alert">{error}</p>}
        <button className="primary" disabled={busy}>{busy?"Signing in…":"Sign in"}</button>
      </form><p className="note">Need access? Contact your administrator. Your session ends when you refresh this page.</p>
    </div>
  </section>;
}
export default function App() {
  const [page,setPage] = useState<Page>("ask"); const [session,setSession] = useState<Session|null>(null);
  const [notice,setNotice] = useState(""); const [askMode,setAskMode] = useState<"handbook"|"file">("handbook");
  const [demoVersion,setDemoVersion] = useState(0);
  useLayoutEffect(()=>{window.scrollTo({top:0,behavior:"instant"});},[page]);
  function signOut(expired=false) {setSession(null);setNotice(expired?"Your session expired. Please sign in again.":"You are signed out.");setPage(expired?"login":"ask");}
  function openDemo(mode:"handbook"|"file") {setAskMode(mode);setDemoVersion(v=>v+1);setPage("ask");requestAnimationFrame(()=>document.getElementById("public-ask")?.scrollIntoView({block:"start"}));}
  if(page==="workspace"&&session) return <Workspace session={session} onSignOut={signOut} onPublic={()=>{setSession(null);setPage("ask");}}/>;
  return <><header className="site-header"><div className="site-header-inner">
    <button className="brand brand-button" onClick={()=>setPage("ask")}><span className="brand-mark" aria-hidden="true">G</span> Grounded Agent</button>
    <nav aria-label="Main navigation">
      <button aria-current={page==="ask"?"page":undefined} onClick={()=>setPage("ask")}>Try the demo</button>
      <button aria-current={page==="how"?"page":undefined} onClick={()=>setPage("how")}>How it works</button>
      <button aria-current={page==="results"?"page":undefined} onClick={()=>setPage("results")}>Evaluation</button>
      <a href={REPO_URL} target="_blank" rel="noreferrer">Code ↗</a>
    </nav><button className="primary header-signin" onClick={()=>{setNotice("");setPage(session?"workspace":"login");}}>Sign in to workspace</button>
  </div></header><main>
    {notice&&<p className="global-notice" role="status">{notice}</p>}
    <div hidden={page!=="ask"}><section className="landing-hero">
      <div><p className="kicker">Knowledge you can verify</p><h1>Get reliable answers from your documents.</h1><p className="lead">Find the information you need, see the sources behind each answer, and know when the documents don't cover your question.</p>
        <div className="button-row"><button className="primary" onClick={()=>openDemo("handbook")}>Try sample handbook</button><button className="secondary" onClick={()=>openDemo("file")}>Search a local file</button></div>
      </div><aside className="surface trust-card"><h2>Choose how you work</h2>
        <p><strong>Sample handbook</strong><br/>Explore fictional policies. AI may write the answer when available.</p>
        <p><strong>Private file search</strong><br/>Search one text file on your device. No upload or AI.</p>
        <p><strong>Team workspace</strong><br/>Sign in to search authorized documents and inspect the evidence.</p>
      </aside>
    </section><div id="public-ask" className="public-ask"><Ask key={demoVersion} initialMode={askMode}/></div></div>
    {page==="how"&&<HowItWorks onOpenResults={()=>setPage("results")}/>}
    {page==="results"&&<Performance/>}
    {page==="login"&&<SignIn onBack={()=>setPage("ask")} onLogin={s=>{setSession(s);setNotice("");setPage("workspace");}}/>}
  </main></>;
}
