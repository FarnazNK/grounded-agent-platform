import { useLayoutEffect, useState } from "react";
import Ask from "./Ask";
import HowItWorks from "./HowItWorks";
import Performance from "./Performance";
import { REPO_URL } from "./links";

const PAGES = { ask: "Ask", how: "How it works", results: "Test results" } as const;
type Page = keyof typeof PAGES;

export default function App() {
  const [page, setPage] = useState<Page>("ask");

  useLayoutEffect(() => {
    window.scrollTo({ top: 0, behavior: "instant" });
  }, [page]);

  return (
    <>
      <header className="site-header">
        <div className="site-header-inner">
          <span className="brand">Grounded Agent</span>
          <nav aria-label="Main navigation">
            {(Object.keys(PAGES) as Page[]).map(p => (
              <button type="button" key={p} aria-current={page === p ? "page" : undefined} onClick={() => setPage(p)}>{PAGES[p]}</button>
            ))}
            <a href={REPO_URL} target="_blank" rel="noreferrer">Code</a>
          </nav>
        </div>
      </header>
      <main>
        {/* Stays mounted so answers are still there after visiting another page. */}
        <div hidden={page !== "ask"}><Ask /></div>
        {page === "how" && <HowItWorks onOpenResults={() => setPage("results")} />}
        {page === "results" && <Performance />}
      </main>
    </>
  );
}
