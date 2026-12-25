# Grounded Agent — public portfolio demo

A React/Vite/TypeScript front end that shows how Grounded Agent Platform answers questions from workspace documents with citations.

**Live:** https://grounded-agent-web.vercel.app

## What it does

Three pages: **Ask**, **How it works** and **Test results**. There is no sign-in.

- **Sample handbook** (default): questions go to the Python API at `POST /v1/demo/ask`, which answers only from eight made-up documents. The page shows the answer, the document it came from and whether AI wrote it. The documents are listed on the page from `src/handbook.json`; a backend test keeps that file equal to `src/rag_agent/demo_handbook.py`.
- **My own file**: a `.txt` or `.md` file (up to 200 KB) is searched in the browser with a TypeScript port of the backend's deterministic pipeline (`src/demo.ts`), including a step-by-step trace. Removing or changing the file clears answers that came from it.

## Safety

Handbook questions are sent to the API through a same-origin Vercel rewrite and, when Workers AI is on, to Cloudflare; the page tells visitors not to type anything private. The API is rate limited, caps model calls and never logs question text. Files are never uploaded. The CSP allows same-origin requests only. Citation checks and lexical coverage are not semantic entailment.

The full platform (pgvector + full-text hybrid search, LLM generation, guardrails, workspace authorization) is the Python backend in this repository; see the root README.

## Run locally

```bash
cd frontend
npm install
npm run dev     # http://localhost:5173
npm run build
```

The Vite development server proxies `/api/demo/` to the deployed Python API, just like the Vercel rewrite. To use a locally running backend instead, launch Vite with `DEMO_API_TARGET=http://127.0.0.1:8000 npm run dev`.

## Deploy

Vercel project `grounded-agent-web`, root directory `frontend`, framework Vite.
