# Grounded Agent — public portfolio demo

A React/Vite/TypeScript front end that shows how Grounded Agent Platform answers questions from workspace documents with citations.

**Live:** https://grounded-agent-web.vercel.app

## What it does

- Opens straight into a demo workspace. There is no sign-in and no account.
- Ships with sample documents describing the platform's architecture, retrieval, security, evaluation and developer agent.
- Shows the full workflow for every question: input guardrails, workspace scoping, dense and lexical search, weighted reciprocal-rank fusion, a grounding check, answer generation, citation validation and PII redaction, each with its timing and the backend module it mirrors.
- The pipeline is a browser port of the backend's deterministic CI mode (`src/rag_agent/`): the same injection and PII patterns, the same fusion formula and weights, and a hashed-token embedding.
- A "How it works" page lays out the RAG pipeline, the local developer agent and the CI quality gates.
- Visitors can add their own `.txt` or `.md` file (up to 200 KB). Empty or whitespace-only files are rejected. Local files can be previewed (plain text, first 2,000 characters) or removed; removal clears chat history to remove prior excerpts. Files are read in the browser and never uploaded.

## Safety

The offline mode runs in the browser and never sends uploaded files or free-text questions to a server. The separate Live API demo sends only four fixed scenario IDs via a same-origin Vercel rewrite to the deployed Python API. It uses an isolated synthetic in-memory store and deterministic providers, not customer data, PostgreSQL or paid models. The live endpoint is rate limited and exposes no credentials. CSP remains same-origin. The offline evidence gate is deliberately conservative; lexical coverage is not semantic entailment.

The full platform (pgvector + full-text hybrid search, LLM generation, guardrails, workspace authorization) is the Python backend in this repository; see the root README.

## Run locally

```bash
cd frontend
npm install
npm run dev     # http://localhost:5173
npm run build
```

The Vite development server proxies `/api/demo/` to the deployed Python API, just like the Vercel rewrite. To use a locally running backend instead, launch Vite with `DEMO_API_TARGET=http://127.0.0.1:8000 npm run dev`. Only the fixed public scenario IDs are sent. Live excerpts label cited source documents separately from retrieved-only documents.

## Deploy

Vercel project `grounded-agent-web`, root directory `frontend`, framework Vite.
