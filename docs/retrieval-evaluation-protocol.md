# Retrieval and service evaluation protocol

This work adds measurement infrastructure, not new measured improvements. Keep the
existing held-out question sets unchanged and do not tune against them.

## Real semantic embeddings

The manual **model-eval** workflow accepts an embedding provider and model ID in
addition to the answering model and judge. For a real semantic retrieval
experiment select OpenAI embeddings (for example, text-embedding-3-small, 256
dimensions), configure the required API keys as repository secrets, and select
the desired answering model and judge. This is a paid, manual experiment. Do not
enable it on pull requests.

Run deterministic and real-embedding configurations separately using the same
answer model, corpus, datasets and rerankers. Compare Recall@4, MRR, citation
correctness, answer relevance, judge pass rate, abstention and latency. Keep
report artifacts linked to the commit and workflow run. The existing evaluator
uses the in-memory store, not pgvector SQL; its lexical ranking is not identical
to PostgreSQL. Report answer-model cost estimates separately from embedding and
judge cost, which the current runner does not include. Do not claim a measured
quality gain before a successful experiment.

## Concurrent HTTP and PostgreSQL benchmark

Start a **disposable local** Docker Compose environment with a fresh database;
follow the repository deployment guide for migrations and bootstrap. Use only
the synthetic extended corpus and seed the benchmark workspace with its Markdown
files. The four benchmark queries must be answerable from that corpus. Set
ACCESS_TOKEN and WORKSPACE_ID in your local shell (do not commit credentials).

Run from the repository root after installing the dev dependencies:

    python benchmarks/load/run_http_concurrency.py --workers 1 4 8 16 --requests 80

For an uncached experiment disable the retrieval cache in the local API and set a
local rate limit above the total planned request count before starting it.
Repeat with the normal cache and rate-limit settings and disclose the settings.
Record the git SHA, database role, hardware, database configuration, corpus size,
provider configuration and cache/rate-limit settings alongside the JSON artifact.
The script measures the authenticated HTTP path, including client-observed
latency and concurrent work. Report observed cache hits, successful throughput,
failure categories, and p50/p95/p99 latency; HTTP 200 with a refusal or invalid
grounding is not counted as success. It is a closed-loop test, not a production
traffic or enterprise capacity claim. It does not inspect database pool
saturation, independently validate semantic correctness, or guarantee use of a
particular database backend; verify the running API configuration separately.

## Next experiments

- Calibrate refusal thresholds on development data only and create a fresh,
  frozen test set for near-domain unsupported questions. Compare against the
  baseline without modifying the historical holdout results.
- Run the semantic evaluation and the HTTP benchmark before publishing numbers.
- Add Cosmos DB as a separate backend only after defining equivalent tenancy,
  partitioning, deletion, indexing, and isolation tests.
