# pg-rag-engine

**Production-grade, multi-tenant Hybrid RAG engine built on pure PostgreSQL (`pgvector` + `tsvector`).**

Eliminates separate vector database infrastructure while solving the five failures of naive RAG prototypes: missed exact-ID matches, runaway re-embedding costs, multi-tenant data leaks, silent hallucinations, and unmeasured quality.

> **Demo:** `[Insert 90-second Loom / GIF showing docker compose up + exact-ID vs. semantic query]`

---

## Why This Exists

Most RAG demos stop at "upload a PDF, call an LLM, print an answer." In production, those prototypes break immediately:

| Production Failure | How `pg-rag-engine` Solves It |
| :--- | :--- |
| Pure vector search misses SKUs, error codes, & invoice IDs | **Hybrid Search:** Parallel `pgvector` HNSW + PostgreSQL `tsvector` (GIN) fused with **Reciprocal Rank Fusion (RRF, k=60)** |
| Re-indexing unchanged docs blows up embedding bills | **Incremental Ingestion:** SHA-256 content hashing + layout-aware PDF/table parsing (only re-embeds changed chunks) |
| Customer A's prompt leaks Customer B's private docs | **Zero-Leakage Multi-Tenancy:** PostgreSQL **Row-Level Security (RLS)** enforced inside every retrieval branch |
| Isolated chunks lose context; top-K includes noise | **Contextual Retrieval + Reranking:** LLM-generated chunk headers + two-stage cross-encoder reranking |
| Confident hallucinations with no audit trail | **Groundedness & Refusal:** Mandatory inline `[doc_id, page_num]` citations + score threshold fallback (*"Not found in documents"*) |

---

## Architecture

1. **Ingestion Pipeline (`ingest/`):** Parses PDFs/Markdown with tables intact → hashes content (SHA-256) → splits semantically → prepends contextual summary header → generates dense embeddings → upserts into PostgreSQL (skipping unchanged chunks).
2. **Storage & Security (`db/`):** PostgreSQL `chunks` table with `vector` (`HNSW` index), generated `tsvector` (`GIN` index), JSONB metadata, and strict tenant **Row-Level Security (RLS)**. `documents` stores per-tenant sync fingerprints.
3. **Two-Stage Retrieval (`db/hybrid_search.sql` + `api/`):**
   - Stage 1: Parallel top-50 dense search + top-50 lexical search inside PostgreSQL (with `hnsw.iterative_scan` enabled for selective filters), fused via SQL **RRF**.
   - Stage 2: Cross-encoder reranker narrows candidates to top-5.
4. **Generation & Guardrails (`api/`):** Enforces `[doc_id, page_num]` citations, applies minimum rerank score threshold to refuse unanswerable queries, caches repeated requests, and streams tokens via SSE.
5. **Evaluation Harness (`eval/`):** Runs a 50+ query golden dataset (exact-ID, semantic, and unanswerable) measuring retrieval, faithfulness, latency, and cost across every optimization stage.

---

## Project Scope & Definition of Done

### In Scope (Core Build)
- [x] **Database (`db/`):** `docker-compose.yml` (PostgreSQL + `pgvector`), `schema.sql` (HNSW, GIN, RLS policies), and parameterized `hybrid_search.sql` with RRF.
- [x] **Ingestion (`ingest/`):** Layout-aware PDF/Markdown parser, SHA-256 incremental sync CLI, semantic chunking, and optional contextual chunk headers.
- [x] **Retrieval & API (`api/`):** REST endpoint (`/query`, `/ingest`) with SSE streaming, query/tenant-scoped caching, cross-encoder reranking, citation enforcement, and refusal threshold.
- [x] **Security Tests:** Automated integration test proving Tenant A cannot retrieve Tenant B's chunks (even under prompt injection).
- [x] **Evaluation (`eval/`):** 50+ query golden dataset (`golden_dataset.jsonl`) + automated `run_eval.py` computing `Recall@10`, `MRR`, `Faithfulness`, `p95` latency, and estimated cost per 1,000 queries.

### Phase 2 Extension (After Core Ship)
- [ ] **MCP Server Wrapper:** Expose `/query` as a Model Context Protocol (MCP) tool so AI agents (Claude, LangGraph, etc.) can consume the engine directly.

### Out of Scope (Intentional Non-Goals)
- No custom React/frontend dashboard (API + Swagger/curl + 90-second demo video only).
- No distributed Kubernetes deployment (single `docker-compose.yml` reproducibility).
- No custom model training or fine-tuning.
- No third-party vector DB SaaS (pure PostgreSQL only).

---

## Ingestion

The `ingest/` pipeline parses PDF and Markdown with tables intact, fingerprints canonical content with SHA-256, splits on document structure, optionally prepends a contextual header, embeds only changed chunks, and upserts into PostgreSQL.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# Start PostgreSQL + pgvector, then apply schema
docker compose up -d db
python -m ingest init-db

# Incremental sync (add --headers for contextual summaries, --dry-run to plan work)
python -m ingest sync --tenant acme --path ./docs
python -m ingest sync --tenant acme --path ./docs --watch
```

Unchanged documents are skipped by document fingerprint. Inside a changed document, chunks whose content hash still matches reuse the stored embedding. Missing source files are deleted from that tenant's rows.

Without `OPENAI_API_KEY`, embeddings use a deterministic local provider so the pipeline can run offline. Set `EMBEDDING_PROVIDER=openai` for production dense vectors.

## Storage & Security

`db/schema.sql` creates `documents` for incremental sync fingerprints and `chunks` for retrieval. Each chunk stores a 1536-d embedding with an HNSW index, a generated English `tsvector` with a GIN index, and JSONB metadata. Row-Level Security is enabled and forced on both tables; policies allow a row only when `tenant_id` matches `app.tenant_id`.

`db/hybrid_search.sql` retrieves the top 50 dense matches and top 50 lexical matches, then fuses those ranks with Reciprocal Rank Fusion (`k=60`). Callers set `app.tenant_id` in the same transaction. On pgvector 0.8+, the search runner also sets `hnsw.iterative_scan = relaxed_order`.

```python
from ingest.db import connect
from ingest.embed import embed_texts
from ingest.config import load_settings
from retrieval.hybrid import hybrid_search

settings = load_settings()
query = "SKU-1234"
with connect(settings.database_url) as conn:
    rows = hybrid_search(
        conn,
        tenant_id="acme",
        query_embedding=embed_texts([query], settings)[0],
        query_text=query,
    )
```

## Retrieval & API

Stage 2 reranks the hybrid candidate set with a cross-encoder and keeps the top 5 passages. The API then answers from those passages, requires `[doc_id, page_num]` citations, refuses when the best rerank score is below `RERANK_MIN_SCORE`, caches repeated tenant queries, and can stream the answer over SSE.

## Generation & Guardrails

`POST /query` generates an answer only from reranked passages that meet `RERANK_MIN_SCORE`. Every returned answer must carry grounded inline citations in the form `[doc_id, page_num]`; citations that do not match a retrieved chunk are stripped, uncited grounded answers are repaired, and anything that still cannot be tied to the documents is refused with `Not found in documents`. Repeated requests are served from a tenant-scoped cache, and `stream: true` (or `Accept: text/event-stream`) emits `retrieval`, `token`, and `done` SSE events as tokens arrive.

```bash
pip install -e ".[dev,rerank]"
python -m ingest init-db
uvicorn api.app:app --host 0.0.0.0 --port 8000

curl -X POST http://localhost:8000/ingest \
  -H 'Content-Type: application/json' \
  -H 'X-Tenant-Id: acme' \
  -d '{"path":"./docs"}'

curl -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -H 'X-Tenant-Id: acme' \
  -d '{"query":"SKU-1234"}'

curl -N -X POST http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -H 'X-Tenant-Id: acme' \
  -d '{"query":"SKU-1234","stream":true}'
```

Install `.[rerank]` and set `RERANKER_PROVIDER=cross-encoder` to score query/passage pairs with `cross-encoder/ms-marco-MiniLM-L-6-v2`. Without that extra, `RERANKER_PROVIDER=auto` falls back to the local offline scorer. `GENERATION_PROVIDER=local` builds a cited extractive answer; set an OpenAI key for model generation.

## Evaluation

The `eval/` harness ingests a fixture corpus and runs a 56-query golden set covering exact-ID lookups, semantic questions, and unanswerable prompts. It ablates four stages — dense-only, lexical-only, hybrid RRF, and hybrid plus rerank — and reports `Recall@10`, `MRR`, faithfulness, refusal accuracy, `p95` latency, and estimated cost per 1,000 queries.

```bash
python -m ingest init-db
python -m eval
# or: python eval/run_eval.py --stages hybrid,hybrid_rerank --output eval/results/latest.json
```

`Recall@10` is the share of answerable queries whose gold chunk appears in the top 10. Gold chunks are labeled by `expected_sources` and `expected_contains`. `MRR` uses that same gold set on the ranking each stage actually returns, so the rerank stage scores the cross-encoder order. Faithfulness checks that each answer sentence, citation, and identifier is supported by the retrieved passages; a correct refusal scores as faithful. Cost is an estimate from query-embedding, rerank, and generation tokens using the `EVAL_*` price-card overrides (defaults match `text-embedding-3-small` and `gpt-4o-mini`). Offline local providers still emit that production estimate so stage costs stay comparable.

## Repository Structure

```text
pg-rag-engine/
├── docker-compose.yml          # One-command App + PostgreSQL (pgvector)
├── .env.example                # API keys, DB URL, model & threshold config
├── db/
│   ├── schema.sql              # Tables, generated tsvector, HNSW + GIN indexes, RLS
│   └── hybrid_search.sql       # CTE query: dense + sparse + RRF fusion
├── ingest/
│   ├── cli.py                  # init-db, sync, --watch, --dry-run, --force, --headers
│   ├── parse.py                # Markdown/PDF dispatch
│   ├── markdown_parser.py      # AST parse with tables intact
│   ├── pdf_parser.py           # Layout-aware PDF + table extraction
│   ├── chunker.py              # Structure-first semantic chunking
│   ├── hashing.py              # SHA-256 document/chunk fingerprints
│   ├── contextualize.py        # Optional contextual headers
│   ├── embed.py                # Dense embeddings (OpenAI or local)
│   └── sync.py                 # Incremental upsert/skip/delete
├── retrieval/
│   ├── hybrid.py               # Tenant-scoped hybrid search runner
│   ├── rerank.py               # Cross-encoder Stage 2, top-5
│   └── pipeline.py             # Stage 1 candidates, then rerank
├── api/
│   ├── app.py                  # /query, /ingest, SSE, cache, citations, refusal
│   ├── generate.py             # Cited answers, streaming tokens, refusal fallback
│   ├── citations.py            # [doc_id, page_num] enforcement
│   └── cache.py                # Tenant-scoped query cache
├── eval/
│   ├── corpus/                 # Fixture documents for the golden queries
│   ├── golden_dataset.jsonl    # 50+ queries (exact-ID, semantic, unanswerable)
│   └── run_eval.py             # Ablation runner: Recall@10, MRR, faithfulness, latency, cost
├── tests/
│   ├── test_hybrid_search.py   # Exact-ID hybrid retrieval + metadata filters
│   └── test_rls_isolation.py   # Proves zero cross-tenant data leakage
└── README.md                   # This file (single source of truth)
