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
2. **Storage & Security (`db/`):** Single PostgreSQL table with `vector` (`HNSW` index), generated `tsvector` (`GIN` index), JSONB metadata, and strict tenant **Row-Level Security (RLS)**.
3. **Two-Stage Retrieval (`db/hybrid_search.sql` + `api/`):**
   - Stage 1: Parallel top-50 dense search + top-50 lexical search inside PostgreSQL (with `hnsw.iterative_scan` enabled for selective filters), fused via SQL **RRF**.
   - Stage 2: Cross-encoder reranker narrows candidates to top-5.
4. **Generation & Guardrails (`api/`):** Enforces `[doc_id, page_num]` citations, applies minimum rerank score threshold to refuse unanswerable queries, caches repeated requests, and streams tokens via SSE.
5. **Evaluation Harness (`eval/`):** Runs a 50+ query golden dataset (exact-ID, semantic, and unanswerable) measuring retrieval, faithfulness, latency, and cost across every optimization stage.

---

## Project Scope & Definition of Done

### In Scope (Core Build)
- [ ] **Database (`db/`):** `docker-compose.yml` (PostgreSQL + `pgvector`), `schema.sql` (HNSW, GIN, RLS policies), and parameterized `hybrid_search.sql` with RRF.
- [x] **Ingestion (`ingest/`):** Layout-aware PDF/Markdown parser, SHA-256 incremental sync CLI, semantic chunking, and optional contextual chunk headers.
- [ ] **Retrieval & API (`api/`):** REST endpoint (`/query`, `/ingest`) with SSE streaming, query/tenant-scoped caching, cross-encoder reranking, citation enforcement, and refusal threshold.
- [ ] **Security Tests:** Automated integration test proving Tenant A cannot retrieve Tenant B's chunks (even under prompt injection).
- [ ] **Evaluation (`eval/`):** 50+ query golden dataset (`golden_dataset.jsonl`) + automated `run_eval.py` computing `Recall@10`, `MRR`, `Faithfulness`, `p95` latency, and estimated cost per 1,000 queries.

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

├── api/
│   └── ...                     # REST API (Go or Python/FastAPI), reranker, SSE streaming
├── eval/
│   ├── golden_dataset.jsonl    # 50+ queries (exact-ID, semantic, unanswerable)
│   └── run_eval.py             # Ablation benchmark runner (RAGAS/DeepEval + latency)
├── tests/
│   └── test_rls_isolation.py   # Proves zero cross-tenant data leakage
└── README.md                   # This file (single source of truth)
