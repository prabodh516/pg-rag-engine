# Architecture Decisions (`pg-rag-engine`)

This document records the core architectural choices for **`pg-rag-engine`**, why each trade-off was made.

---

## ADR-001: Reciprocal Rank Fusion (RRF) Over Weighted Score Addition

- **Status:** Accepted
- **Context:** Hybrid retrieval combines dense vector search (`pgvector`) with lexical search (`tsvector`). Raw similarity/distance values and keyword rank scores sit on different scales and distributions.
- **Decision:** Fuse ranked candidate lists in SQL using Reciprocal Rank Fusion ($\text{score} = \frac{1}{k + \text{rank}}$, with $k = 60$) rather than adding raw or hand-weighted scores.
- **Explanation:** Two judges scoring on completely different scales (0–1 vs. 0–100) distort each other if summed directly. RRF compares their *orderings* instead, so documents that rank well in both keyword and meaning searches rise cleanly to the top.
- **Trade-offs & Verification:**
  - *Pros:* No brittle score-normalization heuristics; resilient to outliers.
  - *Cons:* Ignores magnitude gaps between rank positions; requires tuning `k` and candidate pool depth on your golden dataset.
  - *Verify in `eval/` :* Compare `Recall@10` and `MRR` of RRF vs. dense-only and lexical-only baselines.

---

## ADR-002: Enable `hnsw.iterative_scan` for Filtered Vector Retrieval

- **Status:** Accepted
- **Context:** Multi-tenant and metadata-filtered RAG queries apply `WHERE` predicates alongside HNSW vector lookups. Standard graph traversal can stop early and return fewer or lower-recall matches than requested.
- **Decision:** Configure iterative scanning per query transaction (e.g., `SET LOCAL hnsw.iterative_scan = relaxed_order;` where supported by your `pgvector` version) and validate plans with `EXPLAIN ANALYZE`.
- **Explanation:** Asking a fast librarian to pull the top 10 books first and only *then* checking if they belong to the right customer or year can leave you with almost nothing. Iterative scanning tells the database to keep looking until enough valid matches are found.
- **Trade-offs & Verification:**
  - *Pros:* Protects recall under selective filters without abandoning HNSW.
  - *Cons:* Can raise tail latency and CPU usage on very selective predicates.
  - *Verify in `eval/` :* Capture `EXPLAIN (ANALYZE, BUFFERS)` and `p95` latency for filtered vs. unfiltered queries.

---

## ADR-003: PostgreSQL Row-Level Security (RLS) for Multi-Tenant Isolation

- **Status:** Accepted
- **Context:** B2B RAG systems cannot rely solely on application-layer `tenant_id` parameters, where a missing filter, ORM bug, or prompt injection can expose another tenant's chunks.
- **Decision:** Enforce tenant isolation inside PostgreSQL using Row-Level Security (RLS) policies on chunk/document tables, scoped per session/transaction.
- **Explanation:** Application-level filtering is like a sticky note on a filing cabinet. RLS locks the individual drawers inside the database itself, so a bug or sneaky prompt cannot pull another customer's records.
- **Trade-offs & Verification:**
  - *Pros:* Defense in depth; consistent enforcement across queries.
  - *Cons:* Adds policy maintenance, connection-pooling discipline (transaction-scoped settings), and test overhead.
  - *Verify in `tests/` :* Maintain `test_rls_isolation.py` asserting zero cross-tenant retrieval.

---

## ADR-004: Two-Stage Retrieval (Bi-Encoder + Cross-Encoder Reranking)

- **Status:** Accepted
- **Context:** Single-stage bi-encoder retrieval scales well to large corpora via HNSW, but often lacks fine-grained token interaction needed to rank the exact best passages for synthesis.
- **Decision:** Retrieve a broader candidate set (e.g., top-40 to 50 via hybrid SQL), then rerank with a cross-encoder to select the final top-5 chunks before prompting.
- **Explanation:** A bi-encoder is a fast scanner that narrows 1,000 resumes to 40; a cross-encoder is a careful reviewer who reads those 40 side-by-side with the job description to pick the best 5.
- **Trade-offs & Verification:**
  - *Pros:* Higher `Context Precision` and `Faithfulness` with smaller LLM context windows.
  - *Cons:* Extra reranker latency and infrastructure/API cost on every query.
  - *Verify in `eval/` :* Log stage-by-stage `MRR`, `Faithfulness`, `p95` latency, and estimated cost per 1,000 queries.

---

## ADR-005: Incremental Ingestion with Content Hashing & Contextual Headers

- **Status:** Accepted
- **Context:** Re-embedding entire document sets on minor edits wastes budget, and isolated chunks frequently lose document or section identity.
- **Decision:** Track document/section content hashes (e.g., SHA-256) for idempotent upserts/deletes, and optionally prepend short section/document context before embedding changed chunks.
- **Explanation:** If 5 pages out of 1,000 change, you shouldn't pay to re-read all 1,000—and each excerpt should carry a short label so it still makes sense out of context.
- **Trade-offs & Verification:**
  - *Pros:* Lower recurring embedding spend and faster syncs.
  - *Cons:* Added ingestion-time LLM/compute cost for contextual headers; requires careful delete/staleness handling.
  - *Verify in `eval/` :* Benchmark full re-index vs. incremental sync time and embedding spend.

---

## ADR-006: Do Not Adopt Late-Interaction Retrieval (ColBERT)

- **Status:** Accepted
- **Context:**
  Late-interaction retrieval models such as ColBERT provide fine-grained semantic matching by maintaining token-level document embeddings rather than representing an entire document with a single embedding. Although this approach can improve retrieval quality, it introduces additional storage, indexing, and computational requirements.

The current PostgreSQL-native RAG architecture uses:

-   Dense retrieval with pgvector and HNSW.
-   Lexical retrieval with PostgreSQL full-text search and GIN.
-   Reciprocal Rank Fusion (RRF) to combine retrieval results.
-   Cross-encoder reranking for fine-grained relevance assessment.

- **Decision:** We will not adopt ColBERT or other token-level late-interaction retrieval models in the current architecture. We will continue using single-vector document embeddings with hybrid dense and lexical retrieval, followed by cross-encoder reranking.

- **Explanation:**
1.  **Storage efficiency:** ColBERT requires multiple embedding vectors
    per document chunk, significantly increasing storage requirements
    compared with conventional single-vector embeddings.
2.  **Operational simplicity:** Maintaining token-level embeddings
    introduces additional ingestion, indexing, versioning, and retrieval
    complexity.
3.  **Existing retrieval architecture:** Dense and lexical retrieval
    provide complementary retrieval capabilities, while cross-encoder
    reranking provides fine-grained relevance assessment.
4.  **Cost-benefit considerations:** The expected retrieval-quality
    improvement does not currently justify the additional storage and
    infrastructure costs.
5.  **PostgreSQL-native design:** Maintaining a compact embedding
    representation aligns with the objective of keeping retrieval
    infrastructure simple and efficient within PostgreSQL.

- **Trade-offs & Verification:**
  *Pros:*
  -   Lower storage requirements.
  -   Simpler ingestion and embedding lifecycle management.
  -   Reduced database indexing complexity.
  -   Easier operational maintenance.

  *Cons:*
  -   Potentially lower retrieval quality for queries requiring fine-grained, token-level semantic matching.
  -   Greater reliance on cross-encoder reranking to improve candidate relevance.
---

## ADR-007: HNSW Index Maintenance & Lifecycle Management

- **Status:** Accepted
- **Context:** Continuously updated RAG corpora experience frequent upserts, deletes, and re-chunking. This creates dead tuples, index bloat, and potential HNSW graph degradation, increasing storage consumption, retrieval latency, and index maintenance overhead.
- **Decision:** Treat HNSW index maintenance as an operational concern. Use PostgreSQL VACUUM/autovacuum for dead tuple cleanup, and trigger HNSW index rebuilds (REINDEX) based on measurable index bloat, retrieval latency degradation, or ANN recall deterioration rather than fixed schedules. Introduce partitioning (e.g., by `tenant_id` or time) only when tenant isolation, data lifecycle, or index maintenance requirements justify the additional complexity.
- **Explanation:** VACUUM cleans up dead tuples and obsolete index entries but does not reconstruct the HNSW graph. REINDEX rebuilds the index using live vectors. Continuous updates can increase index maintenance costs, so rebuilds and partitioning should be driven by observed operational needs rather than assumptions.
- **Trade-offs & Verification:**
  - *Pros:* Controls index bloat, maintains retrieval performance, avoids unnecessary rebuilds, and keeps partitioning complexity low initially.
  - *Cons:* REINDEX consumes additional CPU, memory, disk I/O, and temporary storage; partitioning adds schema and query complexity. VACUUM alone cannot guarantee optimal graph structure.
  - *Verify in `eval/` :* Benchmark ANN Recall@K against exact search, retrieval p95/p99 latency, index size, dead tuple accumulation, and ingestion throughput before and after VACUUM/REINDEX under sustained upsert/delete workloads.

