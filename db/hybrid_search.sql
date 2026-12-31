-- Parameterized hybrid retrieval: dense HNSW + lexical GIN, fused with RRF.
--
-- Bind with psycopg named parameters:
--   query_embedding  vector(1536)
--   query_text       text
--   candidate_limit  integer   -- per-branch pool, default 50
--   rrf_k            integer   -- RRF constant, default 60
--   result_limit     integer   -- fused rows to return
--   metadata_filter  jsonb     -- '{}' disables filtering; otherwise metadata @> filter
--
-- Run inside a transaction after:
--   SELECT set_config('app.tenant_id', <tenant>, true);
--   SELECT set_config('hnsw.ef_search', <ef_search>, true);
--   SELECT set_config('hnsw.iterative_scan', 'relaxed_order', true);  -- pgvector >= 0.8
--
-- Tenant isolation is enforced by RLS on chunks. Do not rely on a caller-supplied
-- tenant predicate, and never interpolate query_text into this statement.
-- Bind parameters are referenced directly so PostgreSQL can use the HNSW and GIN indexes.

WITH dense_candidates AS (
    SELECT
        c.chunk_id,
        c.embedding <=> %(query_embedding)s::vector(1536) AS distance
    FROM chunks c
    WHERE %(metadata_filter)s::jsonb = '{}'::jsonb
       OR c.metadata @> %(metadata_filter)s::jsonb
    ORDER BY c.embedding <=> %(query_embedding)s::vector(1536), c.chunk_id
    LIMIT %(candidate_limit)s
),
dense AS (
    SELECT
        chunk_id,
        row_number() OVER (ORDER BY distance, chunk_id) AS rank
    FROM dense_candidates
),
lexical_candidates AS (
    SELECT
        c.chunk_id,
        ts_rank_cd(
            c.tsv,
            websearch_to_tsquery('english', %(query_text)s)
        ) AS rank_score
    FROM chunks c
    WHERE btrim(%(query_text)s) <> ''
      AND c.tsv @@ websearch_to_tsquery('english', %(query_text)s)
      AND (
          %(metadata_filter)s::jsonb = '{}'::jsonb
          OR c.metadata @> %(metadata_filter)s::jsonb
      )
    ORDER BY rank_score DESC, c.chunk_id
    LIMIT %(candidate_limit)s
),
lexical AS (
    SELECT
        chunk_id,
        row_number() OVER (ORDER BY rank_score DESC, chunk_id) AS rank
    FROM lexical_candidates
),
fused AS (
    SELECT
        COALESCE(d.chunk_id, l.chunk_id) AS chunk_id,
        d.rank AS dense_rank,
        l.rank AS lexical_rank,
        COALESCE(1.0 / (%(rrf_k)s::integer + d.rank), 0.0)
            + COALESCE(1.0 / (%(rrf_k)s::integer + l.rank), 0.0) AS rrf_score
    FROM dense d
    FULL OUTER JOIN lexical l
        ON l.chunk_id = d.chunk_id
)
SELECT
    c.tenant_id,
    c.doc_id,
    c.chunk_id,
    c.chunk_index,
    c.page_num,
    c.page_end,
    c.content,
    c.contextual_header,
    c.retrieval_text,
    c.metadata,
    f.dense_rank,
    f.lexical_rank,
    f.rrf_score
FROM fused f
JOIN chunks c
    ON c.chunk_id = f.chunk_id
ORDER BY f.rrf_score DESC, c.chunk_id
LIMIT %(result_limit)s;
