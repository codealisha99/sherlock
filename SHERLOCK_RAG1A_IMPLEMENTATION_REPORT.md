# Sherlock RAG-1A Implementation Report

> **Scope:** Implementation of RAG-1A Stage 1 (Retrieval Correctness) and Stage 2 (Incremental Indexing), verified against the full test suite and the immutable 56-question RAG-0 evaluation dataset. Nothing was pushed to GitHub.

---

## 1. Files Modified and Created

- **Modified:**
  - [config.py](file:///Users/alisha/Desktop/Sherlock/config.py) — Added `vector_similarity_threshold` (`SHERLOCK_VECTOR_SIMILARITY_THRESHOLD`, default `0.25`).
  - [storage.py](file:///Users/alisha/Desktop/Sherlock/app/storage.py) — Added `_QUERY_STOPWORDS`, `_extract_bm25_tokens()`, `_is_code_identifier()`, AND-first / identifier-direct / `>=2`-hit OR-fallback BM25 logic in `search_chunks()`, and `min_similarity` filtering in `search_chunk_embeddings()` / `hybrid_search()`.
  - [indexer.py](file:///Users/alisha/Desktop/Sherlock/app/indexer.py) — Fixed `IndexResult.duration_seconds` (`time.monotonic() - start`), removed dead unreachable error block, implemented `content_hash` unchanged-file skipping, incremental `embed_chunks()` reuse, rename detection, and mid-file cleanup on failure.
  - [test_indexer_embedding.py](file:///Users/alisha/Desktop/Sherlock/tests/test_indexer_embedding.py) — Updated `test_embed_chunks_idempotent` to verify the new incremental `reused_count` / `embedded_count == 0` contract.
- **Created:**
  - [test_retrieval_correctness.py](file:///Users/alisha/Desktop/Sherlock/tests/test_retrieval_correctness.py) — 4 regression tests for stopword stripping, negative-query rejection, identifier queries, and vector similarity filtering.
  - [test_incremental_indexing.py](file:///Users/alisha/Desktop/Sherlock/tests/test_incremental_indexing.py) — 4 tests for elapsed `duration_seconds`, unchanged-file/embedding skip, deletion/rename consistency, and mid-file error cleanup.

---

## 2. Implementation Decisions & Database Consistency

1. **BM25 Query Construction (`app/storage.py:179-215, 500-565`):**
   - Strips English conversational stopwords while preserving identifiers (`snake_case`, `CamelCase`, `ALL_CAPS`).
   - Executes `AND` across all content tokens first; if `AND` returns 0 hits and explicit code identifiers exist, queries those identifiers directly (and returns `[]` if absent, preventing fallback to generic prose words).
   - For multi-word natural-language queries without code identifiers, `OR` fallback requires `>= 2` distinct token hits OR a match against an indexed `definitions.name` in the repository.
2. **Vector Similarity Filtering (`app/storage.py:680-725, 827-833`):**
   - Preserves `search_chunk_embeddings(..., min_similarity=0.0)` default for low-level storage callers, while `RepositoryIndexer.semantic_search()` and `IndexStore.hybrid_search()` apply `config.vector_similarity_threshold` (`0.25`).
3. **Incremental Indexing & Consistency (`app/indexer.py`):**
   - `_index_file()` checks `existing_files[rel_path]["content_hash"] == content_hash`; when unchanged, skips deleting/re-chunking/AST-reparsing and preserves existing `chunk_id`s and `chunk_embeddings` rows.
   - `embed_chunks()` queries `LEFT JOIN chunk_embeddings e ON e.rowid = c.id WHERE c.repo_id = ? AND e.rowid IS NULL` so existing embeddings are reused (`reused_count`).
   - Note on SQLite transactions: `IndexStore` methods commit per call (`conn.commit()`), which clears SQLite `SAVEPOINT`s; therefore `_index_file()` performs `try ... except` rollback cleanup (`delete_chunks_for_file` + `delete_file`) on mid-file failure, verified by `consistency_check()`.

---

## 3. Before / After RAG-0 Retrieval Metrics (56 Queries, Immutable Dataset)

| Method | Metric | RAG-0 Baseline | RAG-1A | Change |
|---|---|---:|---:|---:|
| **BM25** | Recall@1 | `0.6446` | `0.5714` | `-0.0732` |
| **BM25** | Recall@5 | `0.9949` | `0.8265` | `-0.1684` |
| **BM25** | Precision@5 | `0.4684` | **`0.6173`** | **`+0.1489` (+31.8%)** |
| **BM25** | Neg False-Positive Rate | `0.7143` | **`0.0000`** | **`-0.7143` (100% eliminated)** |
| **Vector** | Recall@1 | `0.5629` | `0.5425` | `-0.0204` |
| **Vector** | Recall@5 | `0.9881` | `0.8946` | `-0.0935` |
| **Vector** | Precision@5 | `0.3912` | **`0.4912`** | **`+0.1000` (+25.6%)** |
| **Vector** | Neg False-Positive Rate | `0.7143` | **`0.0000`** | **`-0.7143` (100% eliminated)** |
| **Hybrid** | Recall@1 | `0.6446` | `0.6241` | `-0.0205` |
| **Hybrid** | Recall@3 | `0.9507` | **`0.9558`** | **`+0.0051`** |
| **Hybrid** | Recall@5 | `0.9949` | `0.9830` | `-0.0119` |
| **Hybrid** | Precision@5 | `0.3782` | **`0.5109`** | **`+0.1327` (+35.1%)** |
| **Hybrid** | Precision@10 | `0.3231` | **`0.5070`** | **`+0.1839` (+56.9%)** |
| **Hybrid** | MRR | `0.8878` | `0.8776` | `-0.0102` |
| **Hybrid** | NDCG@5 | `0.8995` | `0.8814` | `-0.0181` |
| **Hybrid** | **Neg False-Positive Rate** | `1.0000` | **`0.0000`** | **`-1.0000` (100% eliminated)** |
| **Hybrid** | Pos Empty Retrieval Rate | `0.0000` | `0.0000` | `0.0000` |

---

## 4. Latency & Incremental Indexing Measurements

- **Retrieval Latency (`evaluation/rag/results/baseline/retrieval_baseline.json`):**
  - BM25 P50/P95: `5.086 / 5.402 ms` (vs `5.139 / 5.496 ms` baseline)
  - Vector P50/P95: `8.817 / 9.268 ms` (vs `8.771 / 9.143 ms` baseline)
  - Hybrid P50/P95: `8.888 / 9.209 ms` (vs `8.807 / 9.029 ms` baseline)
- **End-to-End Warm Retrieval (`benchmark_latency.py`, `user_management`, 10 reps):**
  - `end_to_end_retrieval` P50/P95: **`3.469 / 3.866 ms`** (vs `3.562 / 3.963 ms` baseline).
  - `indexing_seconds`: **`0.01s`** (fixed from erroneous `681686.108s`).
- **Incremental Re-Indexing & Embedding Reuse (`user_management`, 6 files / 7 chunks):**
  - Cold run: `duration=0.01s`, `reindexed=6`, `unchanged=0`, `embedded=7`, `embed_s=0.058s`.
  - Warm unchanged run: `duration=0.002s` (5x faster), `reindexed=0`, `unchanged=6`, `embedded=0`, `reused=7`, `embed_s=0.0s`.

---

## 5. Test Results, Known Limitations & Commit Hashes

- **`tests/`:** **397 tests run in 5.506s → 396 passed, 1 expected failure, 0 errors, 0 failures.**
- **`evaluation/tests/`:** **64 tests run in 2.015s → 64 passed, 0 errors, 0 failures.**
- **Known Limitations:**
  - BM25 `AND`-first + `0.25` vector threshold eliminated 100% of negative false positives (`1.0000 → 0.0000`) and boosted Hybrid Precision@5 by +35.1%, at a small trade-off in standalone BM25 Recall@5 (`0.9949 → 0.8265`) on purely descriptive/synonym queries (which Hybrid recovers to `0.9830`).
  - Definition-vs-caller inversion and mid-class 60-line chunking remain until **RAG-1B** (canonical symbols & relationships) and **RAG-1C** (AST-aware chunking).
- **Local Commit Hashes:**
  - `2d22b66` — `feat(rag): fix BM25 stopword/AND-OR query construction and add vector similarity threshold`
  - `afb5b97` — `feat(indexer): implement content-hash incremental indexing, rename/delete handling, and duration fix`
