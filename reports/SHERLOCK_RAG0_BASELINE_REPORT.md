# Sherlock RAG-0: Current-State Audit and Retrieval Evaluation Baseline

> **Baseline Commit:** `4835c1b` (`main`) | **Audit Mode:** Read-only code inspection + isolated reproducible benchmarks (no production retrieval changes).

---

## 1. Executive Summary

Sherlock's normal RAG inference path (`RAGPipeline.ask` / `ask_stream`) is a **fast, deterministic hybrid-retrieval + strict-citation pipeline** backed by SQLite FTS5 (`unicode61` BM25), `sqlite-vec` (`all-MiniLM-L6-v2`, 384-dim), and Reciprocal Rank Fusion (`rrf_k=60`). No LangGraph or multi-agent execution is involved in normal Q&A.

Across our new **56-question, AST-verified RAG-0 evaluation dataset** (`evaluation/rag/dataset.jsonl`) spanning 8 categories and 6 fixtures:
- **Hybrid RRF** achieves `Recall@1 = 0.6446`, `Recall@5 = 0.9949`, `Recall@10 = 1.0000`, `MRR = 0.8878`, and `NDCG@5 = 0.8995` at **`8.807 ms` P50** (`9.029 ms` P95).
- **Critical Weaknesses Identified:**
  1. **100% negative-query false-positive rate in Hybrid** (`0.7143` in BM25 and Vector independently) due to BM25 `OR` query expansion matching stopwords (`"where"`, `"is"`, `"service"`) and vector k-NN having no similarity threshold.
  2. **Definition vs. Caller/Importer inversion (`Recall@1 = 0.5714` on `symbol_class` & `dependency_import`):** `RAGPipeline._retrieve()` ignores Sherlock's `definitions`, `imports`, and `symbol_references` SQLite tables.
  3. **Fixed 60-line non-overlapping chunking** splits classes/methods across chunk boundaries (`services/user_service.py`, `services/billing_service.py`).
  4. **Unconditional re-indexing & re-embedding** for unchanged files (`app/indexer.py:557-587`), plus a bug in `IndexResult.duration_seconds` (`app/indexer.py:212` passes raw `time.monotonic()` instead of elapsed time).

---

## 2. Actual Current RAG Architecture & Mermaid Diagram

Normal Q&A enters via `/api/ask`, `/api/ask/stream`, `/api/chat/sessions/.../messages`, or `python -m app.main ask`, all invoking `RAGPipeline` (`app/rag/pipeline.py`). LangGraph (`SherlockGraphOrchestrator`) is **not** used in normal RAG inference.

```mermaid
flowchart LR
    Repo["Target Repository"] -->|1. SafeFilesystem + 60-line chunks + Python AST| Indexer["app/indexer.py<br/>RepositoryIndexer"]
    Indexer -->|files, chunks, chunk_fts, definitions, imports, symbol_references| DB[("SQLite<br/>index/sherlock.db")]
    Indexer -->|2. Explicit embed_chunks: all-MiniLM-L6-v2| Vec[("sqlite-vec<br/>chunk_embeddings float[384]")]

    User["User Query<br/>(/api/ask, ask CLI)"] --> Pipe["app/rag/pipeline.py<br/>RAGPipeline"]
    Pipe -->|3a. FTS5 BM25 'OR' prefix query| DB
    Pipe -->|3b. Cosine L2 k-NN| Vec
    DB & Vec -->|4. RRF k=60 + dedup| Ctx["app/rag/context_builder.py<br/>assemble_context (4000 tokens, S1..Sn)"]
    Ctx -->|5. Grounded Prompt| GW["app/llm/gateway.py<br/>LLMGateway (OpenRouter)"]
    GW --> Cite["app/rag/citation_validator.py<br/>Deterministic [Sn] Validator"]
    Cite -->|0 valid citations| Abstain["Abstain"]
    Cite -->|>=1 valid citations| Answer["Grounded Answer + Citations"]
```

---

## 3. Source-File Implementation Inventory

| Component | Actual Implementation | Source File | Current Behavior | Known Limitation |
|---|---|---|---|---|
| **Filesystem Guard** | `SafeFilesystem` | `app/tools/filesys.py` | Root containment, binary/secret filtering, 150 KB cap | Skips files >150 KB completely |
| **Chunking** | `_chunk_lines` | `app/indexer.py:881-890` | Fixed 60-line non-overlapping blocks | Splits classes/functions; no `parent_class` metadata |
| **AST Extraction** | `_extract_python_symbols`, `_extract_call_references` | `app/indexer.py:659-737` | Extracts Python defs, imports, call sites | Python-only; drops `resolution_status` (`app/indexer.py:644`) |
| **Lexical Search** | `IndexStore.search_chunks` | `app/storage.py:452-478` | FTS5 `unicode61` BM25 with `"term*" OR ...` | `OR` expansion causes stopword false positives |
| **Embeddings** | `EmbeddingClient` | `app/llm/embedding_client.py` | Local `all-MiniLM-L6-v2` (384-dim, CPU) | Separate `embed_chunks` step; re-embeds unchanged files |
| **Vector Search** | `IndexStore.search_chunk_embeddings` | `app/storage.py:601-652` | `sqlite-vec` L2 distance on unit vectors | No minimum cosine similarity threshold |
| **Hybrid RRF** | `IndexStore.hybrid_search` | `app/storage.py:672-793` | `sum(1/(60+rank_i))`, lexical=50, semantic=50 | No symbol/AST boost or reranker |
| **Context Assembly** | `assemble_context` | `app/rag/context_builder.py:130-223` | Greedy packing up to 4,000 tokens, `S1..Sn` IDs | Fixed chunk window can waste context budget |
| **Generation** | `RAGPipeline._generate_answer` | `app/rag/pipeline.py:806-848` | Calls `LLMGateway` (OpenRouter) | Abstains if `OPENROUTER_API_KEY` unset |
| **Citation Validator** | `validate_citations` | `app/rag/citation_validator.py:88-151` | Regex `[S<n>]` + evidence/repo/path/line check | Checks citation existence, not claim entailment |

---

## 4. Indexing, Chunking, Embedding, BM25, Vector & RRF Design Details

- **Indexing vs. Embedding:** Separate operations (`index_repository()` vs. `embed_chunks()`). Neither skips unchanged files (`_index_file()` deletes and re-inserts chunks unconditionally; `embed_chunks()` re-embeds all chunks for `repo_id`). Deleted files are cleaned up by `_remove_stale_files()` + `delete_chunks_for_file()` (which removes `chunks`, `chunk_fts`, and `chunk_embeddings`).
- **BM25 vs. Vector Execution:** Executed sequentially in `IndexStore.hybrid_search()` (`limit=50` each), fused via `1/(60 + rank_i)` with `lexical_rank` tiebreaker, deduplicated by `chunk_id`. No post-RRF filtering or reranking exists.
- **Fallbacks:** If `EmbeddingClient` is unavailable, `hybrid_search()` degrades to lexical-only. If retrieval returns 0 chunks or `validate_citations()` returns 0 valid `[S<n>]` citations, `RAGPipeline` abstains.

---

## 5. Evaluation Dataset (`evaluation/rag/dataset.jsonl`)

- **Size:** **56 deterministic, AST-verified questions** (49 positive, 7 negative, 70 expected evidence items) across 6 fixtures (`user_management`, `payment_billing`, `calc`, `dataproc`, `utils`, `webapp`).
- **Category Distribution (7 each):** `exact_identifier`, `semantic`, `symbol_class`, `dependency_import`, `execution_flow`, `cross_file`, `configuration`, `negative_ambiguous`.
- **Difficulty Distribution:** `easy` (30), `medium` (20), `hard` (6).
- **Validation (`validate_dataset.py`):** 0 invalid labels, 0 duplicates, 100% AST-verified symbols.

---

## 6. Retrieval Benchmark Results (`evaluation/rag/results/baseline/retrieval_baseline.json`)

| Metric | BM25 (FTS5) | Vector (`sqlite-vec`) | Hybrid (RRF `k=60`) |
|---|---:|---:|---:|
| **Recall@1** | `0.6446` | `0.5629` | **`0.6446`** |
| **Recall@3** | `0.9269` | `0.9507` | **`0.9507`** |
| **Recall@5** | **`0.9949`** | `0.9881` | **`0.9949`** |
| **Recall@10** | `0.9949` | `0.9932` | **`1.0000`** |
| **Precision@1** | **`0.7755`** | `0.6939` | **`0.7755`** |
| **Precision@5** | **`0.4684`** | `0.3912` | `0.3782` |
| **MRR** | `0.8844` | `0.8333` | **`0.8878`** |
| **NDCG@5** | `0.8933` | `0.8564` | **`0.8995`** |
| **NDCG@10** | `0.8933` | `0.8580` | **`0.9010`** |
| **Negative False-Positive Rate** | `0.7143` | `0.7143` | **`1.0000`** |
| **Duplicate Result Rate** | `0.0000` | `0.0000` | `0.0000` |
| **Latency P50 (ms)** | **`5.139`** | `8.771` | `8.807` |
| **Latency P95 (ms)** | **`5.496`** | `9.143` | `9.029` |

### Per-Category Hybrid (RRF) Metrics

| Category | Count | Recall@1 | Recall@3 | Recall@5 | MRR | NDCG@5 |
|---|---:|---:|---:|---:|---:|---:|
| `configuration` | 7 | `0.8571` | `1.0000` | `1.0000` | `0.9286` | `0.9473` |
| `cross_file` | 7 | `0.3214` | `0.7262` | `0.9643` | `0.9286` | `0.8893` |
| `dependency_import` | 7 | `0.5714` | `1.0000` | `1.0000` | `0.7857` | `0.8418` |
| `exact_identifier` | 7 | `0.7143` | `1.0000` | `1.0000` | `0.8571` | `0.8946` |
| `execution_flow` | 7 | `0.7619` | `1.0000` | `1.0000` | `0.9286` | `0.9473` |
| `semantic` | 7 | `0.7143` | `0.9286` | `1.0000` | `1.0000` | `0.9345` |
| `symbol_class` | 7 | `0.5714` | `1.0000` | `1.0000` | `0.7857` | `0.8418` |
| `negative_ambiguous` | 7 | — | — | — | — | **FP Rate: `1.0000`** |

---

## 7. Performance Benchmark Results (`evaluation/rag/results/baseline/latency_baseline.json`)

Measured on `user_management` (6 files, 208 lines, 7 chunks, 30 definitions, 19 imports, 7 embeddings, SQLite DB `1,822,720` bytes, max RSS `569.34 MB`, `embedding_seconds = 0.058s`, 10 warm repetitions):

| Stage | Mean (ms) | P50 (ms) | P95 (ms) |
|---|---:|---:|---:|
| Cold Query Embedding | `95.394` | — | — |
| Warm Query Embedding | `2.805` | `2.678` | `3.161` |
| BM25 Search (FTS5) | `0.159` | `0.153` | `0.219` |
| Vector Search (`sqlite-vec`) | `0.249` | `0.255` | `0.285` |
| Hybrid RRF Search | `0.315` | `0.297` | `0.388` |
| Context Assembly | `0.259` | `0.259` | `0.303` |
| **End-to-End Retrieval (warm)** | **`3.592`** | **`3.562`** | **`3.963`** |

*(Note: `IndexResult.duration_seconds` in `app/indexer.py:212` erroneously recorded `681686.108` because `_finalize(result, start)` passes raw `time.monotonic()` instead of `time.monotonic() - start`.)*

---

## 8. Failure Analysis (Observed Patterns)

| ID | Expected Evidence | Actual Top-1 Retrieved | Failure Class | Responsible Component | Proposed Fix & Impact |
|---|---|---|---|---|---|
| `RAG-050`–`RAG-056` | `[]` (`no_relevant_result`) | Irrelevant chunks (`0.016`–`0.033` RRF) | Incorrect negative-query behavior (100% FP) | `search_chunks` (`OR` stopwords) & `search_chunk_embeddings` (no threshold) | Remove `OR` stopword expansion; add cosine similarity floor (High impact, Low complexity) |
| `RAG-001` | `services/user_service.py` | `controllers/user_controller.py` | Definition vs. caller inversion | `RAGPipeline._retrieve` ignores `definitions` table | Query/boost `definitions` on definition queries (High impact, Medium complexity) |
| `RAG-015`, `RAG-037` | `services/user_service.py` / `billing_service.py` | Split across `:1-60` and `:61-94` | Chunk boundary problem | `app/indexer.py:_chunk_lines` (fixed 60 lines) | AST-aware function/class chunking + `parent_class` metadata (High impact, Medium complexity) |
| `RAG-022` | `services/user_service.py` (importer) | `repositories/user_repository.py` (definition) | Missing relationship / import routing | `RAGPipeline._retrieve` ignores `imports` table | Route/boost `imports` table for dependency queries (Medium impact, Medium complexity) |
| `RAG-033` | `services/billing_service.py` (caller) | `gateways/payment_gateway.py` (callee) | Missing call-graph signal | `RAGPipeline._retrieve` ignores `symbol_references` | Use `symbol_references` + fix dropped `resolution_status` (Medium impact, Medium complexity) |

---

## 9. Recommended Roadmap (RAG-1 through RAG-7)

- **RAG-1:** Fix BM25 stopword/`AND`-fallback query construction, add vector similarity cutoff to eliminate negative false positives, and fix `IndexResult.duration_seconds` + content-hash skip on unchanged files.
- **RAG-2:** AST-aware Python chunking with `parent_class` & `symbol_name` metadata (preserving 60-line fallback for non-Python).
- **RAG-3:** Symbol-, import-, and reference-aware retrieval boosting (`definitions`, `imports`, `symbol_references`).
- **RAG-4:** Tuned weighted RRF / cross-encoder reranking.
- **RAG-5:** Query rewriting & multi-query decomposition for `cross_file` and `execution_flow` queries.
- **RAG-6:** Context compression & dependency-ordered packing.
- **RAG-7:** End-to-end generation faithfulness & groundedness evaluation with OpenRouter + Langfuse.

---

## 10. Test & Regression Results & Explicit Audit Limitations

- **`tests/`:** **389 tests run in 5.715s → 388 passed, 1 expected failure, 0 errors, 0 failures** (identical to pre-RAG-0 baseline).
- **`evaluation/tests/`:** **64 tests run in 2.060s → 64 passed, 0 errors, 0 failures** (61 existing + 3 new tests in `evaluation/tests/test_rag0_baseline.py`).
- **Audit Limitations:** Retrieval metrics measure file-level relevance on synthetic Python fixtures (56 queries); they do **not** measure LLM answer faithfulness, groundedness, or large-repo (>1,000 files) scaling.
