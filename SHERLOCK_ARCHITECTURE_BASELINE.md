# Sherlock: Architecture Baseline (Milestone 0)

> **Baseline Commit:** `483af52` (`main`)
> **Audit Scope:** Investigation-only baseline prior to Milestone 1. No source code or dependencies were modified.

---

## 1. Current System Architecture

Sherlock is a local-first, read-only codebase intelligence system with **two parallel subsystems** exposed through a CLI (`app/main.py`) and a stdlib `ThreadingHTTPServer` + vanilla JS SPA (`app/api/routes.py`, `frontend/`):

### Subsystem A: Deterministic Code Intelligence & Grounded RAG
- **Security Layer (`app/tools/filesys.py`):** `SafeFilesystem` enforces repo-root containment, binary/null-byte detection, secret/credential redaction (`.env`, `*.pem`, `*.key`, etc.), and `max_file_size_bytes = 150_000`.
- **Indexer (`app/indexer.py`):** `RepositoryIndexer` chunks files into fixed 60-line non-overlapping blocks (`_chunk_lines`, line 881) and parses `.py` files with stdlib `ast` for `definitions`, `imports`, and `symbol_references`.
- **Storage & Retrieval (`app/storage.py`):** `IndexStore` (SQLite WAL) stores `repositories`, `files`, `chunks`, `chunk_fts` (FTS5 `unicode61` BM25), `chunk_embeddings` (`sqlite-vec` `vec0` `float[384]`), `definitions`, `imports`, `symbol_references`, `chat_sessions`, and `chat_messages`. Supports lexical, semantic (`all-MiniLM-L6-v2` via `app/llm/embedding_client.py`), and RRF (`k=60`) hybrid search.
- **RAG Pipeline (`app/rag/pipeline.py`):** `RAGPipeline` orchestrates retrieval → `assemble_context()` (`app/rag/context_builder.py`, 4,000-token budget, `S1..Sn` IDs) → LLM generation (`LLMGateway` or `OllamaClient` fallback) → deterministic `validate_citations()` (`app/rag/citation_validator.py`) → automatic abstention if 0 citations validate.

### Subsystem B: Sequential 6-Agent Pipeline
- **Coordinator (`app/orchestrator/orchestrator.py`):** `Orchestrator` runs 6 agents sequentially over `AnalysisContext` (`app/analysis/context.py`) and `RepositoryScanner` (`app/tools/repository_scanner.py`, in-memory AST scan):
  1. `RepositoryMapperAgent` (`app/agents/repository_mapper.py`)
  2. `FlowTracerAgent` (`app/agents/flow_tracer.py`)
  3. `ComponentAnalystAgent` (`app/agents/component_analyst.py`)
  4. `DataIntegrationAnalystAgent` (`app/agents/data_integration_analyst.py`)
  5. `GapAnalystAgent` (`app/agents/gap_analyst.py`)
  6. `TeacherAgent` (`app/agents/teacher.py`)
- **Fallback:** `BaseAgent._query_model_with_fallback()` (`app/agents/base.py:53-112`) falls back to deterministic static-AST synthesis when LLMs are unavailable or return empty fields.
- **Artifacts:** `ArtifactManager` (`app/analysis/artifacts.py`) writes 8 JSON/Markdown files per run under `workspace/<analysis_id>/`.

### Existing LLM Gateway & Quotas
- `LLMGateway` (`app/llm/gateway.py`) implements `LLMProvider` (`app/llm/models.py`), currently wiring `OllamaProvider` and `GroqProvider`, backed by `QuotaManager` (`app/llm/quota_manager.py`, `index/llm_quota.db`) and `UsageTracker` (`app/llm/usage_tracker.py`).

---

## 2. Verified Baseline Metrics & Test Suite

### Test Suite (Executed in Offline Mode)
- `tests/` (361 tests): **350 passed, 10 errors, 1 expected failure** (5.364s).
  - All 10 errors (`test_cli_ask.py`, `test_cli_stream.py`) stem from `NameError: name 'SherlockRequestHandler' is not defined` at `app/main.py:457`.
- `evaluation/tests/` (61 tests): **61 passed** (0.170s).

### Retrieval & Latency Baselines (Saved Artifacts)
- **35-query Gold Standard (`evaluation/benchmark/results/retrieval_ablation_20261030_190731.md`):**
  - BM25: `Recall@1=0.5810`, `Recall@5=0.8857`, `MRR=0.8000`, `P50=4.68 ms`
  - Dense (`sqlite-vec`): `Recall@1=0.7381`, `Recall@5=0.9143`, `MRR=0.9000`, `P50=7.57 ms`
  - Hybrid (RRF `k=60`): `Recall@1=0.6238`, `Recall@5=0.9143`, `MRR=0.8429`, `P50=7.74 ms`
- **Ollama Streaming vs Baseline (`results/baseline_benchmark.json` vs `results/streaming_benchmark.json`, 25 runs):**
  - Baseline Total P50 = `2,295.16 ms`; Streaming TTFT P50 = `91.89 ms`, Total P50 = `1,650.34 ms`.
- **Unmeasured:** Real-LLM groundedness, faithfulness, answer correctness, and cost per investigation remain unmeasured.

---

## 3. Confirmed Known Issues & Technical Debt

All 7 audit issues were **confirmed** in the current source code:
1. **Confirmed (`app/main.py:457`):** `cmd_ask` references `SherlockRequestHandler` without importing it (`NameError`, 10 test errors), and `SherlockRequestHandler.gateway` is `None` in CLI mode.
2. **Confirmed (`app/llm/gateway.py:198, 298`):** `_stream_with_reconcile()` references undefined `start_wall` (`NameError` on stream completion).
3. **Confirmed (`app/llm/gateway.py:189-190`):** Quota-exceeded streaming calls return `GenerationResult` instead of an `AsyncGenerator` (`TypeError`).
4. **Confirmed (`app/indexer.py` vs `app/tools/repository_scanner.py`):** Scanning and Python AST parsing are duplicated across two disconnected subsystems.
5. **Confirmed (`app/indexer.py:881-890`):** `_chunk_lines` uses fixed 60-line non-overlapping windows.
6. **Confirmed (`reports/SHERLOCK_RAG_EVALUATION_REPORT.md:104-148`):** RRF `k=60` trails dense-only at `Recall@1` (`0.6238` vs `0.7381`).
7. **Confirmed (`reports/SHERLOCK_RAG_EVALUATION_REPORT.md:192-230`):** Real-LLM groundedness and faithfulness remain unmeasured.
- **Additional Confirmed Debt:** `app/indexer.py:644` drops `resolution_status` from `_extract_call_references`; `app/llm/gateway.py:352` ignores `provider_input` during reconciliation; `app/llm/gateway.py:165` routes any `"/"` model string to `"groq"`; `app/rag/pipeline.py:270, 675` logs `ollama_client.model` even when `gateway` is used.

---

## 4. Components Worth Preserving
- `SafeFilesystem` (`app/tools/filesys.py`)
- `IndexStore` (`app/storage.py`) — SQLite FTS5 + `sqlite-vec` + RRF + symbol/chat tables
- `RepositoryIndexer` (`app/indexer.py`) & `EmbeddingClient` (`app/llm/embedding_client.py`)
- `context_builder.py` & `citation_validator.py` (`app/rag/`)
- `LLMGateway`, `LLMProvider`, `QuotaManager`, `UsageTracker` (`app/llm/`)
- `app/analysis/models.py` Pydantic schemas & `BaseAgent` static-AST fallback logic
- `evaluation/` harness and `tests/` suite
