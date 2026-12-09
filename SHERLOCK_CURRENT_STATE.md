# Sherlock: Current-State Technical Audit

> **Audit Scope:** Investigation-only audit of `/Users/alisha/Desktop/Sherlock` (HEAD `483af52`). No source code, packages, or configurations were modified.

---

## 1. Executive Summary of Current State

Sherlock is a **read-only, local-first codebase intelligence and architecture-exploration system** written in Python. Rather than being a single monolithic RAG chatbot, the actual codebase consists of **two distinct, parallel subsystems** unified behind a CLI (`app/main.py`) and a stdlib multi-threaded HTTP server + vanilla JS SPA (`app/api/routes.py`, `frontend/`):

1. **Deterministic Indexer & Grounded Hybrid-RAG Engine (`app/indexer.py`, `app/storage.py`, `app/rag/pipeline.py`)**:
   - Indexes repositories into SQLite (`index/sherlock.db`) with **FTS5** (`unicode61` BM25) lexical search, **`sqlite-vec`** (`float[384]`) vector search using local `sentence-transformers/all-MiniLM-L6-v2` embeddings, and **Reciprocal Rank Fusion (RRF)**.
   - Parses Python files via stdlib `ast` for symbol definitions, imports, and call-site references.
   - Answers natural-language questions via `RAGPipeline` (`/api/ask`, `/api/ask/stream`, `ask` CLI) with token-budgeted context assembly (`[S1]`, `[S2]` source IDs), **deterministic citation validation**, and **automatic abstention** when evidence or citations fail validation.
   - Supports persistent multi-turn chat sessions (`chat_sessions`, `chat_messages` tables in `app/storage.py`).

2. **Sequential 6-Agent Architecture Analysis Pipeline (`app/orchestrator/orchestrator.py`, `app/agents/*`)**:
   - Uses a separate in-memory scanner (`app/tools/repository_scanner.py`) and shared `AnalysisContext` (`app/analysis/context.py`) to run 6 sequential agents: **Repository Mapper → Flow Tracer → Component Analyst → Data & Integration Analyst → Gap Analyst → Teacher Agent**.
   - Produces a **10-page technical briefing** persisted as JSON + Markdown artifacts under `workspace/<analysis_id>/`.
   - Every agent uses `BaseAgent._query_model_with_fallback()` (`app/agents/base.py`), which tries `LLMGateway` (GroqCloud or Ollama) or `OllamaClient`, and **falls back deterministically to static AST synthesis** if no LLM is available or if the LLM returns empty fields.

3. **LLM Gateway & Budget Protection (`app/llm/gateway.py`, `app/llm/quota_manager.py`, `app/llm/providers/*`)**:
   - Already implements a provider-agnostic `LLMProvider` protocol (`app/llm/models.py`), `GroqProvider`, `OllamaProvider`, SQLite-backed durable quota/rate-limit reservations (`index/llm_quota.db`), and usage telemetry (`UsageTracker`).
   - **Important nuance:** By default (`enable_ai=False` in `run_server()`), the web server starts with AI disabled, and `config.py` defaults `llm_provider` to `"ollama"`.

---

## 2. What Sherlock Currently Does & End-to-End Request Lifecycle

### 2.1 Problem Solved & Target Users
- **Problem:** Developers onboarding onto unfamiliar repositories struggle to build a reliable mental model quickly, while generic LLM chat tools hallucinate file paths, symbols, and behaviors or require uploading proprietary source code to third-party services.
- **Target Users:** Software engineers onboarding to a new codebase, technical leads/auditors reviewing architecture and technical debt, and privacy-sensitive teams needing local-first code search and grounded Q&A.

### 2.2 How a Codebase Enters the System
1. **Security & Boundary Enforcement (`app/tools/filesys.py`):** `SafeFilesystem` resolves all paths against the repository root (blocking `..` traversal), skips ignored directories (`.git`, `node_modules`, `.venv`, etc. in `config.py:125-146`), redacts/skips secret files (`.env`, `*.pem`, `*.key`, `credentials.json`, etc.), skips binary extensions and null-byte files, and enforces `max_file_size_bytes = 150_000` (150 KB) and `max_files_to_index = 2500`.
2. **Path A — SQLite Indexing (`RepositoryIndexer.index_repository` in `app/indexer.py:90`):**
   - Respects `.gitignore` patterns (`_load_gitignore`).
   - Splits every text file into **fixed 60-line non-overlapping chunks** (`_chunk_lines` in `app/indexer.py:881-890`).
   - For `.py` files, parses `ast.parse(content)` to extract top-level functions, async functions, classes, methods (`definitions`), imports (`imports`), and call sites (`symbol_references`).
   - Stores everything transactionally in `index/sherlock.db` (`repositories`, `files`, `chunks`, `chunk_fts`, `definitions`, `imports`, `symbol_references`, `index_log`).
   - **Optional Vector Embedding (`RepositoryIndexer.embed_chunks` in `app/indexer.py:260`):** Explicitly invoked separately (CLI `embed` or API). Batch-encodes chunk text with `all-MiniLM-L6-v2`, L2-normalizes vectors, and stores them in `chunk_embeddings` (`vec0` virtual table).
3. **Path B — Multi-Agent Scanning (`Orchestrator.run_analysis` in `app/orchestrator/orchestrator.py:70`):**
   - `AnalysisContext.initialize_index()` invokes `RepositoryScanner.scan()` (`app/tools/repository_scanner.py`), which builds an in-memory `RepositoryIndex` (directory tree, languages, candidate entry points, config/dependency files, Python AST classes/functions/route decorators, and `TODO`/`FIXME` comments).

### 2.3 Complete Lifecycle of a User Request (Concrete Example)

**Scenario:** A developer indexes a Python web repository (e.g., `/path/to/my-service`) and asks: *"How does request authentication flow from the API route to the database, and where are the gaps?"*

1. **Indexing:** User clicks **Index Workspace** in the UI (`POST /api/index`) or runs `python -m app.main index /path/to/my-service` (followed by `embed` for semantic vectors). `RepositoryIndexer` chunks files into 60-line blocks, populates FTS5 and AST tables, and returns `repo_id`.
2. **Question Submission:** User asks the question via UI (`POST /api/ask` or `POST /api/ask/stream`) or CLI (`python -m app.main ask --repo-id <id> --question "..."`).
3. **Stage 1 — Validation (`RAGPipeline.ask` in `app/rag/pipeline.py:148-166`):** Verifies non-empty question and that `repo_id` exists in `IndexStore`.
4. **Stage 2 — Hybrid Retrieval (`app/rag/pipeline.py:799-827`, `app/storage.py:672-793`):**
   - **Lexical (FTS5):** Expands query terms into `"term1*" OR "term2*"` against `chunk_fts`, ranking top 50 candidates with `bm25(chunk_fts)`.
   - **Semantic (`sqlite-vec`):** Encodes the query once via `EmbeddingClient.embed_text()` (384-dim, L2-normalized) and runs nearest-neighbor search (`k=50`) on `chunk_embeddings`.
   - **RRF Fusion:** Deduplicates by `chunk_id` and computes `rrf_score = sum(1 / (60 + rank_i))`, returning the top `limit` (default 10) chunks.
5. **Stage 3 — Bounded Context Assembly (`app/rag/context_builder.py:130-223`):**
   - Deduplicates chunks, estimates tokens (`tiktoken` `cl100k_base` if installed, else word/punctuation heuristic), and greedily packs chunks up to `max_context_tokens = 4000`.
   - Assigns sequential source IDs (`S1`, `S2`, ...) and builds a trusted `citation_map` mapping `S<n>` → `{repo_id, file_path, start_line, end_line, content}`.
6. **Stage 4 — LLM Generation (`app/rag/pipeline.py:829-880`):**
   - Constructs a strict grounding system prompt instructing the model to cite `[S1]`, `[S2]`, treat code as untrusted data, and never invent symbols.
   - Calls `self.gateway.generate(...)` if configured, otherwise `self.ollama_client.generate(...)`.
7. **Stage 5 & 6 — Deterministic Citation Validation & Abstention (`app/rag/citation_validator.py:88-151`, `app/rag/pipeline.py:286-310`):**
   - Extracts `[S<n>]` tokens via regex `r"\[S(\d+)\]"`.
   - Verifies each ID exists in `citation_map`, belongs to `repo_id`, has a safe repo-relative path, and has `1 <= start_line <= end_line`.
   - **If zero citations validate**, `RAGPipeline` **abstains** (`abstained=True`) rather than returning an ungrounded answer.
8. **Alternative — 10-Page Architectural Briefing (`POST /api/analyze` or `--analyze`):**
   - `Orchestrator` runs the 6 agents sequentially. Each agent queries `LLMGateway` / `OllamaClient` for structured Pydantic JSON or falls back to static AST synthesis, writing 8 artifact files to `workspace/<analysis_id>/` and rendering the 10-page interactive explorer (with Mermaid diagrams) in the web UI.

---

## 3. Current Architecture & Technologies

### 3.1 Architecture Diagram

```mermaid
flowchart TB
    User["User (Web UI / CLI)"]

    subgraph Entrypoints["Entrypoints & API Layer"]
        CLI["app/main.py<br/>CLI Subcommands & Server"]
        HTTP["app/api/routes.py<br/>ThreadingHTTPServer + BaseHTTPRequestHandler"]
        UI["frontend/<br/>Vanilla HTML/CSS/JS SPA + Mermaid CDN"]
    end

    User -->|CLI| CLI
    User -->|Browser| UI
    UI -->|REST + SSE| HTTP

    subgraph RagSubsystem["Subsystem A: Deterministic Index & Grounded RAG"]
        Indexer["app/indexer.py<br/>RepositoryIndexer (60-line chunks + Python AST)"]
        Embed["app/llm/embedding_client.py<br/>all-MiniLM-L6-v2 (384-dim)"]
        Store["app/storage.py<br/>IndexStore (SQLite + FTS5 + sqlite-vec)"]
        RAG["app/rag/pipeline.py<br/>RAGPipeline"]
        CtxBuild["app/rag/context_builder.py<br/>Token Budget + S1..Sn Packing"]
        CiteVal["app/rag/citation_validator.py<br/>Deterministic [Sn] Validator"]
    end

    subgraph AgentSubsystem["Subsystem B: 6-Agent Architecture Analysis"]
        Orch["app/orchestrator/orchestrator.py<br/>Orchestrator"]
        Scanner["app/tools/repository_scanner.py<br/>RepositoryScanner (In-Memory AST)"]
        Ctx["app/analysis/context.py<br/>AnalysisContext"]
        Agents["app/agents/*<br/>Mapper → Flow → Component → Data → Gap → Teacher"]
        Artifacts["app/analysis/artifacts.py<br/>workspace/*.json + README_ANALYSIS.md"]
    end

    subgraph Security["Shared Security Guard"]
        FS["app/tools/filesys.py<br/>SafeFilesystem (Traversal, Secrets, Binary, Size)"]
    end

    subgraph LLMInfra["LLM Gateway & Observability"]
        GW["app/llm/gateway.py<br/>LLMGateway (LLMProvider Protocol)"]
        Quota["app/llm/quota_manager.py<br/>SQLite Quota & Rate Limits (llm_quota.db)"]
        Groq["app/llm/providers/groq_provider.py<br/>GroqProvider"]
        OllamaP["app/llm/providers/ollama_provider.py<br/>OllamaProvider → OllamaClient"]
        LangSmith["app/rag/tracing.py & app/langsmith_config.py<br/>Opt-in LangSmith Tracing"]
    end

    CLI --> Indexer
    CLI --> RAG
    CLI --> Orch
    HTTP --> Indexer
    HTTP --> RAG
    HTTP --> Orch

    Indexer --> FS
    Indexer --> Embed
    Indexer --> Store
    RAG --> Store
    RAG --> Embed
    RAG --> CtxBuild
    RAG --> CiteVal
    RAG --> GW
    RAG --> LangSmith

    Orch --> Ctx
    Ctx --> Scanner
    Scanner --> FS
    Orch --> Agents
    Agents -->|LLM or Static AST Fallback| GW
    Agents --> Artifacts

    GW --> Quota
    GW --> Groq
    GW --> OllamaP
```

### 3.2 Technology Inventory

| Technology | Where Used | Responsibility | Essential or Replaceable |
|---|---|---|---|
| **Python 3.12** (`.venv`) | Entire backend | Core runtime, stdlib `ast`, `sqlite3`, `http.server` | Essential (core language) |
| **SQLite + WAL** | `app/storage.py`, `app/llm/quota_manager.py` | Persistent index (`sherlock.db`), chat history, quota state (`llm_quota.db`) | Essential (local-first persistence) |
| **SQLite FTS5 (`unicode61`)** | `app/storage.py:83-89, 452-478` | Lexical BM25 full-text search over code chunks | Essential for model-free search; replaceable |
| **`sqlite-vec` (`vec0`)** | `app/storage.py:34-40, 206-230, 506-667` | Local vector storage & L2 nearest-neighbor search (`float[384]`) | Replaceable (optional; graceful fallback if missing) |
| **`sentence-transformers` (`all-MiniLM-L6-v2`)** | `app/llm/embedding_client.py`, `config.py:102-117` | 384-dim local code/text embeddings | Replaceable (any embedding model matching dim) |
| **Stdlib `ast`** | `app/indexer.py:659-737`, `app/tools/repository_scanner.py` | Python symbol, import, decorator, and call-site extraction | Essential for Python; needs Tree-sitter for other languages |
| **Pydantic v2** | `config.py`, `app/analysis/models.py`, `app/tools/repository_scanner.py` | Config validation and structured agent output schemas | Essential |
| **`http.server.ThreadingHTTPServer`** | `app/main.py:768`, `app/api/routes.py:25` | Multi-threaded REST + SSE API and static SPA server | Replaceable (e.g., FastAPI/Uvicorn) |
| **`httpx` & `groq` & `ollama`** | `app/llm/ollama_client.py`, `app/llm/providers/*` | HTTP/SDK clients for Ollama and GroqCloud | Replaceable behind `LLMProvider` |
| **LangSmith SDK** | `app/langsmith_config.py`, `app/rag/tracing.py` | Opt-in RAG stage tracing (disabled by default) | Replaceable / optional |
| **Vanilla HTML/CSS/JS + Mermaid CDN** | `frontend/*` | 10-page report explorer, RAG Q&A, chat UI, diagram rendering | Replaceable |
| **Stdlib `unittest` + `evaluation/`** | `tests/`, `evaluation/` | 422 unit/integration tests + retrieval/chunking/streaming benchmarks | Essential |

---

## 4. Strongest Technical Advantages (Implemented vs. Partial/Planned)

### Genuine Implemented Advantages
1. **True Model-Free Core:** Indexing, FTS5 BM25 search, Python AST symbol/import/call extraction, file inspection, and the 6-agent static-AST synthesis fallback all work with **zero LLM, zero API keys, and zero network** (`app/indexer.py`, `app/agents/base.py:53-112`).
2. **Deterministic Citation Validation & Abstention:** Unlike typical RAG apps that trust LLM-generated citations, `app/rag/citation_validator.py` deterministically verifies `[S<n>]` syntax, evidence membership, repo-ID isolation, path safety, and line-range validity, and `RAGPipeline` abstains if zero citations validate.
3. **Provenance-Aware Symbol References:** `symbol_references` (`app/storage.py:121-136`) explicitly tracks `resolution_status` and `evidence_type` rather than fabricating whole-program call graphs.
4. **Defense-in-Depth Filesystem Security:** `SafeFilesystem` (`app/tools/filesys.py`) enforces root containment, secret/binary filtering, and byte-size caps before any file is read or indexed.
5. **Existing Provider-Agnostic `LLMGateway` + Durable Quota Manager:** `app/llm/models.py` (`LLMProvider` Protocol), `app/llm/gateway.py`, and `app/llm/quota_manager.py` already provide pre-call token reservation, per-minute/daily rate limits, concurrency caps, and reconciled usage logging.
6. **Reproducible Evaluation Harness:** `evaluation/` contains a 35-query gold-standard dataset (`evaluation/datasets/gold_standard.json`), retrieval ablation (`retrieval_ablation.py`), chunking comparison (`chunking_eval.py`), and streaming benchmarks.

### Partial or Unverified Advantages (Do Not Overclaim)
- **Multi-Language AST Support:** Only Python (`.py`) is AST-parsed (`app/indexer.py:594`); JS/TS/Go/Rust/Java are only chunked as plain text.
- **AST-Aware Chunking:** Chunking is **fixed 60-line non-overlapping blocks** (`app/indexer.py:881-890`), not AST-boundary chunking.
- **Hybrid RRF Superiority:** On the 35-query gold standard, Hybrid RRF (`k=60`) actually **underperforms dense-only on Recall@1** (`0.6238` vs `0.7381`).
- **End-to-End Answer Faithfulness:** Groundedness/faithfulness metrics with a real LLM remain unmeasured in the latest evaluation report.

---

## 5. Existing Capabilities & Verified Metrics

### 5.1 Test Suite Status (Measured Directly in This Session)
Command: `HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python -m unittest discover -s tests -q` (and `-s evaluation/tests`):
- **`tests/`:** **361 tests run in 5.364s → 350 passed, 10 errors, 1 expected failure.**
  - All 10 errors are in `tests/test_cli_ask.py` and `tests/test_cli_stream.py` caused by a single bug: `NameError: name 'SherlockRequestHandler' is not defined` at `app/main.py:457` (`cmd_ask`).
- **`evaluation/tests/`:** **61 tests run in 0.170s → 61 passed (0 errors, 0 failures).**

### 5.2 Retrieval & Chunking Metrics (From `reports/SHERLOCK_RAG_EVALUATION_REPORT.md` & `evaluation/benchmark/results/retrieval_ablation_20261030_190731.md`)
Measured on the 35-query synthetic gold-standard dataset (`evaluation/datasets/gold_standard.json`, 4 fixture repos, `limit=10`):

| Metric | BM25-only (FTS5) | Dense-only (`sqlite-vec`) | Hybrid (RRF `k=60`) | Type & Source |
|---|---|---|---|---|
| **Recall@1** | `0.5810` | **`0.7381`** | `0.6238` | Retrieval benchmark (`retrieval_ablation_20261030_190731.md`) |
| **Recall@5** | `0.8857` | **`0.9143`** | **`0.9143`** | Retrieval benchmark |
| **Recall@10** | `0.8857` | **`0.9143`** | **`0.9143`** | Retrieval benchmark |
| **Precision@1** | `0.7143` | **`0.8857`** | `0.7714` | Retrieval benchmark |
| **MRR** | `0.8000` | **`0.9000`** | `0.8429` | Retrieval benchmark |
| **nDCG@5** | `0.8224` | **`0.8988`** | `0.8606` | Retrieval benchmark |
| **Latency P50** | **`4.68 ms`** | `7.57 ms` | `7.74 ms` | Retrieval benchmark (`time.perf_counter()`) |
| **Latency P95** | **`5.06 ms`** | `8.00 ms` | `9.22 ms` | Retrieval benchmark |

- **Chunking Comparison (`reports/SHERLOCK_RAG_EVALUATION_REPORT.md:162-177`):** Production 60-line fixed (`recall@1=0.5810`, 13 chunks) vs Fixed-Token ~300 (`recall@1=0.5810`, 13 chunks) vs Recursive (`recall@1=0.6095`, 62 chunks — 4.8x more chunks for +4.9% recall@1).

### 5.3 Latency Benchmarks (From `results/baseline_benchmark.json` & `results/streaming_benchmark.json`)
Measured on 5 queries × 5 repetitions = 25 runs using real local Ollama inference:
- **Baseline (non-streaming):** Overall Total P50 = `2,295.16 ms` (P95 = `6,183.29 ms`), TTFT P50 = `2,294.61 ms` (P95 = `6,182.94 ms`), Retrieval P50 = `29.43 ms`, Generation P50 = `2,231.75 ms`.
- **Streaming:** Overall TTFT P50 = `91.89 ms` (P95 = `384.65 ms`, -96.0% vs baseline), Overall Total P50 = `1,650.34 ms` (P95 = `4,157.97 ms`), TTFP P50 = `10.72 ms`.

### 5.4 What Remains Unmeasured
- **Real-LLM Faithfulness, Groundedness, Answer Correctness, and Hallucination Rate** (blocked in `SHERLOCK_RAG_EVALUATION_REPORT.md`; `langsmith_eval_latest.md` ran with `LLM used: False`, yielding 100% abstention across 8 examples).
- **Large-Repository Scaling, Indexing Speed, Memory Consumption, and 6-Agent Execution Time** on real-world repositories (100+–2,500 files).
- **Failure Rates & Concurrency Under Load** for `ThreadingHTTPServer` + SQLite + LLM providers.

---

## 6. AI Capabilities vs. Deterministic Engineering Map

| Operation | Location | Requires LLM? | Uses Embeddings? | Deterministic? | Provider / Fallback |
|---|---|---|---|---|---|
| File scanning, secret/binary filtering | `app/tools/filesys.py`, `app/indexer.py` | No | No | Yes | N/A |
| Python AST symbol/import/call extraction | `app/indexer.py:659-737` | No | No | Yes | N/A |
| FTS5 BM25 lexical search | `app/storage.py:452-478` | No | No | Yes | N/A |
| Vector embedding & similarity search | `app/llm/embedding_client.py`, `app/storage.py:601-652` | No | Yes (`all-MiniLM-L6-v2`) | Yes | Local CPU/MPS/CUDA; skipped if unavailable |
| Hybrid RRF fusion | `app/storage.py:672-793` | No | Optional | Yes | Falls back to lexical-only if no embeddings |
| Context packing & token budgeting | `app/rag/context_builder.py` | No | No | Yes | N/A |
| Citation validation & abstention | `app/rag/citation_validator.py` | No | No | Yes | N/A |
| RAG Q&A answer synthesis | `app/rag/pipeline.py:829-880` | **Yes** | Via retrieval | No | `LLMGateway` (Groq/Ollama) → `OllamaClient`; abstains on failure |
| 6-Agent architectural analysis | `app/agents/*` (`base.py:53-112`) | **Optional** | No | Fallback is deterministic | `LLMGateway` → `OllamaClient` → **Static AST synthesis fallback** |

---

## 7. Weaknesses, Limitations & Technical Debt (Prioritized)

### Critical / High Severity
1. **Broken CLI `ask` Command (`app/main.py:457`):** `cmd_ask` references `SherlockRequestHandler` without importing it, causing `NameError` and **10 failing unit tests** in `test_cli_ask.py` and `test_cli_stream.py`. Even if imported, `SherlockRequestHandler.gateway` is `None` in CLI mode, so CLI `ask` cannot use `LLMGateway`.
2. **Gateway Streaming Bugs (`app/llm/gateway.py:189-190, 198-200, 298`):**
   - `_stream_with_reconcile()` uses `start_wall` on line 298, but `start_wall` is never passed as a parameter (`NameError` at end of stream).
   - When quota is exceeded during `generate_stream()`, `_generate_with_quota()` returns a `GenerationResult` instead of an `AsyncGenerator`, causing a `TypeError` in `async for chunk in agen:`.
3. **Two Disconnected Indexing Subsystems:** `RepositoryIndexer` (`app/indexer.py`, SQLite + FTS5 + `sqlite-vec`) and `RepositoryScanner` (`app/tools/repository_scanner.py`, in-memory `RepositoryIndex`) duplicate scanning and Python AST parsing. The 6 agents cannot leverage `IndexStore` or hybrid search, and `RAGPipeline` cannot leverage the 6-agent architectural artifacts.
4. **Quota & Provider Accounting Gaps (`app/llm/gateway.py:165, 352`, `config.py:106`):**
   - `_reconcile_and_record` hardcodes `actual_input = estimated_input` instead of using `result.usage.provider_input`.
   - `_provider_for_model` assumes any model string containing `"/"` belongs to `"groq"`, which will misroute OpenRouter model IDs (e.g., `anthropic/claude-3.5-sonnet`).
   - `GroqProvider` is initialized with `max_retries=0` and has no automatic fallback to Ollama on rate limit or outage.

### Medium Severity
5. **Suboptimal Chunking & RRF Dilution:** Fixed 60-line non-overlapping chunks (`app/indexer.py:881-890`) split functions/classes mid-body. Meanwhile, RRF `k=60` degrades Recall@1 vs dense-only (`0.6238` vs `0.7381`).
6. **Dropped Call-Site Resolution Status (`app/indexer.py:644, 690-737`):** `_extract_call_references` computes `"unresolved"`, `"ambiguous"`, and `"dynamic"`, but drops the field from its return tuple and hardcodes `"unresolved"` when inserting into `symbol_references`.
7. **Python-Only AST & Unverified `requirements.txt`:** Non-Python languages have no symbol/import extraction. `requirements.txt` omits `sentence-transformers`, `sqlite-vec`, `numpy`, and `tiktoken` even though `.venv` and the codebase use them.
8. **Frontend & CORS Gaps:** `frontend/index.html` loads Google Fonts and Mermaid.js from external CDNs (`securityLevel: 'loose'`) and defaults the path input to `/Users/alisha/Desktop/Sherlock`. `app/api/routes.py` returns `Access-Control-Allow-Origin: *` on `OPTIONS` vs `null` on JSON responses.
9. **Dead/Duplicate Code & Misleading Comments:** Unreachable duplicate error block in `app/indexer.py:184-187`; `app/storage.py:460-461` comment says `AND across terms` while code executes `OR`; `app/rag/pipeline.py:270, 675` logs `self.ollama_client.model` even when `self.gateway` handled generation.
