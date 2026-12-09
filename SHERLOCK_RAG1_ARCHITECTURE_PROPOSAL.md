# Sherlock RAG-1: Code Intelligence Architecture & Foundation Proposal

> **Scope:** Architectural audit and design specification for evolving Sherlock from fixed-window hybrid RAG into a code-aware, relationship-grounded retrieval engine. **No production files, schemas, or APIs were modified.**
> **Baseline:** `main` @ `81fa7c8` (RAG-0 baseline report: `reports/SHERLOCK_RAG0_BASELINE_REPORT.md`).

---

## A. Current-State Assessment (Verified from Source)

### What Exists and Works Today
- **Storage & Search (`app/storage.py`):** SQLite WAL database (`index/sherlock.db`) with `repositories`, `files`, `chunks`, `chunk_fts` (FTS5 `unicode61` BM25), `chunk_embeddings` (`sqlite-vec` `vec0` `float[384]`), `definitions`, `imports`, `symbol_references`, `index_log`, `chat_sessions`, and `chat_messages`.
- **Indexer (`app/indexer.py`):** Deterministic Python `ast` extraction of top-level functions, async functions, classes, methods (`ClassName.method`), imports, and call sites, plus 60-line fixed-window chunking (`_chunk_lines`).
- **Retrieval & Grounding (`app/rag/pipeline.py`, `context_builder.py`, `citation_validator.py`):** Hybrid RRF (`k=60`) over BM25 + cosine similarity, 4,000-token context packing (`S1..Sn`), OpenRouter generation via `LLMGateway`, and deterministic `[S<n>]` citation validation with abstention.

### What Is Incomplete or Missing
1. **Symbol & Relationship Tables Are Unused by RAG:** `RAGPipeline._retrieve()` (`app/rag/pipeline.py:778-805`) only queries `chunks` (`hybrid_search`, `semantic_search`, `search_chunks`). It **never queries `definitions`, `imports`, or `symbol_references`**.
2. **Unstable Symbol Identity & Missing Ownership:** `definitions` (`app/storage.py:91-100`) uses an `AUTOINCREMENT` integer `id` that changes on every re-index because `_index_file()` (`app/indexer.py:560-561`) deletes and re-inserts `file_id`. It lacks `end_line`, module-qualified names, `parent_symbol`, and chunk linkage.
3. **Import Alias & Symbol Loss:** `_extract_python_symbols()` (`app/indexer.py:681-686`) records only `module` for `from X import Y as Z`, discarding imported symbol names (`Y`) and aliases (`Z`).
4. **Call-Site Provenance Gaps:** `_extract_call_references()` (`app/indexer.py:644, 690-737`) computes `"unresolved"`/`"ambiguous"`/`"dynamic"` but drops `resolution_status` from its return tuple and hardcodes `"unresolved"`. `symbol_references` also lacks `source_symbol_id` (which function made the call) and omits `column` from `UNIQUE(repo_id, file_id, symbol_name, line)`.
5. **Fixed 60-Line Chunking:** Splits classes/methods mid-body (`UserService`, `BillingService` in RAG-0) with no `symbol_id` or `parent_symbol` metadata.
6. **100% Negative-Query False-Positive Rate in Hybrid:** `search_chunks()` (`app/storage.py:461`) expands queries with `"term*" OR ...` (matching stopwords like `"where"`, `"is"`), while `search_chunk_embeddings()` (`app/storage.py:601-652`) has no minimum similarity floor.
7. **Unconditional Re-Indexing & Timing Bug:** `_index_file()` re-chunks and `embed_chunks()` re-embeds unchanged files; `IndexResult.duration_seconds` (`app/indexer.py:212`) passes raw `time.monotonic()` instead of elapsed time.

---

## B. Prioritized Architecture Gap Analysis

| Priority | Gap | Evidence (File & Symbol) | Impact on RAG-0 |
|---|---|---|---|
| **P0 (Critical)** | Negative-query false positives (`1.0000` Hybrid FP) | `IndexStore.search_chunks` (`app/storage.py:461`), `search_chunk_embeddings` (`app/storage.py:601`) | Confidently retrieves irrelevant chunks for non-existent code (`RAG-050`–`RAG-056`) |
| **P0 (Critical)** | Retrieval ignores `definitions`, `imports`, `symbol_references` | `RAGPipeline._retrieve` (`app/rag/pipeline.py:778-805`) | Definition vs. caller/importer inversion (`RAG-001`, `RAG-022`, `RAG-033`) |
| **P1 (High)** | Fixed 60-line chunking without symbol ownership | `_chunk_lines` (`app/indexer.py:881-890`), `chunks` schema (`app/storage.py:72-80`) | Splits `UserService`/`BillingService` (`RAG-015`, `RAG-037`) |
| **P1 (High)** | Unstable symbol IDs, lost import aliases, missing caller scope | `definitions`/`imports`/`symbol_references` (`app/storage.py:91-136`), `_extract_python_symbols` (`app/indexer.py:659-737`) | Cannot build reliable `CALLS`/`IMPORTS`/`INHERITS` graph edges |
| **P2 (Medium)** | Unconditional re-indexing/re-embedding + `duration_seconds` bug | `_index_file` (`app/indexer.py:557`), `embed_chunks` (`app/indexer.py:260`), `_finalize` (`app/indexer.py:212`) | Wasted CPU/embedding time on unchanged repos; wrong timing telemetry |

---

## C. Architecture Diagrams (Current vs. Proposed)

### Current Architecture (Verified)
```mermaid
flowchart LR
    Code["Source Files"] -->|_chunk_lines: fixed 60L| Chunks[("chunks + chunk_fts + chunk_embeddings")]
    Code -->|ast.parse| Meta[("definitions / imports / symbol_references<br/>(UNUSED by RAGPipeline)")]
    Query["User Query"] --> Pipe["RAGPipeline._retrieve"]
    Pipe -->|OR-expanded BM25| Chunks
    Pipe -->|Unbounded k-NN| Chunks
    Chunks -->|RRF k=60| Pack["assemble_context (4000 tok)"] --> LLM["OpenRouter"] --> Val["citation_validator"]
```

### Proposed RAG-1 Code-Aware Architecture
```mermaid
flowchart TB
    Code["Changed Source Files<br/>(content_hash diff)"] -->|AST Structural Chunker| Syms[("symbols<br/>(stable_id, qualified_name, parent)")]
    Code -->|AST Structural Chunker| Chunks[("chunks + chunk_fts + chunk_embeddings<br/>(linked via symbol_id)")]
    Code -->|AST Relationship Extractor| Edges[("code_relationships<br/>(DEFINES, CONTAINS, CALLS, IMPORTS, INHERITS)")]

    Query["User Query"] --> Router["Deterministic Intent & Entity Router<br/>(Semantic fallback)"]
    Router -->|Ch 1: Exact/Qualified Symbol| Syms
    Router -->|Ch 2: Graph Traversal 1..2 hops| Edges
    Router -->|Ch 3: Filtered BM25 + Symbol Boost| Chunks
    Router -->|Ch 4: Vector k-NN + Floor| Chunks

    Syms & Edges & Chunks --> Ranker["Evidence-Aware Ranker<br/>(Level 1..4 Evidence + Intent Weights)"]
    Ranker --> Conf["Confidence & Abstention Gate<br/>(Score + Coverage + Resolution Check)"]
    Conf -->|Insufficient| Abstain["Abstain / Clarify"]
    Conf -->|Sufficient| Pack["Context Assembly (S1..Sn)"] --> LLM["OpenRouter"] --> Val["citation_validator"]
```

---

## D. Proposed Data Model (SQLite Extensions — No Neo4j Required)

**Decision:** Keep **SQLite** as the sole database (`Not currently justified`: Neo4j/external graph DB adds operational complexity without benefit for repository-scale graphs of 1k–100k edges where SQLite indexed adjacency queries execute in <1 ms). Preserve all existing tables (`repositories`, `files`, `chunks`, `chunk_fts`, `chunk_embeddings`, `definitions`, `imports`, `symbol_references`) for backward compatibility, and add/extend:

```mermaid
erDiagram
    files ||--o{ symbols : defines
    files ||--o{ chunks : contains
    symbols ||--o{ chunks : owns
    symbols ||--o{ code_relationships : source
    symbols ||--o{ code_relationships : target

    symbols {
        TEXT symbol_id PK "sha256(repo_id:path:qualified_name:kind)[:24]"
        TEXT repo_id
        TEXT file_id FK
        TEXT name
        TEXT qualified_name "e.g. services.payment_service.PaymentService.process_payment"
        TEXT kind "module|class|function|async_function|method|constant"
        TEXT parent_symbol_id "nullable FK to owning class/function"
        TEXT module_name
        INTEGER start_line
        INTEGER end_line
        TEXT signature
        TEXT language
        TEXT provenance "ast_definition"
    }

    chunks {
        INTEGER id PK
        TEXT repo_id
        TEXT file_id FK
        TEXT symbol_id FK "nullable owning symbol"
        TEXT parent_symbol "nullable ClassName"
        TEXT content_hash "for incremental embedding skip"
        INTEGER start_line
        INTEGER end_line
        TEXT chunk_type "module|class_header|function|method|window"
    }

    code_relationships {
        INTEGER id PK
        TEXT repo_id
        TEXT source_symbol_id FK "nullable for module-level"
        TEXT target_symbol_id "nullable if unresolved"
        TEXT target_name "raw symbol/module string"
        TEXT relationship_type "DEFINES|CONTAINS|CALLS|IMPORTS|INHERITS|REFERENCES|DEPENDS_ON"
        TEXT file_id FK
        INTEGER line
        TEXT resolution_status "resolved|ambiguous|unresolved|dynamic"
        TEXT extraction_method "ast_import|ast_call|ast_base|di_inferred"
        REAL confidence "0.0..1.0"
        INTEGER is_direct "1=observed, 0=inferred"
    }
```

---

## E. Symbol Intelligence & Ownership Architecture

### Canonical Symbol Representation & Identity
- **Stable Symbol ID:** `sha256(f"{repo_id}:{rel_path}:{qualified_name}:{kind}")[:24]`. Stable across incremental re-indexes as long as the symbol's file, qualified path, and kind remain unchanged.
- **Disambiguating `PaymentService.process_payment()` vs. `PaymentController.create_payment()`:**
  1. **Module-Qualified Name:** `services.payment_service.PaymentService.process_payment` vs. `controllers.payment_controller.PaymentController.create_payment`.
  2. **Parent Ownership:** `parent_symbol_id` links `process_payment` → `PaymentService` and `create_payment` → `PaymentController`.
  3. **Chunk-to-Symbol Linkage:** Each method chunk stores `symbol_id` and `parent_symbol`, so retrieval knows *which* class owns the chunk rather than relying on raw token overlap.
- **Edge Cases:**
  - *Nested functions/classes:* Walk AST recursively with a `scope_stack` (`["OuterClass", "outer_fn", "inner_fn"]`) to produce `OuterClass.outer_fn.inner_fn`.
  - *Decorators:* Capture decorator names in `signature` / metadata and include decorator lines in `start_line` so chunk boundaries include `@app.post(...)` / `@property`.
  - *Overloaded/duplicate definitions (e.g., `@overload` or conditional `if/else` defs):* Append `:L{start_line}` disambiguator if `(qualified_name, kind)` already exists in the same file.

---

## F. Relationship Intelligence Architecture

### Extraction & Resolution Rules (Static AST Only)
1. **Local calls (`foo()`):** Resolve against `symbols` in the current `file_id` (`resolution_status="resolved"`, `confidence=0.95`, `is_direct=1`).
2. **Imported calls (`PG()` / `create_user()`):** Requires storing `(module, imported_name, alias)` in `imports`. Map `alias`/`imported_name` → target `file_id` → target `symbol_id` (`resolved`, `confidence=0.90`). Unresolved third-party/stdlib imports remain `unresolved` with `target_symbol_id=NULL`.
3. **`self.method()` / `cls.method()`:** Inside a class scope, resolve `self.X` / `cls.X` against methods owned by the enclosing `parent_symbol_id` (`resolved`, `confidence=0.90`), or against `INHERITS` base classes (`inferred`, `is_direct=0`, `confidence=0.75`).
4. **Arbitrary `obj.method()` & Dependency Injection:** When `obj` type is not statically known (or injected via constructor parameter), mark `resolution_status="ambiguous"`, `is_direct=0`, `confidence=0.40`, matching candidate symbols by method name **without asserting runtime certainty**.
5. **Dynamic dispatch (`getattr()`, `func_map[k]()`)**: Record `resolution_status="dynamic"`, `target_symbol_id=NULL`, `confidence=0.10`. Never fabricate edges.

### Example Records
```json
{
  "symbol_id": "a91f3c20b812...",
  "qualified_name": "services.billing_service.BillingService.process_payment",
  "kind": "method",
  "parent_symbol": "BillingService",
  "file_path": "services/billing_service.py",
  "start_line": 60,
  "end_line": 69,
  "signature": "process_payment(self, account_id, invoice_id, amount_cents, card_last4) -> ChargeReceipt"
}
```
```json
{
  "source_symbol": "routes.billing_routes.post_charge_route",
  "target_symbol": "services.billing_service.BillingService.process_payment",
  "relationship_type": "CALLS",
  "file_path": "routes/billing_routes.py",
  "line": 9,
  "resolution_status": "ambiguous",
  "extraction_method": "ast_call",
  "confidence": 0.45,
  "is_direct": 0
}
```

---

## G. Structural Chunking Architecture

Replace blind 60-line splitting for Python files with **AST-aware hierarchical chunking** (retaining 60-line windows as fallback for non-Python or syntax-error files):

| Chunk Type | Scope | Target Size | Context Preserved |
|---|---|---|---|
| `module` | Module docstring, constants, top-level imports | <= 80 lines | Module-level config & dependencies |
| `class_header` | Class signature, bases, docstring, `__init__` | <= 60 lines | Class identity without duplicating all methods |
| `function` / `method` | Complete function/method (including decorators) | <= 100 lines | Header comment `# class ClassName` prepended for embedding/BM25 |
| `window` | Fallback for oversized functions (>100 lines) or non-Python | 60 lines, 10-line overlap | Inherits `symbol_id` & `parent_symbol` of enclosing function |

---

## H. Code-Aware Multi-Channel Retrieval & Evidence-Aware Ranking

### Deterministic Query Routing (Zero-LLM Fast Path + Semantic Fallback)

```mermaid
sequenceDiagram
    participant Q as Query Router
    participant S as symbols (SQLite)
    participant G as code_relationships
    participant F as FTS5 BM25
    participant V as sqlite-vec

    Q->>Q: Classify intent (definition / callers / dependencies / flow / semantic)
    alt Definition Intent ("Where is process_payment implemented?")
        Q->>S: Exact/qualified symbol lookup
        S-->>Q: Level 1 Direct Definition chunks
    else Callers Intent ("Which functions call process_payment?")
        Q->>S: Resolve target symbol_id
        Q->>G: Traverse incoming CALLS (depth 1..2, max 30)
        G-->>Q: Enclosing caller chunks (Level 2)
    else Dependency Intent ("What does PaymentService depend on?")
        Q->>S: Resolve PaymentService
        Q->>G: Traverse outgoing IMPORTS / DEPENDS_ON
    end
    Q->>F: Stopword-filtered AND-first / OR-fallback BM25
    Q->>V: Cosine k-NN with minimum similarity floor
    Q->>Q: Evidence-aware scoring + dedup + context assembly
```

### Example Query-Routing Outputs
- **Query A (`Where is process_payment implemented?`):** `intent="definition"`, `target_symbol="process_payment"`, `channels=["symbol_exact", "bm25", "vector"]`, `boost={"definitions": 3.0, "callers": 0.5}`.
- **Query B (`Which functions call process_payment?`):** `intent="callers"`, `target_symbol="process_payment"`, `channels=["graph_incoming_calls", "symbol_ref"]`, `max_hops=2`.
- **Query C (`What does PaymentService depend on?`):** `intent="dependencies"`, `target_symbol="PaymentService"`, `channels=["graph_outgoing_imports", "symbol_exact"]`.
- **Query D (`How does a payment request flow through the application?`):** `intent="execution_flow"`, `channels=["entry_point_search", "graph_bfs_calls", "vector"]`, `max_hops=3, max_nodes=15`.

### Evidence Classification & Ranking Model
- **Level 1 (Direct):** Exact symbol definition (`definitions`/`symbols` match), direct source implementation.
- **Level 2 (Structural):** Symbol ownership (`CONTAINS`), verified `CALLS` / `INHERITS` / `IMPORTS` edges.
- **Level 3 (Contextual):** Related modules, tests, strong semantic similarity.
- **Level 4 (Weak):** Generic keyword matches, weak cosine similarity, unresolved references.
- **Ranking Architecture:** Replace pure RRF (`k=60`) with **intent-weighted linear/reciprocal fusion** (`score = w_intent * evidence_level_score + w_lex * norm_bm25 + w_sem * cosine_sim`), calibrated on the evaluation dataset rather than arbitrary hardcoded weights.

---

## I. Confidence & Abstention Architecture

To eliminate RAG-0's 100% hybrid negative false-positive rate:
1. **Fix BM25 Query Builder:** Strip English stopwords (`where`, `is`, `the`, `how`, `find`, `implemented`, `defined`) and require `AND` across ≥2 content terms first, falling back to `OR` only if `AND` returns 0 hits and query has >1 technical token.
2. **Multi-Signal Confidence Gate** (never a single cosine threshold alone):
   - Combines: (a) max normalized lexical/symbol match, (b) top cosine similarity vs. calibrated floor, (c) score gap between top-1 and background, and (d) symbol/relationship resolution status.
   - Outputs 5 explicit states: `STRONG_EVIDENCE`, `PARTIAL_EVIDENCE`, `RELATED_INSUFFICIENT`, `NO_MEANINGFUL_EVIDENCE` (triggers abstention), and `AMBIGUOUS_UNRESOLVED` (surfaces uncertainty explicitly).

---

## J. Incremental Indexing & Consistency Architecture

1. **Content-Hash Change Detection:** Compare `file_hash = sha256(content)` against `files.content_hash`. If unchanged, **skip** re-chunking, AST re-parsing, and re-embedding.
2. **Chunk-Level Embedding Reuse:** Store `chunks.content_hash`; only call `EmbeddingClient.embed_texts()` for new/modified chunks.
3. **Rename & Delete Handling:** Detect deleted paths via `on_disk` diff; detect renames when a deleted file's `content_hash` matches a newly added file (preserving embeddings if desired, updating `file_id` references).
4. **Atomic Transactions & Recovery:** Wrap per-file updates (`delete old chunks/symbols/edges` → `upsert file/chunks/symbols/edges`) in a single SQLite `BEGIN IMMEDIATE ... COMMIT` transaction (no partial file states if interrupted).
5. **Fix `IndexResult.duration_seconds`:** Change `self._finalize(result, start)` (`app/indexer.py:212`) to pass `time.monotonic() - start`.

---

## K. Expanded Evaluation Strategy & Phased Implementation Roadmap

### Expanded Evaluation Categories & Ablations
Keep `evaluation/rag/dataset.jsonl` (56 queries) immutable as the RAG-0 regression anchor, and add a RAG-1 benchmark suite covering `symbol_ownership`, `call_relationship`, `dependency_traversal`, `definition_vs_reference`, `inheritance`, `evidence_confidence`, `abstention`, and `cross_file_reasoning`—measuring `Recall@K`, `MRR`, `NDCG`, **definition-vs-caller accuracy**, **relationship precision/recall**, **abstention precision/recall**, **warm/cold latency**, and **incremental indexing speedup**. Run step-by-step ablations (`BM25` → `Vector` → `Hybrid RRF` → `+Stopword/Floor` → `+Structural Chunking` → `+Symbol/Relationship Channels` → `+Evidence-Aware Ranking`).

### Phased Roadmap & Priority Classification

| Milestone | Scope | Classification | Acceptance Criteria |
|---|---|---|---|
| **RAG-1A** | Fix BM25 stopword/`AND` query, vector similarity floor, `IndexResult.duration_seconds`, and incremental `content_hash` indexing | **Essential** | Negative FP rate drops from `1.00` to `<= 0.15`; unchanged files skipped in <5 ms |
| **RAG-1B** | Canonical `symbols` table, import alias extraction, `code_relationships` edges (`DEFINES`, `CONTAINS`, `CALLS`, `IMPORTS`, `INHERITS`), fix dropped `resolution_status` | **Essential** | `PaymentService.process_payment` vs `PaymentController.create_payment` disambiguated; caller/importer queries resolve via graph |
| **RAG-1C** | AST-aware structural chunking (`module`, `class_header`, `function`, `method`, fallback `window`) linked to `symbol_id` | **Important** | Zero mid-method splits on `UserService` / `BillingService`; `RAG-015`/`RAG-037` Recall@1 improves |
| **RAG-1D** | Deterministic intent router + multi-channel retrieval + calibrated evidence-aware ranker + 5-state confidence/abstention gate | **Important** | Measurable lift over RAG-0 (`Recall@1 > 0.80`, `MRR > 0.90`, `Neg FP <= 0.10`) without regressions |
| **RAG-1E** | Optional cross-encoder reranker / LLM query rewriting | **Not currently justified** | Defer until RAG-1D ablation proves deterministic + AST channels are insufficient |

### Risks & Migration Considerations
- **Schema Migration:** Additive `CREATE TABLE IF NOT EXISTS` + `ALTER TABLE chunks ADD COLUMN ...` with `schema_version = 2`; existing `sherlock.db` files trigger a one-time re-index to populate `symbols` and `code_relationships`.
- **Non-Python Repositories:** AST symbol/relationship extraction is Python-only today; non-Python files must gracefully fall back to `window` chunks + FTS5/vector search.
