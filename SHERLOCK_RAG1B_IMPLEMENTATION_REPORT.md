# Sherlock RAG-1B Implementation Report
## Canonical Symbol Identity & Code Relationship Intelligence

---

## 1. Current vs. New Schema

RAG-1B preserves all existing RAG-0 / RAG-1A tables (`definitions`, `imports`, `symbol_references`, `chunks`, `chunk_fts`, `chunk_embeddings`, `files`, `repositories`, `index_log`) and adds canonical symbol and relationship intelligence in [app/storage.py](file:///Users/alisha/Desktop/Sherlock/app/storage.py).

| Table | Before (RAG-1A) | After (RAG-1B) |
|---|---|---|
| `definitions` | `AUTOINCREMENT` integer `id`, `name`, `kind`, `line`, `signature` | Preserved intact for backward compatibility |
| `imports` | `module`, `line`, `kind` | Extended via idempotent `ALTER TABLE` (`_ensure_column`) with `imported_name`, `alias`, `is_relative`, `relative_level`, `resolved_file_id`, `resolution_status` |
| `symbols` (new) | *Did not exist* | Deterministic `symbol_id` (PK), `repo_id`, `file_id` (FK cascade), `name`, `qualified_name`, `kind`, `parent_symbol_id`, `owning_module`, `file_path`, `start_line`, `end_line`, `col_offset`, `signature`, `decorators`, `language`, `provenance` |
| `code_relationships` (new) | *Did not exist* | `id`, `repo_id`, `source_file_id` (FK cascade), `source_symbol_id` (FK cascade), `target_symbol_id` (nullable FK `ON DELETE SET NULL`), `target_name`, `relationship_type`, `source_file`, `line`, `col_offset`, `resolution_status`, `extraction_method`, `confidence`, `is_direct`, `UNIQUE(repo_id, source_symbol_id, target_name, relationship_type, line, col_offset)` |

```mermaid
erDiagram
    files ||--o{ symbols : "contains (ON DELETE CASCADE)"
    symbols ||--o{ symbols : "parent_symbol_id"
    files ||--o{ imports : "declares (ON DELETE CASCADE)"
    symbols ||--o{ code_relationships : "source_symbol_id (CASCADE)"
    symbols ||--o{ code_relationships : "target_symbol_id (SET NULL)"
```

---

## 2. Canonical Symbol Identity Strategy

Implemented in `compute_symbol_id()` and `module_name_for_path()` in [app/symbol_intel.py](file:///Users/alisha/Desktop/Sherlock/app/symbol_intel.py):

- **Deterministic hash:** `symbol_id = sha256(f"{repo_id}|{qualified_name}|{kind}|{occurrence_index}")[:24]`.
- **Line-number independence:** Adding comments or shifting line numbers elsewhere in a file preserves the exact `symbol_id`.
- **No `AUTOINCREMENT` dependence:** Identities are reproducible across clean re-indexes.
- **Disambiguation:**
  - Same-named symbols in different modules get distinct `owning_module` prefixes (e.g., `services.payment.PaymentService.process_payment` vs. `controllers.payment.PaymentController.process_payment`).
  - Overloaded/duplicate definitions in the same scope (e.g. `@overload`) are disambiguated deterministically via `occurrence_index` (`0, 1, ...`).
  - File or symbol renames produce new `qualified_name` / `symbol_id` values and clean up stale records via `delete_file` cascade + `reset_cross_file_resolutions`.

---

## 3. Ownership Representation

`_PythonIntelligenceVisitor` in [app/symbol_intel.py](file:///Users/alisha/Desktop/Sherlock/app/symbol_intel.py) maintains a lexical `_scope_stack`:
1. Every `.py` file receives a root `module` symbol (`parent_symbol_id = None`).
2. `ClassDef`, `FunctionDef`, and `AsyncFunctionDef` push onto `_scope_stack`, setting `parent_symbol_id` to the enclosing scope's `symbol_id` and `qualified_name` to `f"{parent.qualified_name}.{node.name}"`.
3. Methods inside a `ClassDef` are typed `method` / `async_method`; nested functions inside methods/functions are typed `function` / `async_function` with `parent_symbol_id` pointing to their enclosing function/method.
4. `decorators` (JSON list via `ast.unparse`) and full parameter/return `signature` strings are stored on every symbol.

---

## 4. Import Extraction Changes

- `ExtractedImport` captures `module`, `imported_name`, `alias`, `is_relative`, and `relative_level`.
- `IndexStore.add_import()` in [app/storage.py](file:///Users/alisha/Desktop/Sherlock/app/storage.py) preserves backward compatibility via optional keyword defaults while persisting all new columns.
- Examples handled:
  - `from services.payment import PaymentService as PS` -> `module="services.payment"`, `imported_name="PaymentService"`, `alias="PS"`, `is_relative=0`.
  - `import services.payment as payment_mod` -> `module="services.payment"`, `imported_name=None`, `alias="payment_mod"`.
  - `from .utils import helper` -> `module="utils"`, `imported_name="helper"`, `is_relative=1`, `relative_level=1`.
- Pass 2 (`resolve_repository_relationships`) resolves relative paths via `_resolve_relative_module()`, sets `resolved_file_id` and `resolution_status="resolved"` for internal modules, and leaves stdlib/third-party/missing imports as `resolution_status="unresolved"` with `resolved_file_id=None`.

---

## 5. Relationship Extraction Architecture

Two-pass extraction and resolution pipeline:

```mermaid
flowchart LR
    A[Changed/New .py File] --> B[Pass 1: _PythonIntelligenceVisitor]
    B --> C[Emit DEFINES / CONTAINS / INHERITS / IMPORTS / DEPENDS_ON / CALLS]
    C --> D[(SQLite symbols & code_relationships)]
    D --> E[Pass 2: resolve_repository_relationships]
    E --> F[Pass 2A: Local, Import-Alias, DI-Type, Qualified-Name Resolution]
    F --> G[Pass 2B: Inherited self.method / cls.method via Base Classes]
    G --> D
```

Supported relationship types in `code_relationships`:
- `DEFINES` (module -> top-level class/function)
- `CONTAINS` (class/function -> nested method/function/class)
- `INHERITS` (class -> base class)
- `IMPORTS` (enclosing scope -> imported module/symbol)
- `DEPENDS_ON` (type-annotated parameters, `AnnAssign`, and constructor `self.attr = param` DI)
- `CALLS` (direct calls, `self.method()` / `cls.method()`, `var.method()` via parameter/class-attribute type tracking, and dynamic dispatch `getattr`/`eval`/computed callables)

---

## 6. Resolution & Confidence Methodology

- **Exact AST containment (`DEFINES`, `CONTAINS`):** `resolution_status="resolved"`, `confidence=1.0`, `is_direct=1`, `extraction_method="python_ast"`.
- **Same-file / qualified-name / import-alias resolution:** `resolution_status="resolved"`, `confidence=0.95–1.0`, `extraction_method` in `{"python_ast", "import_resolution", "qualified_name"}`.
- **Inherited `self.method()` / `cls.method()` resolution (Pass 2B):** BFS over resolved `INHERITS` bases; `confidence=0.9`, `extraction_method="inheritance_resolution"`.
- **DI type annotations & constructor assignment (`DEPENDS_ON`):** `confidence=0.8–0.85`, `is_direct=0`, `extraction_method` in `{"type_annotation_di", "constructor_di"}`.
- **Dynamic dispatch (`getattr`, `eval`, subscript call):** `target_symbol_id=None`, `resolution_status="dynamic"`, `confidence=0.0`, `is_direct=0`, `extraction_method="dynamic_dispatch"`.
- **Unresolved external/ambiguous references:** `target_symbol_id=None`, `resolution_status="unresolved"`, `confidence=0.0`. Targets are never fabricated.

---

## 7. SQLite Traversal Implementation

All graph queries run directly against indexed SQLite tables in [app/storage.py](file:///Users/alisha/Desktop/Sherlock/app/storage.py) (no Neo4j or external graph DB):
- `get_parent_symbol(symbol_id)`
- `get_class_methods(repo_id, class_symbol_id)`
- `get_incoming_callers(repo_id, target_symbol_id)`
- `get_outgoing_calls(repo_id, source_symbol_id)`
- `get_importers_of_symbol(repo_id, symbol_name)`
- `get_inheritance_tree(repo_id, class_symbol_id)`
- `traverse_dependencies(repo_id, start_symbol_id, max_depth=3, relationship_types=...)` (bounded BFS with cycle detection via `visited` set)

---

## 8. Incremental Indexing Behavior

Integrated into `RepositoryIndexer` in [app/indexer.py](file:///Users/alisha/Desktop/Sherlock/app/indexer.py):
- **Unchanged files (`content_hash` match):** Skipped completely; no symbol/relationship re-extraction or Pass 2 re-resolution runs.
- **Changed files:** `reset_cross_file_resolutions(repo_id, [file_id])` resets incoming edges from other files before `delete_file(file_id)` cascades and re-extracts the file.
- **Deleted/renamed files:** `_remove_stale_files()` removes stale `files` rows (cascading `symbols` and outgoing `code_relationships`), then `reset_cross_file_resolutions()` clears `resolution_status` for any edges whose `target_symbol_id` became `NULL`, followed by Pass 2 re-resolution.
- **Mid-file failure:** Exception handler cleans up partial chunks and `file` row so `consistency_check()` reports `orphan_symbols=0` and `orphan_relationships=0`.

---

## 9. Database Migration Strategy

- `symbols` and `code_relationships` use `CREATE TABLE IF NOT EXISTS` with `CREATE INDEX IF NOT EXISTS` in `_SCHEMA`.
- Existing `imports` tables created prior to RAG-1B are migrated in-place by `_ensure_column()` inside `IndexStore._init_schema()` using `PRAGMA table_info(imports)` + `ALTER TABLE ... ADD COLUMN`.
- All existing RAG-0/RAG-1A tables and data remain intact.

---

## 10. Tests & Complete Results

- **Unit & integration suite (`tests/`):** `401` tests run, `400` passed, `1` expected failure (`OK (expected failures=1)`), including 4 comprehensive tests in [tests/test_symbol_intelligence.py](file:///Users/alisha/Desktop/Sherlock/tests/test_symbol_intelligence.py).
- **Evaluation suite (`evaluation/tests/`):** `65` tests run, `65` passed (`OK`), including [evaluation/tests/test_rag1b_structural.py](file:///Users/alisha/Desktop/Sherlock/evaluation/tests/test_rag1b_structural.py).
- **Production RAG retrieval (`RAGPipeline._retrieve`, `evaluation/rag/dataset.jsonl`):** Untouched; all existing RAG-0/RAG-1A evaluation tests pass without regression.

---

## 11. Structural Evaluation Metrics

Measured by [evaluation/rag/scripts/run_structural_eval.py](file:///Users/alisha/Desktop/Sherlock/evaluation/rag/scripts/run_structural_eval.py) on [evaluation/rag/structural_dataset.jsonl](file:///Users/alisha/Desktop/Sherlock/evaluation/rag/structural_dataset.jsonl) across 21 verified cases (3 per category) and 3 fixtures (`payment_billing`, `user_management`, `structural_patterns`):

| Metric | Measured Value |
|---|---|
| Total Cases / Passed | 21 / 21 (100.0%) |
| Mean Precision | 0.9231 |
| Mean Recall | 1.0000 |
| Categories Passing | `symbol_ownership` (3/3), `call_relationship` (3/3), `import_resolution` (3/3), `inheritance` (3/3), `symbol_resolution` (3/3), `dependency_traversal` (3/3), `unresolved_relationships` (3/3) |
| Duplicate Relationship Rate | 0.0 across all 3 fixtures |
| Incremental Unchanged Correctness | `True` across all 3 fixtures |

---

## 12. Performance Measurements

From `evaluation/rag/results/rag1b_structural_baseline.json`:

| Measurement | Value |
|---|---|
| Graph Query / Traversal Latency (mean) | `0.0558 ms` |
| Graph Query / Traversal Latency (P50) | `0.0498 ms` |
| Graph Query / Traversal Latency (P95) | `0.1065 ms` |
| `payment_billing` Cold Index / Warm Re-index | `8.25 ms` / `7.67 ms` (26 symbols, 74 relationships) |
| `user_management` Cold Index / Warm Re-index | `2.26 ms` / `2.32 ms` (36 symbols, 119 relationships) |
| `structural_patterns` Cold Index / Warm Re-index | `2.48 ms` / `1.66 ms` (11 symbols, 18 relationships) |

---

## 13. Known Limitations

1. **Python-only AST:** Non-Python files do not yet extract canonical symbols or `code_relationships`.
2. **Dynamic patterns:** `service = service or DefaultService()` (`ast.BoolOp` fallback) and `getattr`/reflection calls are conservatively left unresolved or tagged `dynamic` rather than guessed.
3. **Production retrieval not yet wired:** Per RAG-1B boundaries, `RAGPipeline._retrieve()` does not yet query `symbols` or `code_relationships` (planned for RAG-2+).

---

## 14. Files Modified & Created

- Modified: [app/storage.py](file:///Users/alisha/Desktop/Sherlock/app/storage.py), [app/indexer.py](file:///Users/alisha/Desktop/Sherlock/app/indexer.py)
- Created: [app/symbol_intel.py](file:///Users/alisha/Desktop/Sherlock/app/symbol_intel.py), [tests/test_symbol_intelligence.py](file:///Users/alisha/Desktop/Sherlock/tests/test_symbol_intelligence.py), [evaluation/rag/structural_dataset.jsonl](file:///Users/alisha/Desktop/Sherlock/evaluation/rag/structural_dataset.jsonl), [evaluation/rag/scripts/run_structural_eval.py](file:///Users/alisha/Desktop/Sherlock/evaluation/rag/scripts/run_structural_eval.py), [evaluation/tests/test_rag1b_structural.py](file:///Users/alisha/Desktop/Sherlock/evaluation/tests/test_rag1b_structural.py), `evaluation/rag/fixtures/structural_patterns/*`, [SHERLOCK_RAG1B_IMPLEMENTATION_REPORT.md](file:///Users/alisha/Desktop/Sherlock/SHERLOCK_RAG1B_IMPLEMENTATION_REPORT.md)

---

## 15. Local Commit Hashes

- `8ba705d` — `feat(storage): add canonical symbols, extended imports, code_relationships, and graph traversal`
- `7f32fd9` — `feat(code-intel): implement AST symbol, import-alias, and relationship extractor with two-pass resolution`
- `0cb529c` — `feat(indexer): integrate canonical symbols and relationship extraction with incremental indexing`
- `c4b3467` — `test(code-intel): add canonical symbol, relationship, traversal, and incremental tests`
- `d6fcd32` — `feat(code-intel): preserve class-level self attribute types across methods for DI resolution`
- `063a743` — `test(rag): add RAG-1B structural evaluation dataset and benchmark`
