# Sherlock RAG-0 Evaluation Suite

Reproducible retrieval evaluation dataset, validation scripts, and baseline benchmarks for Sherlock's existing RAG retrieval engine (`IndexStore` FTS5 BM25, `sqlite-vec` dense search, and Reciprocal Rank Fusion).

## Structure
- `dataset_schema.json` — JSON Schema for evaluation records.
- `dataset.jsonl` — 56 deterministic, AST-verified questions across 8 categories (`exact_identifier`, `semantic`, `symbol_class`, `dependency_import`, `execution_flow`, `cross_file`, `configuration`, `negative_ambiguous`) and 6 repository fixtures.
- `fixtures/` — Self-contained synthetic repositories (`user_management`, `payment_billing`) with files >60 lines to test fixed-window chunk boundaries alongside existing `evaluation/fixtures/` (`calc`, `dataproc`, `utils`, `webapp`).
- `scripts/validate_dataset.py` — Validates uniqueness, schema, file existence, AST symbol verification, and category coverage.
- `scripts/calculate_metrics.py` — Computes Recall@1/3/5/10, Precision@1/5/10, MRR, NDCG@5/10, negative false-positive rate, and duplicate rate.
- `scripts/run_retrieval_eval.py` — Runs BM25, Vector, and Hybrid RRF independently through existing `RepositoryIndexer` / `IndexStore` interfaces.
- `scripts/benchmark_latency.py` — Measures indexing, embedding, cold/warm query embedding, BM25, vector, RRF, and context assembly latency.
- `results/baseline/` — Saved reproducible JSON and Markdown outputs.
