"""Run reproducible RAG-0 retrieval evaluation across BM25, Vector, and Hybrid RRF."""

from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.indexer import RepositoryIndexer
from app.llm.embedding_client import EmbeddingClient
from config import SherlockConfig
from evaluation.rag.scripts.calculate_metrics import aggregate_metrics, evaluate_query
from evaluation.rag.scripts.validate_dataset import DATASET_PATH, resolve_fixture_root

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "baseline"


def load_dataset(path: Path = DATASET_PATH) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run_evaluation(limit: int = 10) -> Dict[str, Any]:
    records = load_dataset()
    tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_rag0_eval_"))
    try:
        cfg = SherlockConfig(
            index_db_path=tmp_dir / "index" / "sherlock.db",
            llm_quota_db_path=tmp_dir / "index" / "llm_quota.db",
            checkpoint_db_path=tmp_dir / "index" / "checkpoints.db",
            workspace_dir=tmp_dir / "workspace",
        )
        indexer = RepositoryIndexer(cfg=cfg)
        embed_client = EmbeddingClient(sherlock_cfg=cfg)

        # Index and embed all unique fixtures
        fixtures = sorted({r["repository_fixture"] for r in records})
        fixture_stats: Dict[str, Dict[str, Any]] = {}
        for fx in fixtures:
            fx_root = resolve_fixture_root(fx)
            idx_res = indexer.index_repository(fx_root, repo_id=fx, repo_name=fx)
            emb_res = indexer.embed_chunks(fx, embedding_client=embed_client)
            fixture_stats[fx] = {
                "files": idx_res.file_count,
                "lines": idx_res.total_lines,
                "chunks": idx_res.chunk_count,
                "definitions": idx_res.definition_count,
                "imports": idx_res.import_count,
                "embeddings": emb_res["embedded_count"],
                "index_seconds": idx_res.duration_seconds,
                "embed_seconds": emb_res["duration_seconds"],
            }

        methods = ("bm25", "vector", "hybrid")
        method_outputs: Dict[str, Any] = {}

        for method in methods:
            per_query_metrics: List[Dict[str, Any]] = []
            per_query_details: List[Dict[str, Any]] = []

            for rec in records:
                repo_id = rec["repository_fixture"]
                query = rec["question"]

                t0 = time.perf_counter()
                if method == "bm25":
                    indexer.store.connect()
                    try:
                        raw = indexer.store.search_chunks(repo_id, query, limit=limit)
                    finally:
                        indexer.store.close()
                elif method == "vector":
                    raw = indexer.semantic_search(
                        repo_id, query, limit=limit, embedding_client=embed_client
                    )
                else:
                    raw = indexer.hybrid_search(
                        repo_id, query, limit=limit, rrf_k=60, embedding_client=embed_client
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

                qm = evaluate_query(rec, raw, elapsed_ms)
                per_query_metrics.append(qm)
                per_query_details.append(
                    {
                        "id": rec["id"],
                        "question": query,
                        "category": rec["category"],
                        "repository_fixture": repo_id,
                        "expected_behavior": rec["expected_behavior"],
                        "expected_files": [e["file_path"] for e in rec.get("expected_evidence", [])],
                        "retrieved": [
                            {
                                "chunk_id": r.get("id"),
                                "file_path": r.get("file_path"),
                                "start_line": r.get("start_line"),
                                "end_line": r.get("end_line"),
                                "bm25_rank": r.get("lexical_rank") or (i + 1 if method == "bm25" else None),
                                "vector_rank": r.get("semantic_rank") or (i + 1 if method == "vector" else None),
                                "fused_rank": (i + 1 if method == "hybrid" else None),
                                "score": r.get("rrf_score") or r.get("similarity") or r.get("rank"),
                            }
                            for i, r in enumerate(raw)
                        ],
                        "metrics": qm,
                    }
                )

            method_outputs[method] = {
                "summary": aggregate_metrics(per_query_metrics),
                "queries": per_query_details,
            }

        payload = {
            "configuration": {
                "embedding_model": cfg.embedding_model_name,
                "embedding_dimension": cfg.embedding_dimension,
                "chunk_max_lines": 60,
                "chunk_overlap": 0,
                "fts5_tokenizer": "unicode61",
                "rrf_k": 60,
                "limit": limit,
            },
            "fixtures": fixture_stats,
            "methods": method_outputs,
        }

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        out_json = RESULTS_DIR / "retrieval_baseline.json"
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    data = run_evaluation()
    for m, obj in data["methods"].items():
        print(m, json.dumps({k: v for k, v in obj["summary"].items() if k != "by_category"}))
