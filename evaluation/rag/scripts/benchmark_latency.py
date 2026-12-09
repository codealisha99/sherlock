"""Controlled performance benchmark for Sherlock's RAG-0 retrieval pipeline."""

from __future__ import annotations

import json
import os
import resource
import shutil
import statistics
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
from app.rag.context_builder import assemble_context
from config import SherlockConfig
from evaluation.rag.scripts.validate_dataset import resolve_fixture_root

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "baseline"


def _stats(vals: List[float]) -> Dict[str, float]:
    s = sorted(vals)
    return {
        "mean_ms": round(statistics.mean(s), 3),
        "p50_ms": round(statistics.median(s), 3),
        "p95_ms": round(s[min(len(s) - 1, int(round((len(s) - 1) * 0.95)))], 3),
    }


def run_latency_benchmark(repetitions: int = 10) -> Dict[str, Any]:
    tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_rag0_lat_"))
    try:
        db_path = tmp_dir / "index" / "sherlock.db"
        cfg = SherlockConfig(
            index_db_path=db_path,
            llm_quota_db_path=tmp_dir / "index" / "llm_quota.db",
            checkpoint_db_path=tmp_dir / "index" / "checkpoints.db",
            workspace_dir=tmp_dir / "workspace",
        )
        fx_root = resolve_fixture_root("user_management")
        indexer = RepositoryIndexer(cfg=cfg)
        embed_client = EmbeddingClient(sherlock_cfg=cfg)

        idx_res = indexer.index_repository(fx_root, repo_id="user_management", repo_name="user_management")
        emb_res = indexer.embed_chunks("user_management", embedding_client=embed_client)

        db_size_bytes = db_path.stat().st_size if db_path.exists() else 0
        query = "Where does the application persist a new user?"

        # Cold query embedding (first call on fresh client)
        fresh_client = EmbeddingClient(sherlock_cfg=cfg)
        t0 = time.perf_counter()
        fresh_client.embed_text(query)
        cold_embed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        warm_embed_times: List[float] = []
        bm25_times: List[float] = []
        vec_times: List[float] = []
        rrf_times: List[float] = []
        ctx_times: List[float] = []
        e2e_times: List[float] = []

        indexer.store.connect()
        try:
            for _ in range(repetitions):
                t0 = time.perf_counter()
                q_vec = fresh_client.embed_text(query)
                warm_embed_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                indexer.store.search_chunks("user_management", query, limit=50)
                bm25_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                indexer.store.search_chunk_embeddings("user_management", q_vec, limit=50)
                vec_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                hybrid_res = indexer.store.hybrid_search("user_management", query, query_embedding=q_vec, limit=10)
                rrf_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                assemble_context(hybrid_res, query, max_tokens=4000)
                ctx_times.append((time.perf_counter() - t0) * 1000.0)

                t0 = time.perf_counter()
                q_vec2 = fresh_client.embed_text(query)
                h2 = indexer.store.hybrid_search("user_management", query, query_embedding=q_vec2, limit=10)
                assemble_context(h2, query, max_tokens=4000)
                e2e_times.append((time.perf_counter() - t0) * 1000.0)
        finally:
            indexer.store.close()

        rss_mb = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 2)

        payload = {
            "fixture": "user_management",
            "repetitions": repetitions,
            "inventory": {
                "indexed_files": idx_res.file_count,
                "total_lines": idx_res.total_lines,
                "chunks": idx_res.chunk_count,
                "symbols_definitions": idx_res.definition_count,
                "imports": idx_res.import_count,
                "embeddings": emb_res["embedded_count"],
                "sqlite_db_bytes": db_size_bytes,
                "indexing_seconds": idx_res.duration_seconds,
                "embedding_seconds": emb_res["duration_seconds"],
                "process_max_rss_mb": rss_mb,
            },
            "timings": {
                "cold_query_embedding_ms": cold_embed_ms,
                "warm_query_embedding": _stats(warm_embed_times),
                "bm25_search": _stats(bm25_times),
                "vector_search": _stats(vec_times),
                "hybrid_rrf_search": _stats(rrf_times),
                "context_assembly": _stats(ctx_times),
                "end_to_end_retrieval": _stats(e2e_times),
            },
        }
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        (RESULTS_DIR / "latency_baseline.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    print(json.dumps(run_latency_benchmark(), indent=2))
