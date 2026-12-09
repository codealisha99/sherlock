"""Metric calculations for Sherlock RAG-0 retrieval evaluation."""

from __future__ import annotations

import math
import statistics
from typing import Any, Dict, List, Optional


def _file_relevance_map(record: Dict[str, Any]) -> Dict[str, int]:
    """Return max graded relevance (0-3) per expected file_path."""
    rel: Dict[str, int] = {}
    for ev in record.get("expected_evidence", []):
        fp = ev["file_path"]
        score = int(ev.get("relevance", 1))
        if fp not in rel or score > rel[fp]:
            rel[fp] = score
    return rel


def _dcg(relevances: List[int], k: int) -> float:
    total = 0.0
    for idx, r in enumerate(relevances[:k], start=1):
        if r > 0:
            total += (2**r - 1) / math.log2(idx + 1)
    return total


def evaluate_query(record: Dict[str, Any], retrieved: List[Dict[str, Any]], latency_ms: float) -> Dict[str, Any]:
    """Compute per-query retrieval metrics."""
    is_negative = record.get("expected_behavior") == "no_relevant_result"
    rel_map = _file_relevance_map(record)
    expected_files = set(rel_map.keys())

    retrieved_files = [r.get("file_path", "") for r in retrieved]
    retrieved_ids = [r.get("id") for r in retrieved]
    dup_rate = 0.0
    if retrieved_ids:
        dup_rate = 1.0 - (len(set(retrieved_ids)) / len(retrieved_ids))

    if is_negative:
        return {
            "id": record["id"],
            "category": record["category"],
            "is_negative": True,
            "empty_retrieval": len(retrieved) == 0,
            "negative_false_positive": len(retrieved) > 0,
            "duplicate_rate": dup_rate,
            "latency_ms": latency_ms,
        }

    # Deduplicated file order for file-level recall / precision / NDCG
    seen_files: set[str] = set()
    unique_rels: List[int] = []
    for fp in retrieved_files:
        if fp in seen_files:
            unique_rels.append(0)  # duplicate file chunk does not earn extra DCG
        else:
            seen_files.add(fp)
            unique_rels.append(rel_map.get(fp, 0))

    recalls: Dict[int, float] = {}
    precisions: Dict[int, float] = {}
    for k in (1, 3, 5, 10):
        top_k_files = set(retrieved_files[:k])
        hits = len(expected_files & top_k_files)
        recalls[k] = hits / len(expected_files) if expected_files else 0.0

        top_k_rel = sum(1 for fp in retrieved_files[:k] if fp in expected_files)
        precisions[k] = top_k_rel / min(k, len(retrieved_files)) if retrieved_files else 0.0

    mrr = 0.0
    for idx, fp in enumerate(retrieved_files, start=1):
        if fp in expected_files:
            mrr = 1.0 / idx
            break

    ideal_rels = sorted(rel_map.values(), reverse=True)
    ndcg_5 = (_dcg(unique_rels, 5) / _dcg(ideal_rels, 5)) if _dcg(ideal_rels, 5) > 0 else 0.0
    ndcg_10 = (_dcg(unique_rels, 10) / _dcg(ideal_rels, 10)) if _dcg(ideal_rels, 10) > 0 else 0.0

    return {
        "id": record["id"],
        "category": record["category"],
        "is_negative": False,
        "empty_retrieval": len(retrieved) == 0,
        "recall@1": recalls[1],
        "recall@3": recalls[3],
        "recall@5": recalls[5],
        "recall@10": recalls[10],
        "precision@1": precisions[1],
        "precision@5": precisions[5],
        "precision@10": precisions[10],
        "mrr": mrr,
        "ndcg@5": ndcg_5,
        "ndcg@10": ndcg_10,
        "duplicate_rate": dup_rate,
        "latency_ms": latency_ms,
    }


def aggregate_metrics(per_query: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate positive, negative, latency, and per-category metrics."""
    pos = [q for q in per_query if not q["is_negative"]]
    neg = [q for q in per_query if q["is_negative"]]
    latencies = [q["latency_ms"] for q in per_query]

    def _mean(items: List[Dict[str, Any]], key: str) -> float:
        return round(sum(x[key] for x in items) / len(items), 4) if items else 0.0

    def _pct(vals: List[float], p: int) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        idx = min(len(s) - 1, int(round((len(s) - 1) * (p / 100.0))))
        return round(s[idx], 3)

    by_category: Dict[str, Dict[str, Any]] = {}
    cats = sorted({q["category"] for q in per_query})
    for cat in cats:
        cat_items = [q for q in per_query if q["category"] == cat]
        if cat == "negative_ambiguous":
            by_category[cat] = {
                "count": len(cat_items),
                "empty_retrieval_rate": _mean(cat_items, "empty_retrieval"),
                "false_positive_rate": _mean(cat_items, "negative_false_positive"),
                "latency_p50_ms": _pct([x["latency_ms"] for x in cat_items], 50),
            }
        else:
            by_category[cat] = {
                "count": len(cat_items),
                "recall@1": _mean(cat_items, "recall@1"),
                "recall@3": _mean(cat_items, "recall@3"),
                "recall@5": _mean(cat_items, "recall@5"),
                "recall@10": _mean(cat_items, "recall@10"),
                "mrr": _mean(cat_items, "mrr"),
                "ndcg@5": _mean(cat_items, "ndcg@5"),
                "ndcg@10": _mean(cat_items, "ndcg@10"),
            }

    return {
        "total_queries": len(per_query),
        "positive_queries": len(pos),
        "negative_queries": len(neg),
        "recall@1": _mean(pos, "recall@1"),
        "recall@3": _mean(pos, "recall@3"),
        "recall@5": _mean(pos, "recall@5"),
        "recall@10": _mean(pos, "recall@10"),
        "precision@1": _mean(pos, "precision@1"),
        "precision@5": _mean(pos, "precision@5"),
        "precision@10": _mean(pos, "precision@10"),
        "mrr": _mean(pos, "mrr"),
        "ndcg@5": _mean(pos, "ndcg@5"),
        "ndcg@10": _mean(pos, "ndcg@10"),
        "positive_empty_retrieval_rate": _mean(pos, "empty_retrieval"),
        "negative_false_positive_rate": _mean(neg, "negative_false_positive"),
        "duplicate_result_rate": _mean(per_query, "duplicate_rate"),
        "latency_mean_ms": round(statistics.mean(latencies), 3) if latencies else 0.0,
        "latency_p50_ms": _pct(latencies, 50),
        "latency_p95_ms": _pct(latencies, 95),
        "by_category": by_category,
    }
