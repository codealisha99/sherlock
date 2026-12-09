"""Evaluate RAG-1B canonical symbol identity, ownership, relationships, and SQLite graph traversal."""

from __future__ import annotations

import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.indexer import RepositoryIndexer
from config import SherlockConfig


def _percentile(sorted_vals: List[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, int(round((pct / 100.0) * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def run_structural_evaluation(
    dataset_path: Path | None = None,
    output_path: Path | None = None,
) -> Dict[str, Any]:
    ds_path = dataset_path or (ROOT / "evaluation" / "rag" / "structural_dataset.jsonl")
    fixtures_root = ROOT / "evaluation" / "rag" / "fixtures"
    cases = [json.loads(line) for line in ds_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    fixtures_needed = sorted({c["fixture"] for c in cases})
    with tempfile.TemporaryDirectory(prefix="sherlock_rag1b_eval_") as tmp:
        tmp_path = Path(tmp)
        indexed: Dict[str, Dict[str, Any]] = {}
        for fx in fixtures_needed:
            cfg = SherlockConfig(data_dir=tmp_path / fx)
            indexer = RepositoryIndexer(cfg=cfg)
            t0 = time.perf_counter()
            res1 = indexer.index_repository(fixtures_root / fx)
            cold_ms = (time.perf_counter() - t0) * 1000.0

            t1 = time.perf_counter()
            res2 = indexer.index_repository(fixtures_root / fx)
            warm_ms = (time.perf_counter() - t1) * 1000.0

            indexer.store.connect()
            rels = indexer.store.get_relationships_by_repo(res1.repo_id)
            edge_keys = {
                (r["source_symbol_id"], r["target_name"], r["relationship_type"], r["line"], r["col_offset"])
                for r in rels
            }
            indexed[fx] = {
                "indexer": indexer,
                "store": indexer.store,
                "repo_id": res1.repo_id,
                "cold_ms": cold_ms,
                "warm_ms": warm_ms,
                "unchanged_on_repeat": res2.unchanged_files == res1.file_count and res2.reindexed_files == 0,
                "duplicate_rate": (len(rels) - len(edge_keys)) / max(1, len(rels)),
                "total_symbols": len(indexer.store.get_symbols_by_repo(res1.repo_id)),
                "total_relationships": len(rels),
            }

        per_case: List[Dict[str, Any]] = []
        latencies_ms: List[float] = []
        category_stats: Dict[str, Dict[str, int]] = {}

        for case in cases:
            fx = case["fixture"]
            ctx = indexed[fx]
            store = ctx["store"]
            repo_id = ctx["repo_id"]
            qtype = case["query_type"]
            cat = case["category"]
            category_stats.setdefault(cat, {"total": 0, "passed": 0})
            category_stats[cat]["total"] += 1

            t_q = time.perf_counter()
            passed = False
            precision = 0.0
            recall = 0.0

            if qtype == "parent_symbol":
                sym = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                parent = store.get_parent_symbol(sym[0]["symbol_id"]) if sym else None
                passed = parent is not None and parent["qualified_name"] == case["expected_parent_qualified_name"]
                precision = recall = 1.0 if passed else 0.0

            elif qtype == "class_methods":
                cls = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                methods = store.get_class_methods(repo_id, cls[0]["symbol_id"]) if cls else []
                actual = {m["name"] for m in methods}
                exp = set(case["expected_methods"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "incoming_callers":
                sym = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                callers = store.get_incoming_callers(repo_id, sym[0]["symbol_id"]) if sym else []
                actual = {c["source_qualified_name"] for c in callers}
                exp = set(case["expected_callers"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "outgoing_calls":
                sym = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                calls = store.get_outgoing_calls(repo_id, sym[0]["symbol_id"]) if sym else []
                actual = {c["target_qualified_name"] for c in calls if c.get("target_qualified_name")}
                exp = set(case["expected_targets"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "importers_of_symbol":
                imps = store.get_importers_of_symbol(repo_id, case["target_symbol_name"])
                actual = {i["importing_file"] for i in imps}
                exp = set(case["expected_files"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "import_alias":
                imps = store.get_imports_by_repo(repo_id)
                files = {f["id"]: f["path"] for f in store.get_files_by_repo(repo_id)}
                matched = [
                    i for i in imps
                    if files.get(i["file_id"]) == case["importing_file"]
                    and i["module"] == case["expected_module"]
                    and i.get("imported_name") == case["expected_imported_name"]
                    and i.get("alias") == case["expected_alias"]
                    and i.get("resolution_status") == case["expected_status"]
                ]
                passed = len(matched) == 1
                precision = recall = 1.0 if passed else 0.0

            elif qtype == "inheritance_tree":
                cls = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                tree = store.get_inheritance_tree(repo_id, cls[0]["symbol_id"]) if cls else {"subclasses": []}
                actual = {s["child_qualified_name"] for s in tree["subclasses"]}
                exp = set(case["expected_subclasses"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "inheritance_bases":
                cls = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                tree = store.get_inheritance_tree(repo_id, cls[0]["symbol_id"]) if cls else {"bases": []}
                actual = {b["base_qualified_name"] for b in tree["bases"] if b.get("base_qualified_name")}
                exp = set(case["expected_bases"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "symbol_lookup":
                syms = store.find_symbols(repo_id, name=case["symbol_name"])
                actual = {s["qualified_name"] for s in syms}
                exp = set(case["expected_qualified_names"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "traverse_dependencies":
                sym = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                edges = (
                    store.traverse_dependencies(
                        repo_id, sym[0]["symbol_id"], max_depth=case.get("max_depth", 3)
                    )
                    if sym
                    else []
                )
                actual = {e["target_qualified_name"] for e in edges if e.get("target_qualified_name")}
                exp = set(case["expected_reachable"])
                precision = len(actual & exp) / max(1, len(actual))
                recall = len(actual & exp) / max(1, len(exp))
                passed = exp.issubset(actual)

            elif qtype == "dynamic_dispatch":
                sym = store.find_symbols(repo_id, qualified_name=case["target_qualified_name"])
                calls = store.get_outgoing_calls(repo_id, sym[0]["symbol_id"]) if sym else []
                passed = any(
                    c["resolution_status"] == case["expected_status"] and c["target_symbol_id"] is None
                    for c in calls
                )
                precision = recall = 1.0 if passed else 0.0

            elif qtype == "external_import":
                imps = store.get_imports_by_repo(repo_id)
                files = {f["id"]: f["path"] for f in store.get_files_by_repo(repo_id)}
                matched = [
                    i for i in imps
                    if files.get(i["file_id"]) == case["importing_file"]
                    and i["module"] == case["expected_module"]
                    and i.get("resolution_status") == case["expected_status"]
                    and i.get("resolved_file_id") is None
                ]
                passed = len(matched) == 1
                precision = recall = 1.0 if passed else 0.0

            q_ms = (time.perf_counter() - t_q) * 1000.0
            latencies_ms.append(q_ms)
            if passed:
                category_stats[cat]["passed"] += 1
            per_case.append({
                "id": case["id"],
                "category": cat,
                "passed": passed,
                "precision": round(precision, 4),
                "recall": round(recall, 4),
                "latency_ms": round(q_ms, 4),
            })

        for ctx in indexed.values():
            ctx["store"].close()

        sorted_lat = sorted(latencies_ms)
        total_cases = len(per_case)
        total_passed = sum(1 for c in per_case if c["passed"])
        report = {
            "total_cases": total_cases,
            "total_passed": total_passed,
            "pass_rate": round(total_passed / max(1, total_cases), 4),
            "mean_precision": round(sum(c["precision"] for c in per_case) / max(1, total_cases), 4),
            "mean_recall": round(sum(c["recall"] for c in per_case) / max(1, total_cases), 4),
            "latency_ms": {
                "mean": round(sum(sorted_lat) / max(1, len(sorted_lat)), 4),
                "p50": round(_percentile(sorted_lat, 50), 4),
                "p95": round(_percentile(sorted_lat, 95), 4),
            },
            "category_breakdown": category_stats,
            "fixtures": {
                fx: {
                    "cold_index_ms": round(v["cold_ms"], 2),
                    "warm_reindex_ms": round(v["warm_ms"], 2),
                    "incremental_unchanged_correct": v["unchanged_on_repeat"],
                    "duplicate_relationship_rate": v["duplicate_rate"],
                    "total_symbols": v["total_symbols"],
                    "total_relationships": v["total_relationships"],
                }
                for fx, v in indexed.items()
            },
            "cases": per_case,
        }

    out = output_path or (ROOT / "evaluation" / "rag" / "results" / "rag1b_structural_baseline.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_structural_evaluation()
    print(json.dumps(res, indent=2))
