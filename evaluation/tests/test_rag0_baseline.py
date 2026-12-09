"""Tests for Sherlock RAG-0 dataset validation, metrics, and baseline scripts."""

from __future__ import annotations

import os
import unittest

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from evaluation.rag.scripts.benchmark_latency import run_latency_benchmark
from evaluation.rag.scripts.calculate_metrics import aggregate_metrics, evaluate_query
from evaluation.rag.scripts.run_retrieval_eval import run_evaluation
from evaluation.rag.scripts.validate_dataset import validate_dataset


class TestRAG0Baseline(unittest.TestCase):
    def test_dataset_validates_with_zero_errors(self):
        ok, summary = validate_dataset()
        self.assertTrue(ok, f"Dataset validation failed: {summary['invalid_labels']} {summary['duplicate_records']}")
        self.assertGreaterEqual(summary["total_questions"], 50)
        self.assertEqual(len(summary["by_category"]), 8)

    def test_metric_calculation_multi_evidence_and_negative(self):
        rec_pos = {
            "id": "RAG-X1",
            "category": "cross_file",
            "expected_behavior": "retrieve",
            "expected_evidence": [
                {"file_path": "a.py", "relevance": 3},
                {"file_path": "b.py", "relevance": 2},
            ],
        }
        q_pos = evaluate_query(rec_pos, [{"id": 1, "file_path": "a.py"}, {"id": 2, "file_path": "c.py"}], 5.0)
        self.assertEqual(q_pos["recall@1"], 0.5)
        self.assertEqual(q_pos["mrr"], 1.0)

        rec_neg = {
            "id": "RAG-X2",
            "category": "negative_ambiguous",
            "expected_behavior": "no_relevant_result",
            "expected_evidence": [],
        }
        q_neg = evaluate_query(rec_neg, [], 2.0)
        self.assertFalse(q_neg["negative_false_positive"])
        agg = aggregate_metrics([q_pos, q_neg])
        self.assertEqual(agg["negative_false_positive_rate"], 0.0)

    def test_retrieval_eval_and_latency_smoke(self):
        eval_res = run_evaluation(limit=10)
        self.assertIn("bm25", eval_res["methods"])
        self.assertIn("vector", eval_res["methods"])
        self.assertIn("hybrid", eval_res["methods"])

        lat_res = run_latency_benchmark(repetitions=3)
        self.assertGreater(lat_res["inventory"]["chunks"], 0)
        self.assertGreater(lat_res["timings"]["end_to_end_retrieval"]["p50_ms"], 0.0)


if __name__ == "__main__":
    unittest.main()
