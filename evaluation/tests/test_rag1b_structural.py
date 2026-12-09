"""Verification tests for RAG-1B structural evaluation dataset and metrics."""

from __future__ import annotations

import unittest
from pathlib import Path

from evaluation.rag.scripts.run_structural_eval import run_structural_evaluation


class TestRAG1BStructuralEval(unittest.TestCase):
    def test_structural_evaluation_passes_all_categories(self) -> None:
        report = run_structural_evaluation()
        self.assertEqual(report["total_cases"], 21)
        self.assertEqual(report["total_passed"], 21, msg=f"Failed cases: {[c for c in report['cases'] if not c['passed']]}")
        self.assertEqual(report["pass_rate"], 1.0)
        for fx, stats in report["fixtures"].items():
            self.assertTrue(stats["incremental_unchanged_correct"], msg=f"Incremental failed for {fx}")
            self.assertEqual(stats["duplicate_relationship_rate"], 0.0, msg=f"Duplicates in {fx}")


if __name__ == "__main__":
    unittest.main()
