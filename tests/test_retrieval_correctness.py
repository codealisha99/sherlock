"""Regression tests for RAG-1A Stage 1: Retrieval Correctness."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from app.indexer import RepositoryIndexer
from app.storage import _extract_bm25_tokens
from config import SherlockConfig


class TestStage1RetrievalCorrectness(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_rag1a_s1_"))
        self.repo = self.tmp_dir / "repo"
        self.repo.mkdir()
        (self.repo / "service.py").write_text(
            "class PaymentService:\n"
            "    def process_payment(self, account_id, amount):\n"
            "        return {'account_id': account_id, 'amount': amount}\n",
            encoding="utf-8",
        )
        self.cfg = SherlockConfig(
            index_db_path=self.tmp_dir / "index" / "sherlock.db",
            vector_similarity_threshold=0.25,
        )
        self.indexer = RepositoryIndexer(cfg=self.cfg)
        self.indexer.index_repository(self.repo, repo_id="r1")

    def tearDown(self):
        self.indexer.store.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_stopword_extraction_preserves_identifiers(self):
        tokens = _extract_bm25_tokens("Where is process_payment implemented?")
        self.assertEqual(tokens, ["process_payment"])

    def test_negative_query_with_stopwords_rejected_by_bm25(self):
        self.indexer.store.connect()
        try:
            # 'service' exists in service.py, but 'quantum' and 'encryption' do not.
            hits = self.indexer.store.search_chunks(
                "r1", "Where is the quantum encryption service implemented?"
            )
            self.assertEqual(hits, [])

            # Non-existent CamelCase identifier must not fall back to prose words
            hits2 = self.indexer.store.search_chunks("r1", "Find NonExistentPaymentProcessor")
            self.assertEqual(hits2, [])
        finally:
            self.indexer.store.close()

    def test_positive_identifier_query_succeeds(self):
        self.indexer.store.connect()
        try:
            hits = self.indexer.store.search_chunks("r1", "What calls process_payment?")
            self.assertEqual(len(hits), 1)
            self.assertEqual(hits[0]["file_path"], "service.py")
        finally:
            self.indexer.store.close()

    def test_vector_similarity_threshold_filters_weak_matches(self):
        # Insert an orthogonal unit vector [1, 0, 0, ...] and query with [0, 1, 0, ...]
        # (cosine similarity = 0.0, L2 distance = sqrt(2))
        dim = self.cfg.embedding_dimension
        v_doc = [1.0] + [0.0] * (dim - 1)
        v_query = [0.0, 1.0] + [0.0] * (dim - 2)
        self.indexer.store.connect()
        try:
            chunks = self.indexer.store.connect().execute(
                "SELECT id FROM chunks WHERE repo_id = ?", ("r1",)
            ).fetchall()
            self.indexer.store.upsert_chunk_embedding(chunks[0]["id"], v_doc)
            filtered = self.indexer.store.search_chunk_embeddings(
                "r1", v_query, min_similarity=self.cfg.vector_similarity_threshold
            )
            self.assertEqual(filtered, [])
            unfiltered = self.indexer.store.search_chunk_embeddings("r1", v_query)
            self.assertEqual(len(unfiltered), 1)
        finally:
            self.indexer.store.close()


if __name__ == "__main__":
    unittest.main()
