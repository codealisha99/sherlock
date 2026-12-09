"""Tests for RAG-1A Stage 2: Incremental Indexing, Duration Fix, and Consistency."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from app.indexer import RepositoryIndexer
from config import SherlockConfig


class _FakeEmbedClient:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.embed_calls = 0

    def is_available(self) -> bool:
        return True

    def embed_texts(self, texts):
        self.embed_calls += len(texts)
        return [[1.0] + [0.0] * (self.dim - 1) for _ in texts]


class TestIncrementalIndexing(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="sherlock_rag1a_s2_"))
        self.repo = self.tmp_dir / "repo"
        self.repo.mkdir()
        (self.repo / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
        (self.repo / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
        self.cfg = SherlockConfig(index_db_path=self.tmp_dir / "index" / "sherlock.db")
        self.indexer = RepositoryIndexer(cfg=self.cfg)

    def tearDown(self):
        self.indexer.store.close()
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_duration_seconds_is_elapsed_not_monotonic_uptime(self):
        res = self.indexer.index_repository(self.repo, repo_id="r1")
        self.assertIsNotNone(res.duration_seconds)
        self.assertLess(res.duration_seconds, 10.0)
        self.assertEqual(res.reindexed_files, 2)
        self.assertEqual(res.unchanged_files, 0)

    def test_unchanged_files_and_embeddings_are_skipped(self):
        embedder = _FakeEmbedClient(self.cfg.embedding_dimension)
        self.indexer.index_repository(self.repo, repo_id="r1")
        e1 = self.indexer.embed_chunks("r1", embedding_client=embedder)
        self.assertEqual(e1["embedded_count"], 2)
        self.assertEqual(e1["reused_count"], 0)
        self.assertEqual(embedder.embed_calls, 2)

        # Second run with no changes: skips chunking & embedding
        res2 = self.indexer.index_repository(self.repo, repo_id="r1")
        self.assertEqual(res2.unchanged_files, 2)
        self.assertEqual(res2.reindexed_files, 0)
        self.assertEqual(res2.file_count, 2)
        self.assertEqual(res2.chunk_count, 2)

        e2 = self.indexer.embed_chunks("r1", embedding_client=embedder)
        self.assertEqual(e2["embedded_count"], 0)
        self.assertEqual(e2["reused_count"], 2)
        self.assertEqual(embedder.embed_calls, 2)

        # Modify only a.py -> only a.py is re-indexed and re-embedded
        (self.repo / "a.py").write_text("def alpha():\n    return 42\n", encoding="utf-8")
        res3 = self.indexer.index_repository(self.repo, repo_id="r1")
        self.assertEqual(res3.unchanged_files, 1)
        self.assertEqual(res3.reindexed_files, 1)
        e3 = self.indexer.embed_chunks("r1", embedding_client=embedder)
        self.assertEqual(e3["embedded_count"], 1)
        self.assertEqual(e3["reused_count"], 1)
        self.assertEqual(embedder.embed_calls, 3)

    def test_file_deletion_and_rename_preserve_consistency(self):
        embedder = _FakeEmbedClient(self.cfg.embedding_dimension)
        self.indexer.index_repository(self.repo, repo_id="r1")
        self.indexer.embed_chunks("r1", embedding_client=embedder)

        # Rename b.py -> b_renamed.py
        (self.repo / "b.py").rename(self.repo / "b_renamed.py")
        res_rename = self.indexer.index_repository(self.repo, repo_id="r1")
        self.assertEqual(res_rename.renamed_files, 1)
        self.assertEqual(res_rename.deleted_files, 1)
        self.assertEqual(res_rename.file_count, 2)
        self.assertTrue(self.indexer.consistency_check("r1")["consistent"])

        # Delete b_renamed.py
        (self.repo / "b_renamed.py").unlink()
        res_del = self.indexer.index_repository(self.repo, repo_id="r1")
        self.assertEqual(res_del.deleted_files, 1)
        self.assertEqual(res_del.file_count, 1)
        self.assertTrue(self.indexer.consistency_check("r1")["consistent"])

    def test_savepoint_rollback_on_mid_file_failure(self):
        with patch.object(self.indexer.store, "add_chunk", side_effect=RuntimeError("disk full")):
            res = self.indexer.index_repository(self.repo, repo_id="r1")
        self.assertGreater(len(res.errors), 0)
        self.assertTrue(self.indexer.consistency_check("r1")["consistent"])
        self.indexer.store.connect()
        try:
            self.assertEqual(self.indexer.store.get_files_by_repo("r1"), [])
        finally:
            self.indexer.store.close()


if __name__ == "__main__":
    unittest.main()
