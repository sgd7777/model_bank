"""Retrieval invariants using temporary token fixtures, without model downloads."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import Mock, patch

import numpy as np

from effort_predictor.common import write_jsonl
from effort_predictor.rag_retrieval import KnowledgeIndex, terms


class RetrievalTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        (self.root / "bge-m3").mkdir()
        self.rows = [
            dict(system_id=system, chunk_id=i, topic="", section="", text=token)
            for i, (system, token) in enumerate([("A", "a"), ("B", "a"), ("A", "b"), ("A", "a")])
        ]
        write_jsonl(self.root / "chunks.jsonl", self.rows)
        self.models = Mock(weights=self.root)
        self.vectors = np.eye(3, 1024, dtype=np.float32)
        self.models.embed.return_value = self.vectors

    def test_bm25_stable_ties_and_system_isolation(self):
        self.assertEqual(dict(terms("甲乙丙 A_B")), {"甲乙": 1, "乙丙": 1, "a_b": 1})
        index = KnowledgeIndex(self.root, "A")
        hits = index.search("a")
        self.assertEqual([h["chunk_id"] for h in hits], [0, 3])
        self.assertEqual(hits[0]["score"], hits[1]["score"])
        self.assertEqual(index.search("missing"), [])
        with self.assertRaises(ValueError):
            KnowledgeIndex(self.root, "unknown")
        with self.assertRaises(ValueError):
            index.search("a", 0)

    def test_cache_hit_and_recovery(self):
        index = KnowledgeIndex(self.root, "A", self.models)
        key = index.vectorize()
        self.assertEqual(index.vectorize(), key)
        self.models.embed.assert_called_once_with(index.texts)
        cache = self.root / f"vectors-{key}.npz"
        cache.write_bytes(b"truncated")
        index.vectorize()
        np.savez_compressed(cache, vectors=np.zeros_like(self.vectors))
        index.vectorize()
        (self.root / f"vectors-{key}.json").write_text("{", encoding="utf-8")
        index.vectorize()
        self.assertEqual(self.models.embed.call_count, 4)
        np.testing.assert_array_equal(index.vectors, self.vectors)
        (self.root / "bge-m3" / "config.json").write_text("{}", encoding="utf-8")
        self.assertNotEqual(index.vectorize(), key)

    def test_invalid_embeddings_are_never_cached(self):
        index = KnowledgeIndex(self.root, "A", self.models)
        for invalid in [self.vectors[:1], self.vectors * np.nan, self.vectors * 2]:
            self.models.embed.return_value = invalid
            with self.assertRaises(ValueError):
                index.vectorize()
        self.assertFalse(list(self.root.glob("vectors-*")))

    def test_concurrent_builds_publish_readable_cache(self):
        barrier = Barrier(2, timeout=10)

        def embed(_):
            barrier.wait()
            return self.vectors

        self.models.embed.side_effect = embed
        indexes = [KnowledgeIndex(self.root, "A", self.models) for _ in range(2)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            keys = list(pool.map(lambda index: index.vectorize(), indexes))
        self.assertEqual(keys[0], keys[1])
        self.models.embed.side_effect = AssertionError("cache not reused")
        self.assertEqual(indexes[0].vectorize(), keys[0])

    def test_cache_publication_retries_temporary_permission_error(self):
        index = KnowledgeIndex(self.root, "A", self.models)
        replace = Path.replace
        denied = []

        def replace_once(source, target):
            if source.suffix == ".npz" and not denied:
                denied.append(target)
                raise PermissionError("destination held by a reader")
            return replace(source, target)

        with patch.object(Path, "replace", replace_once):
            key = index.vectorize()
        self.assertEqual(len(denied), 1)
        self.assertEqual(index.vectorize(), key)
        self.models.embed.assert_called_once()

    def test_reranking_respects_candidates_and_rejects_invalid_scores(self):
        index = KnowledgeIndex(self.root, "A", self.models)
        index.vectorize()
        self.models.embed.return_value = self.vectors[1:2]
        self.models.rerank.return_value = [0.0, 0.0, 2.0]
        self.assertEqual(index.search("a", k=1)[0]["chunk_id"], 2)
        self.models.rerank.assert_called_once_with("a", [" \na", " \na", " \nb"])
        for scores in [[0.0], [0.0, float("nan"), 0.0]]:
            self.models.rerank.return_value = scores
            with self.assertRaises(ValueError):
                index.search("a")


if __name__ == "__main__":
    unittest.main()
