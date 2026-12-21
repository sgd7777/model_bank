"""Versioned, per-system retrieval using local weights."""
from collections import Counter
import math
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from time import sleep
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

from .common import digest, read_json, read_jsonl, write_json

VERSION = "rag-retrieval-v1"


def terms(text):
    tokens = re.findall(r"[\u3400-\u9fff]+|[a-z0-9_]+", text.lower())
    return Counter(part for token in tokens for part in (
        [token[i:i + 2] for i in range(len(token) - 1)]
        if len(token) > 1 and "\u3400" <= token[0] <= "\u9fff" else [token]))


def _valid_vectors(vectors, count):
    return (isinstance(vectors, np.ndarray) and vectors.shape == (count, 1024)
            and np.issubdtype(vectors.dtype, np.floating)
            and np.isfinite(vectors).all()
            and np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4))


def _cached_vectors(cache, manifest, metadata):
    """A malformed or incomplete local cache can always be rebuilt from BGE."""
    try:
        if read_json(manifest) != metadata:
            return None
        with np.load(cache, allow_pickle=False) as data:
            vectors = data["vectors"]
        return vectors if _valid_vectors(vectors, metadata["count"]) else None
    except (OSError, EOFError, KeyError, ValueError, TypeError, BadZipFile, ZlibError):
        return None


def _publish_cache_file(staged, destination):
    # On Windows a simultaneous reader can hold the destination briefly.
    for attempt in range(6):
        try:
            staged.replace(destination)
            return
        except PermissionError:
            if attempt == 5:
                raise
            sleep(0.02 * (attempt + 1))


class KnowledgeIndex:
    def __init__(self, path: Path, system_id: str, models=None):
        self.path = path
        self.rows = [r for r in read_jsonl(path / "chunks.jsonl") if r["system_id"] == system_id]
        self.corpus_id = digest(self.rows)
        self.models = models
        self.vectors = None
        if not self.rows or len({r["chunk_id"] for r in self.rows}) != len(self.rows):
            raise ValueError("知识库没有该系统的可用片段，或片段 ID 重复。")
        self.texts = [f"{r['topic']} {r['section']}\n{r['text']}" for r in self.rows]
        self.bags = [terms(t) for t in self.texts]
        self.lengths = [sum(bag.values()) for bag in self.bags]
        self.avg_length = max(sum(self.lengths) / len(self.rows), 1)
        self.df = Counter(term for bag in self.bags for term in bag)

    def vectorize(self):
        if self.models is None:
            raise ValueError("构建密集索引需要配置本地 BGE 模型。")
        checkpoint = self.models.weights / "bge-m3"
        # Fingerprint the files of the trusted local checkpoint by name, size and mtime.
        files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                 for p in sorted(checkpoint.iterdir()) if p.is_file()]
        key = digest([VERSION, self.corpus_id, files])
        cache, manifest = (self.path / f"vectors-{key}{suffix}" for suffix in (".npz", ".json"))
        metadata = {"key": key, "corpus_id": self.corpus_id, "count": len(self.rows)}
        vectors = _cached_vectors(cache, manifest, metadata)
        if vectors is None:
            vectors = self.models.embed(self.texts)
            if not _valid_vectors(vectors, len(self.rows)):
                raise ValueError("向量维度、数值或归一化无效。")
            # Separate staging paths for concurrent PyCharm/CLI builds on the same index.
            with TemporaryDirectory(dir=self.path) as staging:
                temp = Path(staging)
                np.savez_compressed(temp / cache.name, vectors=vectors)
                write_json(temp / manifest.name, metadata)
                _publish_cache_file(temp / cache.name, cache)
                _publish_cache_file(temp / manifest.name, manifest)
        self.vectors = vectors
        return key

    def _lexical(self, query):
        tokens = terms(query)
        scored = []
        for i, (bag, length) in enumerate(zip(self.bags, self.lengths)):
            normalizer = 1.2 * (0.25 + 0.75 * length / self.avg_length)
            score = 0
            for term in sorted(tokens.keys() & bag.keys()):
                df = self.df[term]
                idf = math.log1p((len(self.rows) - df + 0.5) / (df + 0.5))
                score += idf * 2.2 * bag[term] / (normalizer + bag[term])
            if score > 0:
                scored.append((i, score))
        return sorted(scored, key=lambda pair: (-pair[1], pair[0]))

    def search(self, query: str, k: int = 4):
        query = query.strip()
        if not query or not 1 <= k <= 20:
            raise ValueError("检索词不能为空，k 必须在 1 到 20 之间。")
        lexical = self._lexical(query)
        if self.models is None:
            return [{**self.rows[i], "score": float(score)} for i, score in lexical[:k]]
        if self.vectors is None:
            self.vectorize()
        embedding = self.models.embed([query])
        if not _valid_vectors(embedding, 1):
            raise ValueError("查询向量维度、数值或归一化无效。")
        scores = self.vectors @ embedding[0]
        pool = min(len(self.rows), max(18, k * 4))
        dense = np.argsort(-scores, kind="stable")[:pool].tolist()
        rrf = Counter()
        for ranking in [[i for i, _ in lexical[:pool]], dense]:
            for rank, index in enumerate(ranking, 1):
                rrf[index] += 1 / (60 + rank)
        candidates = [i for i, _ in rrf.most_common(pool)]
        logits = self.models.rerank(query, [self.texts[i] for i in candidates])
        if np.shape(logits) != (len(candidates),) or not np.isfinite(logits).all():
            raise ValueError("重排结果数量或分数无效。")
        ranked = sorted(zip(candidates, logits), key=lambda pair: (-pair[1], -rrf[pair[0]], pair[0]))
        return [{**self.rows[i], "score": float(score)} for i, score in ranked[:k]]
