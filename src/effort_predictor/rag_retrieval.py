"""Versioned, per-system retrieval using local weights."""
from collections import Counter
import math
from pathlib import Path
import re

import numpy as np

from .common import digest, read_json, read_jsonl, write_json

VERSION = "rag-retrieval-v1"


def terms(text):
    tokens = re.findall(r"[\u3400-\u9fff]+|[a-z0-9_]+", text.lower())
    return Counter(part for token in tokens for part in (
        [token[i:i + 2] for i in range(len(token) - 1)]
        if len(token) > 1 and "\u3400" <= token[0] <= "\u9fff" else [token]))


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
        # Trusted local package identity. Include model files' metadata and tokenizer/config digests.
        files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
                 for p in sorted(checkpoint.iterdir()) if p.is_file()]
        key = digest([VERSION, self.corpus_id, files])
        cache, manifest = (self.path / f"vectors-{key}{suffix}" for suffix in (".npz", ".json"))
        if cache.is_file() and manifest.is_file() and read_json(manifest).get("key") == key:
            with np.load(cache, allow_pickle=False) as data:
                vectors = data["vectors"]
        else:
            vectors = self.models.embed(self.texts)
            temp = self.path / f"vectors-{key}.tmp"
            with temp.open("wb") as out:
                np.savez_compressed(out, vectors=vectors)
            temp.replace(cache)
            write_json(manifest, {"key": key, "corpus_id": self.corpus_id, "count": len(vectors)})
        if vectors.shape != (len(self.rows), 1024) or not np.isfinite(vectors).all():
            raise ValueError("向量维度或数值无效。")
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
        scores = self.vectors @ self.models.embed([query])[0]
        pool = min(len(self.rows), max(18, k * 4))
        dense = np.argsort(-scores, kind="stable")[:pool].tolist()
        rrf = Counter()
        for ranking in [[i for i, _ in lexical[:pool]], dense]:
            for rank, index in enumerate(ranking, 1):
                rrf[index] += 1 / (60 + rank)
        candidates = [i for i, _ in rrf.most_common(pool)]
        logits = self.models.rerank(query, [self.texts[i] for i in candidates])
        ranked = sorted(zip(candidates, logits), key=lambda pair: (-pair[1], -rrf[pair[0]], pair[0]))
        return [{**self.rows[i], "score": float(score)} for i, score in ranked[:k]]
