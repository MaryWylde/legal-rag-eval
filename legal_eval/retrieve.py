"""Three retrievers over the same passages: BM25 (lexical), dense (embeddings), hybrid (RRF)."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import re
import time
import urllib.request
from array import array
from collections import Counter
from pathlib import Path

from .corpus import Passage

CACHE = Path(__file__).resolve().parent.parent / "data" / "cache"

STOP = set("""a an and are as at be by for from has have in is it its of on or that the this to was
were which with shall any person persons who whom what when where how does do did under than
these those such other may be been being if not no""".split())

_TOKEN = re.compile(r"\w+", re.UNICODE)


def _stem(t: str) -> str:
    # Deliberately tiny: enough to match "stealing"/"steal", "weapons"/"weapon".
    for suf in ("ings", "ing", "edly", "ed", "ies", "es", "s"):
        if len(t) > len(suf) + 3 and t.endswith(suf):
            return t[: -len(suf)] + ("y" if suf == "ies" else "")
    return t


def tokenize(text: str) -> list[str]:
    return [_stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOP and not t.isdigit()]


class BM25:
    name = "bm25"

    def __init__(self, passages: list[Passage], k1: float = 1.2, b: float = 0.75):
        self.passages = passages
        self.k1, self.b = k1, b
        # Index English and Armenian text so Armenian questions can match too.
        docs = [tokenize(f"{p.title} {p.text} {p.text_hy}") for p in passages]
        self.tf = [Counter(d) for d in docs]
        self.len = [len(d) for d in docs]
        self.avg = sum(self.len) / len(docs)
        df = Counter(t for d in docs for t in set(d))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        q = tokenize(query)
        scores = []
        for i, tf in enumerate(self.tf):
            s = 0.0
            for t in q:
                f = tf.get(t)
                if f:
                    s += self.idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
            if s:
                scores.append((s, i))
        scores.sort(reverse=True)
        return [(self.passages[i], s) for s, i in scores[:k]]


def _openai_embed(texts: list[str], model: str) -> list[list[float]]:
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set (needed for dense retrieval)")
    body = json.dumps({"model": model, "input": texts}).encode()
    for attempt in range(5):
        req = urllib.request.Request(
            "https://api.openai.com/v1/embeddings", data=body,
            headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)["data"]
            return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503) or attempt == 4:
                raise RuntimeError(f"embeddings HTTP {e.code}: {e.read()[:300]!r}") from None
            time.sleep(2 ** attempt)
        except (urllib.error.URLError, TimeoutError):
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError("unreachable")


def _normalize(v: list[float]) -> array:
    n = math.sqrt(sum(x * x for x in v)) or 1.0
    return array("f", (x / n for x in v))


class Dense:
    name = "dense"

    def __init__(self, passages: list[Passage], model: str = "text-embedding-3-small", bilingual: bool = False):
        self.passages, self.model, self.bilingual = passages, model, bilingual
        self.name = "dense-bi" if bilingual else "dense"
        self.vectors = self._load_or_build([f"Article {p.article}. {p.title}\n{p.text}" for p in passages])
        # Bilingual: also embed the Armenian text and score each passage by its best match.
        self.vectors_hy = self._load_or_build([f"Article {p.article}\n{p.text_hy}" for p in passages]) if bilingual else None
        self._qcache: dict[str, array] = {}

    def _load_or_build(self, texts: list[str]) -> list[array]:
        digest = hashlib.sha256(("\n".join(texts) + self.model).encode()).hexdigest()[:16]
        path = CACHE / f"emb-{self.model}-{digest}.bin"
        dim_path = path.with_suffix(".dim")
        if path.exists():
            dim = int(dim_path.read_text())
            flat = array("f")
            flat.frombytes(path.read_bytes())
            return [flat[i * dim:(i + 1) * dim] for i in range(len(texts))]
        vecs: list[array] = []
        texts = [t[:3500] for t in texts]  # Armenian runs ~2 tokens per character; limit is 8192 tokens
        for i in range(0, len(texts), 64):
            vecs += [_normalize(v) for v in _openai_embed(texts[i:i + 64], self.model)]
        CACHE.mkdir(parents=True, exist_ok=True)
        flat = array("f")
        for v in vecs:
            flat.extend(v)
        path.write_bytes(flat.tobytes())
        dim_path.write_text(str(len(vecs[0])))
        return vecs

    def embed_queries(self, queries: list[str]) -> None:
        """Batch-embed queries up front (one API call instead of one per question)."""
        todo = [q for q in dict.fromkeys(queries) if q not in self._qcache]
        for i in range(0, len(todo), 256):
            for q, v in zip(todo[i:i + 256], _openai_embed(todo[i:i + 256], self.model)):
                self._qcache[q] = _normalize(v)

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        return self._ranked(query)[:k]

    @functools.lru_cache(maxsize=4096)
    def _ranked(self, query: str) -> list[tuple[Passage, float]]:
        # Pure-Python dot products are slow; each query is ranked once and cached.
        if query not in self._qcache:
            self.embed_queries([query])
        q = self._qcache[query]
        def sim(v: array) -> float:
            return sum(a * b for a, b in zip(q, v))
        if self.vectors_hy:
            scored = ((max(sim(v), sim(h)), i) for i, (v, h) in enumerate(zip(self.vectors, self.vectors_hy)))
        else:
            scored = ((sim(v), i) for i, v in enumerate(self.vectors))
        scores = sorted(scored, reverse=True)[:100]
        return [(self.passages[i], s) for s, i in scores]


class Hybrid:
    """Reciprocal rank fusion of BM25 and dense rankings."""

    def __init__(self, bm25: BM25, dense: Dense, rrf_k: int = 60, depth: int = 50):
        self.bm25, self.dense, self.rrf_k, self.depth = bm25, dense, rrf_k, depth
        self.name = "hybrid-bi" if dense.bilingual else "hybrid"

    def search(self, query: str, k: int = 10) -> list[tuple[Passage, float]]:
        fused: dict[str, float] = {}
        by_id: dict[str, Passage] = {}
        for ranking in (self.bm25.search(query, self.depth), self.dense.search(query, self.depth)):
            for rank, (p, _) in enumerate(ranking):
                fused[p.id] = fused.get(p.id, 0.0) + 1.0 / (self.rrf_k + rank + 1)
                by_id[p.id] = p
        top = sorted(fused.items(), key=lambda x: -x[1])[:k]
        return [(by_id[i], s) for i, s in top]


def build(name: str, passages: list[Passage]):
    if name == "none":
        return None
    if name == "bm25":
        return BM25(passages)
    if name == "dense":
        return Dense(passages)
    if name == "dense-bi":
        return Dense(passages, bilingual=True)
    if name == "hybrid":
        return Hybrid(BM25(passages), Dense(passages))
    if name == "hybrid-bi":
        return Hybrid(BM25(passages), Dense(passages, bilingual=True))
    raise ValueError(f"unknown retriever {name!r}")
