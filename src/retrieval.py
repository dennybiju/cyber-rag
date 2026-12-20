"""Keyword (BM25) and embedding retrieval, combined by reciprocal rank fusion."""
import math
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .text import analyze, tokens

try:
    import faiss
except Exception:  # not installed, or no build for this computer
    faiss = None


class BM25:
    def __init__(self, token_lists, k1=1.5, b=0.75):
        self.k1, self.b, self.n = k1, b, len(token_lists)
        self.lengths = np.array([len(t) for t in token_lists], dtype=np.float32)
        self.avg = float(self.lengths.mean()) or 1.0
        df, self.postings = Counter(), defaultdict(list)
        for i, toks in enumerate(token_lists):
            for term, tf in Counter(toks).items():
                df[term] += 1
                self.postings[term].append((i, tf))
        self.idf = {t: math.log(1 + (self.n - d + 0.5) / (d + 0.5)) for t, d in df.items()}
        self.max_idf = math.log(1 + (self.n + 0.5) / 0.5)

    def idf_of(self, term):
        return self.idf.get(term, self.max_idf)  # unseen terms count as very informative

    def scores(self, query_tokens):
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(query_tokens):
            for i, tf in self.postings.get(term, ()):
                norm = tf + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg)
                s[i] += self.idf[term] * tf * (self.k1 + 1) / norm
        return s


class LSAEmbedder:
    """TF-IDF followed by truncated SVD (latent semantic analysis). Needs no download."""
    spec = "lsa"

    def __init__(self, dim=128):
        self.dim = dim

    def fit(self, texts):
        self.tfidf = TfidfVectorizer(analyzer=analyze, sublinear_tf=True)
        matrix = self.tfidf.fit_transform(texts)
        dim = max(2, min(self.dim, matrix.shape[1] - 1, matrix.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=dim, random_state=0).fit(matrix)
        return self

    def encode(self, texts):
        vectors = self.svd.transform(self.tfidf.transform(texts)).astype(np.float32)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-9)


class SentenceTransformerEmbedder:
    """Optional neural embeddings; needs `pip install sentence-transformers` and a model download."""

    def __init__(self, model_name):
        from sentence_transformers import SentenceTransformer
        self.model_name, self.spec = model_name, f"st:{model_name}"
        self.model = SentenceTransformer(model_name)

    def fit(self, texts):
        return self

    def encode(self, texts):
        return np.asarray(self.model.encode(list(texts), normalize_embeddings=True), dtype=np.float32)


class VectorStore:
    """Inner-product search: FAISS when available, otherwise exact NumPy search."""

    def __init__(self, vectors):
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.backend = "numpy"
        if faiss is not None:
            self.index = faiss.IndexFlatIP(self.vectors.shape[1])
            self.index.add(self.vectors)
            self.backend = "faiss"

    def search(self, query, k):
        k = min(k, len(self.vectors))
        if self.backend == "faiss":
            scores, ids = self.index.search(query.reshape(1, -1).astype(np.float32), k)
            return ids[0].tolist(), scores[0].tolist()
        scores = self.vectors @ query
        ids = np.argsort(-scores)[:k]
        return ids.tolist(), scores[ids].tolist()


@dataclass
class Hit:
    chunk: object
    score: float
    bm25: float
    dense: float


class Retriever:
    def __init__(self, chunks, embedder, vectors):
        self.chunks, self.embedder = chunks, embedder
        self.bm25 = BM25([tokens(c.text) for c in chunks])
        self.store = VectorStore(vectors)

    def retrieve(self, query, k=5, mode="hybrid", pool=30, rrf_k=60):
        bm = self.bm25.scores(tokens(query))
        qv = self.embedder.encode([query])[0]
        dense_ids, _ = self.store.search(qv, pool)
        bm_ids = [i for i in np.argsort(-bm)[:pool].tolist() if bm[i] > 0]
        if mode == "bm25":
            ranked = [(i, float(bm[i])) for i in bm_ids]
        elif mode == "dense":
            ranked = [(i, float(self.store.vectors[i] @ qv)) for i in dense_ids]
        else:
            fused = defaultdict(float)
            for ids in (bm_ids, dense_ids):
                for rank, i in enumerate(ids, 1):
                    fused[i] += 1 / (rrf_k + rank)
            ranked = sorted(fused.items(), key=lambda kv: -kv[1])
        return [Hit(self.chunks[i], float(s), float(bm[i]), float(self.store.vectors[i] @ qv))
                for i, s in ranked[:k]]

    def signals(self, query, hits):
        """How well the best retrieved passages cover the informative words of the question."""
        terms = set(tokens(query))
        total = sum(self.bm25.idf_of(t) for t in terms)
        coverage = 0.0
        if terms and total:
            for hit in hits[:3]:
                present = set(tokens(hit.chunk.text))
                coverage = max(coverage, sum(self.bm25.idf_of(t) for t in terms if t in present) / total)
        return {"coverage": coverage, "dense_top": max((h.dense for h in hits), default=0.0)}
