"""Building, saving and querying the knowledge base."""
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np

from .answer import Answer, ExtractiveAnswerer, citation
from .ingest import Chunk, load_corpus, make_chunks
from .retrieval import LSAEmbedder, Retriever, SentenceTransformerEmbedder


def make_embedder(spec):
    if spec == "lsa":
        return LSAEmbedder()
    if spec.startswith("st:"):
        return SentenceTransformerEmbedder(spec[3:])
    raise ValueError(f"unknown embedder {spec!r}; use 'lsa' or 'st:<model name>'")


class RAG:
    def __init__(self, chunks, embedder, vectors, config):
        self.chunks, self.embedder, self.vectors, self.config = chunks, embedder, vectors, config
        self.retriever = Retriever(chunks, embedder, vectors)
        self.extractive = ExtractiveAnswerer(self.retriever)

    @classmethod
    def build(cls, docs_dir, index_dir=None, embedder="lsa", max_words=110, overlap_words=25, titles=None):
        docs, skipped = load_corpus(docs_dir, titles)
        chunks = make_chunks(docs, max_words, overlap_words)
        model = make_embedder(embedder)
        model.fit([c.text for c in chunks])
        vectors = model.encode([c.text for c in chunks])
        per_doc = {d.name: sum(c.doc == d.name for c in chunks) for d in docs}
        config = {"embedder": embedder, "max_words": max_words, "overlap_words": overlap_words,
                  "gate_coverage": 0.5, "skipped": skipped,
                  "documents": [{"name": d.name, "title": d.title, "chunks": per_doc[d.name],
                                 "sha256": hashlib.sha256((Path(docs_dir) / d.name).read_bytes()).hexdigest()}
                                for d in docs]}
        rag = cls(chunks, model, vectors, config)
        if index_dir:
            rag.save(index_dir)
        return rag

    def save(self, index_dir):
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "chunks.json").write_text(json.dumps([asdict(c) for c in self.chunks]))
        np.save(out / "vectors.npy", self.vectors)
        (out / "config.json").write_text(json.dumps(self.config, indent=2))
        if self.config["embedder"] == "lsa":
            joblib.dump(self.embedder, out / "embedder.joblib")

    @classmethod
    def load(cls, index_dir):
        out = Path(index_dir)
        if not (out / "config.json").exists():
            raise FileNotFoundError(f"No index in {out}. Run: python -m src.evaluate or build one first.")
        config = json.loads((out / "config.json").read_text())
        chunks = [Chunk(**d) for d in json.loads((out / "chunks.json").read_text())]
        embedder = (joblib.load(out / "embedder.joblib") if config["embedder"] == "lsa"
                    else make_embedder(config["embedder"]))
        return cls(chunks, embedder, np.load(out / "vectors.npy"), config)

    def ask(self, question, mode="extractive", k=5, retrieval="hybrid", use_gate=True, llm=None):
        hits = self.retriever.retrieve(question, k, retrieval)
        signals = self.retriever.signals(question, hits)
        closest = [citation(i, h) for i, h in enumerate(hits[:3], 1)]
        threshold = self.config["gate_coverage"]
        if not hits or (use_gate and signals["coverage"] < threshold):
            return Answer(question, abstained=True, mode=mode, signals=signals, closest=closest,
                          reason=f"evidence too weak (coverage {signals['coverage']:.2f} < {threshold:.2f})")
        generator = self.extractive if mode == "extractive" else llm
        if generator is None:
            raise ValueError("no language model configured (see .env.example)")
        answer = generator.answer(question, hits)
        answer.signals = {**signals, **answer.signals}
        if answer.abstained:
            answer.closest = closest
        return answer

    def tune_gate(self, questions, index_dir=None):
        """Pick the coverage cut-off that best separates answerable from unanswerable dev questions."""
        rows = [(self.retriever.signals(q["question"], self.retriever.retrieve(q["question"]))["coverage"],
                 q["answerable"]) for q in questions]
        if len({a for _, a in rows}) < 2:
            raise ValueError("dev questions need both answerable and unanswerable examples")
        values = sorted({c for c, _ in rows})
        candidates = [0.0] + [(a + b) / 2 for a, b in zip(values, values[1:])] + [values[-1] + 1e-6]
        accuracy = lambda t: sum((c >= t) == a for c, a in rows) / len(rows)
        best = max(accuracy(t) for t in candidates)
        tied = [t for t in candidates if accuracy(t) == best]
        self.config["gate_coverage"] = float(tied[len(tied) // 2])
        self.config["gate_dev_accuracy"] = best
        if index_dir:
            (Path(index_dir) / "config.json").write_text(json.dumps(self.config, indent=2))
        return self.config["gate_coverage"], best
