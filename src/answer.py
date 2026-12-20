"""Turning retrieved passages into a cited answer: extractive or with a language model."""
import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from urllib.parse import urlparse

from .ingest import sentences
from .text import tokens

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


class LLMError(RuntimeError):
    pass


@dataclass
class Answer:
    question: str
    answer: str = ""
    citations: list = field(default_factory=list)
    abstained: bool = False
    reason: str = ""
    mode: str = ""
    signals: dict = field(default_factory=dict)
    closest: list = field(default_factory=list)  # passages shown when abstaining


def citation(n, hit):
    c = hit.chunk
    return {"n": n, "chunk_id": c.id, "doc": c.doc, "title": c.title, "locator": c.locator,
            "text": c.text}


class ExtractiveAnswerer:
    """No language model: picks the most relevant sentences and cites where they came from."""
    name = "extractive"

    def __init__(self, retriever, max_sentences=3, min_score=0.3):
        self.retriever, self.max_sentences, self.min_score = retriever, max_sentences, min_score

    def answer(self, question, hits):
        terms = set(tokens(question))
        idf = self.retriever.bm25.idf_of
        total = sum(idf(t) for t in terms) or 1.0
        candidates = []
        for rank, hit in enumerate(hits[:3]):
            for pos, sentence in enumerate(sentences(hit.chunk.text)):
                present = set(tokens(sentence))
                score = sum(idf(t) for t in terms if t in present) / total - 0.02 * rank
                if len(sentence.split()) >= 4:
                    candidates.append((score, rank, pos, sentence, hit))
        chosen, seen = [], set()
        for cand in sorted(candidates, key=lambda c: -c[0]):
            key = " ".join(cand[3].lower().split())
            if key in seen or (chosen and cand[0] < self.min_score):
                continue
            seen.add(key)
            chosen.append(cand)
            if len(chosen) == self.max_sentences:
                break
        if not chosen or chosen[0][0] < self.min_score:
            return Answer(question, abstained=True, reason="no sentence answers the question",
                          mode=self.name)
        chosen.sort(key=lambda c: (c[1], c[2]))
        numbers, cites, parts = {}, [], []
        for _, _, _, sentence, hit in chosen:
            if hit.chunk.id not in numbers:
                numbers[hit.chunk.id] = len(numbers) + 1
                cites.append(citation(numbers[hit.chunk.id], hit))
            parts.append(f"{sentence.rstrip()} [{numbers[hit.chunk.id]}]")
        return Answer(question, " ".join(parts), cites, mode=self.name)


class LLMAnswerer:
    """Asks an OpenAI-compatible chat endpoint to answer using only the numbered passages."""
    SYSTEM = ("You answer questions about cybersecurity using ONLY the numbered passages provided. "
              "Write a short answer and cite every statement with the passage number in square "
              f"brackets, like [1]. If the passages do not contain the answer, reply with exactly "
              f"{INSUFFICIENT} and nothing else. Never use outside knowledge.")

    def __init__(self, base_url, api_key, model, timeout=90, retries=2):
        self.base_url, self.api_key, self.model = base_url.rstrip("/"), api_key, model
        self.timeout, self.retries, self.name = timeout, retries, "llm"
        host = urlparse(self.base_url).hostname or ""
        self.opener = (urllib.request.build_opener(urllib.request.ProxyHandler({}))
                       if host in ("localhost", "127.0.0.1", "::1") else urllib.request.build_opener())

    @classmethod
    def from_env(cls):
        base, key, model = (os.environ.get(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))
        return cls(base, key or "none", model) if base and model else None

    def chat(self, messages):
        body = json.dumps({"model": self.model, "messages": messages, "temperature": 0,
                           "max_tokens": 500}).encode()
        request = urllib.request.Request(
            self.base_url + "/chat/completions", body, method="POST",
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
        last = None
        for _ in range(self.retries + 1):
            try:
                with self.opener.open(request, timeout=self.timeout) as response:
                    return json.loads(response.read())["choices"][0]["message"]["content"] or ""
            except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError) as error:
                last = error
        raise LLMError(f"language model call failed: {type(last).__name__}")

    def answer(self, question, hits):
        passages = "\n\n".join(f"[{i}] ({h.chunk.title}, {h.chunk.locator}) {h.chunk.text[:1500]}"
                               for i, h in enumerate(hits, 1))
        text = self.chat([{"role": "system", "content": self.SYSTEM},
                          {"role": "user", "content": f"Passages:\n{passages}\n\nQuestion: {question}"}]).strip()
        if INSUFFICIENT in text:
            return Answer(question, abstained=True, reason="the model found no supporting passage",
                          mode=self.name)
        cited = [int(n) for n in re.findall(r"\[(\d+)\]", text)]
        valid = sorted({n for n in cited if 1 <= n <= len(hits)})
        if not valid:
            return Answer(question, abstained=True, reason="the answer cited no retrieved passage",
                          mode=self.name)
        invalid = sorted({n for n in cited if n not in valid})
        return Answer(question, text, [citation(n, hits[n - 1]) for n in valid], mode=self.name,
                      signals={"invalid_citations": invalid})
