"""Evaluate retrieval, citations and abstention on labelled questions.

Run: python -m src.evaluate --docs data/raw --mode extractive --out results/extractive
Questions are JSON lists of {id, question, answerable, gold_doc, evidence, key_facts}.
A passage is 'gold' when it comes from the gold document and contains an evidence phrase.
"""
import argparse
import json
from pathlib import Path

from .answer import LLMAnswerer, LLMError
from .config import load_env
from .pipeline import RAG


def is_gold(chunk, q):
    if not q.get("gold_doc") or q["gold_doc"].lower() not in chunk.doc.lower():
        return False
    text = " ".join(chunk.text.lower().split())
    return any(" ".join(p.lower().split()) in text for p in q.get("evidence", []))


def evaluate(rag, questions, mode="extractive", llm=None, retrieval="hybrid", k=5):
    records = []
    for q in questions:
        hits = rag.retriever.retrieve(q["question"], k, retrieval)
        rank = next((i for i, h in enumerate(hits, 1) if is_gold(h.chunk, q)), None)
        record = {"id": q["id"], "question": q["question"], "answerable": q["answerable"],
                  "retrieval_rank": rank, "error": None}
        try:
            ans = rag.ask(q["question"], mode, k, retrieval, True, llm)
        except LLMError as error:
            record.update(answered=False, cited_gold=False, key_fact=False, error=str(error), answer="")
            records.append(record)
            continue
        record.update(
            answered=not ans.abstained, answer=ans.answer, reason=ans.reason,
            sources=[f"{c['title']} ({c['locator']})" for c in ans.citations],
            cited_gold=any(is_gold(rag.chunks[c["chunk_id"]], q) for c in ans.citations),
            key_fact=any(f.lower() in ans.answer.lower() for f in q.get("key_facts", [])),
            coverage=ans.signals.get("coverage"))
        records.append(record)
    return records


def rate(flags):
    flags = list(flags)
    return sum(flags) / len(flags) if flags else None


def summarise(records):
    ans = [r for r in records if r["answerable"]]
    unans = [r for r in records if not r["answerable"]]
    answered = [r for r in ans if r["answered"]]
    ranks = [r["retrieval_rank"] for r in ans]
    return {
        "questions": len(records), "answerable": len(ans), "unanswerable": len(unans),
        "errors": sum(bool(r["error"]) for r in records),
        "hit_at_1": rate(r is not None and r <= 1 for r in ranks),
        "hit_at_3": rate(r is not None and r <= 3 for r in ranks),
        "hit_at_5": rate(r is not None for r in ranks),
        "mrr": rate(1 / r if r else 0 for r in ranks),
        "answered_rate_answerable": rate(r["answered"] for r in ans),
        "citation_correct_among_answered": rate(r["cited_gold"] for r in answered),
        "key_fact_among_answered": rate(r["key_fact"] for r in answered),
        "fully_correct_answerable": rate(r["answered"] and r["cited_gold"] and r["key_fact"] for r in ans),
        "abstained_correctly_unanswerable": rate(not r["answered"] for r in unans),
        "decision_accuracy": rate([r["answered"] for r in ans] + [not r["answered"] for r in unans]),
    }


def ablation(rag, questions):
    out = {}
    for mode in ("bm25", "dense", "hybrid"):
        ranks = [next((i for i, h in enumerate(rag.retriever.retrieve(q["question"], 5, mode), 1)
                       if is_gold(h.chunk, q)), None) for q in questions if q["answerable"]]
        out[mode] = {"hit_at_1": rate(r is not None and r <= 1 for r in ranks),
                     "hit_at_3": rate(r is not None and r <= 3 for r in ranks),
                     "hit_at_5": rate(r is not None for r in ranks),
                     "mrr": rate(1 / r if r else 0 for r in ranks)}
    return out


def main():
    load_env()
    p = argparse.ArgumentParser()
    p.add_argument("--docs", default="data/raw")
    p.add_argument("--index", default="index")
    p.add_argument("--embedder", default="lsa")
    p.add_argument("--titles", default="data/titles.json", help="optional JSON {file name: display title}")
    p.add_argument("--dev", default="eval/questions_dev.json")
    p.add_argument("--questions", default="eval/questions_test.json")
    p.add_argument("--mode", choices=["extractive", "llm"], default="extractive")
    p.add_argument("--out", default="results/extractive")
    a = p.parse_args()
    titles = json.loads(Path(a.titles).read_text()) if Path(a.titles).exists() else None
    rag = RAG.build(a.docs, a.index, a.embedder, titles=titles)
    dev = json.loads(Path(a.dev).read_text())
    gate, dev_acc = rag.tune_gate(dev, a.index)
    questions = json.loads(Path(a.questions).read_text())
    llm = LLMAnswerer.from_env() if a.mode == "llm" else None
    if a.mode == "llm" and llm is None:
        raise SystemExit("Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL in .env first.")
    records = evaluate(rag, questions, a.mode, llm)
    result = {"mode": a.mode, "llm_model": llm.model if llm else None, "embedder": a.embedder,
              "vector_store": rag.retriever.store.backend, "chunks": len(rag.chunks),
              "documents": rag.config["documents"], "skipped": rag.config["skipped"],
              "gate_coverage": gate, "gate_dev_accuracy": dev_acc,
              "metrics": summarise(records), "retrieval_ablation": ablation(rag, questions),
              "records": records}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "evaluation.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("mode", "chunks", "gate_coverage", "metrics",
                                              "retrieval_ablation")}, indent=2))


if __name__ == "__main__":
    main()
