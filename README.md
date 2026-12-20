# Cybersecurity Awareness Assistant (GEN-07)

A retrieval-augmented question-answering system over six public CISA and NIST documents. It answers everyday
security questions with numbered citations (document and page), and says "I can't find this" when the documents
do not cover the question.

**Category:** Generative AI, Retrieval-Augmented Generation (RAG). **Domain:** public cybersecurity awareness.
**Status:** retrieval, citations, abstention, evaluation and web demo are working. Answer text can come from two
generators: an extractive one (no language model) and an optional LLM one. The reported numbers below are for the
extractive generator, see "Results" for what that means.

## Problem and objectives

People get security advice from forums and marketing pages of uneven quality. Official guidance exists but is long
(the NIST document alone is 129 pages). Objectives:

1. Answer questions only from trusted, named documents, with a citation for every statement.
2. Refuse, and show the closest passages, when the documents do not contain the answer.
3. Measure retrieval, citation correctness and refusal quality on questions that were not used to tune the system.

## Knowledge base

Six documents (see `data/README.md` for links, and `results/extractive/evaluation.json` for file hashes). Put the PDFs
in `data/raw/`. They are not committed. After cleaning and chunking there are 583 passages. NIST SP 800-63B-4
supplies most of them (511), the one-page "Top Cybersecurity Best Practices" supplies one.

## Architecture

```
PDF / HTML / text  ->  clean text, strip repeated headers, keep page locators
   -> chunks (about 110 words, 25-word overlap, never crossing a page)
   -> BM25 keyword index  +  LSA vectors (TF-IDF -> SVD) in a FAISS or NumPy index
   -> top-k by reciprocal rank fusion (hybrid)
   -> abstention gate: IDF-weighted coverage of the question terms by the top 3 passages
   -> answer generator: extractive (default) or LLM (any OpenAI-compatible endpoint)
   -> answer with [n] citations, or "can't find this" plus the closest passages
```

Choices worth knowing about:
- **Embeddings are LSA, not neural.** Neural embedding models could not be downloaded in the environment where this was
  built. `--embedder st:<model>` switches to sentence-transformers if you have it installed (untested here).
- **FAISS** `IndexFlatIP` is used when importable, otherwise an exact NumPy search that gives the same results.
- **The gate threshold** is tuned on a dev question set (`eval/questions_dev.json`) and the numbers are reported on a
  different set (`eval/questions_test.json`).
- **LLM mode** sends only the retrieved passages and asks the model to cite them or reply `INSUFFICIENT_EVIDENCE`.
  An answer with no valid citation is turned into a refusal.

## Install and run

Python 3.12 or newer.

```
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

1. Download the six documents into `data/raw/` (see `data/README.md`).
2. Build the index and evaluate: `python -m src.evaluate --mode extractive --out results/extractive`
3. Ask from the command line: `python -m src.ask "How long should a password be?"`
4. Web demo: `python app.py`, then open http://127.0.0.1:8000
5. Tests: `python -m pytest`

### Optional: LLM answers

Copy `.env.example` to `.env` and fill in `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL` for any OpenAI-compatible
service (a local Ollama or gateway URL works too). Never commit `.env`. Then run
`python -m src.evaluate --mode llm --out results/llm` and `python app.py` (the demo uses the LLM when configured; set
`ANSWER_MODE=extractive` to force extractive).

## Evaluation

`eval/questions_test.json` holds 24 questions written after reading the documents: 16 answerable
(each with the document and a verbatim evidence phrase) and 8 unanswerable (some close to the topic, such
as "What is the best VPN service to buy?"). `eval/questions_dev.json` holds 12 other questions used only to set the
abstention threshold (0.41).

A retrieved passage counts as correct only if it comes from the gold document **and** contains the evidence phrase. This is
strict: a different passage that also answers the question counts as a miss.

## Results (extractive generator, 24 test questions)

| Measure | Result |
|---|---|
| Gold passage in top 1 / top 3 / top 5 | 50.0% / 62.5% / 75.0% |
| Mean reciprocal rank | 0.59 |
| Answerable questions answered | 87.5% |
| Citation correct, among answered | 71.4% |
| Key fact present, among answered | 71.4% |
| Answer fully correct (answered, right citation, key fact) | 56.2% |
| Unanswerable questions refused | 87.5% (7 of 8) |
| Answer-or-refuse decision accuracy | 87.5% |

Retrieval ablation on the answerable questions (hit@1 / hit@3 / hit@5 / MRR):

| Retriever | hit@1 | hit@3 | hit@5 | MRR |
|---|---|---|---|---|
| BM25 only | 0.62 | 0.75 | 0.75 | 0.69 |
| LSA vectors only | 0.50 | 0.62 | 0.62 | 0.55 |
| Hybrid (used) | 0.50 | 0.62 | 0.75 | 0.59 |

**How to read this.** With 16 answerable and 8 unanswerable questions, one question moves a score by 4 to 12 points, so
differences between the three retrievers are not reliable. BM25 alone was as good as or better than the hybrid here.
The "answer fully correct" figure is limited by retrieval (the right passage is outside the top 5 for a quarter of the
questions) and by the extractive generator, which copies sentences and sometimes adds loosely related ones.

Screenshots: `results/screenshot_answer.png`, `results/screenshot_abstain.png`. Plots: `results/extractive/*.png`.

## Limitations

- The test questions were written by the project author from the documents, so their wording is close to the text.
  Real users will phrase things differently and results would likely be lower.
- Small test set (24 questions); no confidence intervals are claimed.
- Strict gold labelling counts some valid answers from other passages as misses.
- The abstention gate is lexical. "What is the capital of France?" was answered, because "capital" matches the word
  "CAPITALS" in the NIST typographic notes.
- LSA vectors are weaker than neural embeddings. The knowledge base is dominated by one long standard.
- Six documents only. Advice may be out of date, and this is not professional security or legal advice.

## Future work

Neural embeddings and a re-ranker; a larger, independently written question set; balance the knowledge base; a
semantic (not lexical) abstention signal; evaluate LLM answers for faithfulness with a human review.

## References and acknowledgements

- CISA, NSA, FBI, MS-ISAC. *Phishing Guidance: Stopping the Attack Cycle at Phase One* (Oct 2023).
- NIST SP 800-63B-4, *Digital Identity Guidelines: Authentication and Authenticator Management*.
- CISA. *Cybersecurity 101* tip sheet; *Phishing and Spoofing* tip sheet; *Creating a Password*; *Top Cybersecurity
  Best Practices (Basic)* (Dec 2024).
- Libraries: NumPy, SciPy, scikit-learn, FAISS, pypdf, matplotlib, ReportLab, pytest. BM25 and reciprocal rank fusion
  follow the standard published formulations (Robertson and Zaragoza; Cormack et al.).
- Code written with the help of an AI assistant (Claude); the author is responsible for understanding and defending it.
