"""Build reports/project_report.pdf from saved results.
Run: python -m src.report --name "Your Name" --repo <url> [--llm results/llm/evaluation.json]"""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

from reportlab.graphics.shapes import Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image, KeepTogether, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

STYLES = getSampleStyleSheet()
STYLES["BodyText"].fontSize = 10
STYLES["BodyText"].leading = 14
CELL = STYLES["BodyText"].clone("cell", fontSize=8.5, leading=10.5)
pc = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"


def para(text, style="BodyText"):
    return Paragraph(text, STYLES[style])


def table(rows, widths=None):
    rows = [[Paragraph(str(c), CELL) if isinstance(c, str) and len(c) > 24 else c for c in r] for r in rows]
    t = Table(rows, hAlign="LEFT", repeatRows=1, colWidths=widths)
    t.setStyle(TableStyle([("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
                           ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#dce8f7")),
                           ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"), ("FONTSIZE", (0, 0), (-1, -1), 8.5),
                           ("VALIGN", (0, 0), (-1, -1), "TOP"),
                           ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]))
    return t


def figure(path, caption, width=14 * cm, max_height=9 * cm):
    w, h = ImageReader(str(path)).getSize()
    k = min(width / w, max_height / h)
    return [Image(str(path), w * k, h * k), para(f"<i>{escape(caption)}</i>"), Spacer(1, 6)]


def diagram():
    steps = ["Six PDFs: CISA and NIST guidance", "Clean text, remove repeated headers, keep page numbers",
             "Chunks of about 110 words (never across pages)", "BM25 index + LSA vectors (FAISS / NumPy)",
             "Top-k by reciprocal rank fusion", "Abstention gate (evidence coverage)",
             "Answer: extractive or LLM, with [n] citations", "Answer + sources, or refusal + closest passages"]
    d = Drawing(450, len(steps) * 34)
    for i, s in enumerate(steps):
        y = (len(steps) - 1 - i) * 34 + 10
        d.add(Rect(60, y, 330, 22, rx=4, fillColor=colors.HexColor("#dce8f7")))
        d.add(String(225, y + 7, s, textAnchor="middle", fontSize=9))
        if i < len(steps) - 1:
            d.add(Line(225, y, 225, y - 8))
            d.add(Polygon([221, y - 7, 229, y - 7, 225, y - 12], fillColor=colors.black))
    return d


def build(name, repo, llm_path=None, out_dir="results/extractive", target="reports/project_report.pdf"):
    r = json.loads((Path(out_dir) / "evaluation.json").read_text())
    m, ab, recs = r["metrics"], r["retrieval_ablation"], r["records"]
    llm = json.loads(Path(llm_path).read_text()) if llm_path and Path(llm_path).exists() else None
    docs = r["documents"]
    Path(target).parent.mkdir(exist_ok=True)
    s = []
    H1 = lambda t: s.append(para(t, "Heading1"))
    H2 = lambda t: s.append(para(t, "Heading2"))
    P = lambda t: (s.append(para(t)), s.append(Spacer(1, 5)))

    s += [Spacer(1, 3.5 * cm), para("Cybersecurity Awareness Assistant", "Title"),
          para("A retrieval-augmented question-answering system over CISA and NIST guidance", "Heading2"),
          Spacer(1, 1 * cm), para("Project GEN-07, Generative AI (RAG) category"),
          para("Bleep Education internship, Week 3"), Spacer(1, 6),
          para(f"Author: {escape(name)}"), para(f"Repository: {escape(repo)}"), PageBreak()]

    H1("Abstract")
    P("This project builds a question-answering assistant for everyday cybersecurity advice. It indexes six public "
      f"documents from CISA and NIST ({r['chunks']} text passages), retrieves the passages most relevant to a question "
      "with a hybrid of BM25 keyword search and LSA vector search, and answers using only those passages, with "
      "numbered citations to the document and page. When the retrieved evidence is too weak, it refuses and shows "
      "the closest passages instead of guessing.")
    P(f"It was evaluated on {m['questions']} questions ({m['answerable']} answerable, {m['unanswerable']} not) that were "
      f"kept separate from the data used to set the refusal threshold. With the extractive answer generator the correct "
      f"passage was ranked first for {pc(m['hit_at_1'])} and in the top five for {pc(m['hit_at_5'])} of answerable questions; "
      f"{pc(m['fully_correct_answerable'])} of answerable questions got a fully correct, correctly cited answer; and "
      f"{pc(m['abstained_correctly_unanswerable'])} of unanswerable questions were refused. These are modest results "
      "on a small question set, and the report is explicit about what they do and do not show.")

    H1("1. Introduction")
    P("Security advice online ranges from careful to commercially motivated. Government agencies publish reliable "
      "guidance, but it is spread across long documents. A retrieval-augmented generation (RAG) system can search such "
      "documents and answer in plain language, but only if every claim can be traced back to its source and the "
      "system admits when the sources are silent. Those two properties, citation and abstention, are the focus of "
      "this project, because a confident but ungrounded answer about security can lead someone to a worse decision.")

    H1("2. Problem statement and objectives")
    P("<b>Problem.</b> Answer questions such as \"how long should a password be?\" or \"how do I report phishing?\" using "
      "only trusted documents, show where each statement comes from, and refuse questions the documents do not cover.")
    for t in ["Ingest PDF, HTML and text documents and split them into citable passages.",
              "Retrieve the top passages for a question using an index (FAISS or an equivalent).",
              "Generate answers grounded in those passages, with the document and page shown.",
              "Abstain when evidence is insufficient.",
              "Measure retrieval, citation correctness and abstention on at least 15 questions, including unanswerable ones.",
              "Provide a working demo."]:
        s.append(para("&bull; " + t))
    s.append(Spacer(1, 6))

    H1("3. Knowledge base")
    P("Six public documents were used. All are publications of US government bodies; see the repository's "
      "<font face='Courier'>data/README.md</font> for links and access notes. Their SHA-256 hashes are stored in the "
      "evaluation result file so the exact versions can be checked.")
    rows = [["Document", "Pages", "Passages"]]
    titles = {d["name"]: d["title"] for d in docs}
    pages = {"CSI-PHISHING-GUIDANCE.pdf": 14, "NIST.SP.800-63B-4.pdf": 129, "NCSAM_CreatingPasswords_2020.pdf": 1,
             "Top-Cybersecurity-Best-Practices-Basic-Final-508.pdf": 1,
             "cybersecurity_101_tip_sheet_2022_092022.pdf": 2, "phishing_and_spoofing_tip_sheet_2022_092022.pdf": 2}
    for d in docs:
        rows.append([escape(d["title"]), str(pages.get(d["name"], "")), str(d["chunks"])])
    s.append(KeepTogether(table(rows, [11 * cm, 2 * cm, 2.4 * cm])))
    s.append(Spacer(1, 6))
    P("<b>Balance.</b> One standard (NIST SP 800-63B-4) supplies 511 of the 583 passages, so general questions are "
      "more likely to hit it. The \"Top Cybersecurity Best Practices\" sheet is a one-page list of headings and gives "
      "a single passage. Three documents originally planned were reported as archived on CISA's site and were replaced by "
      "PDF tip sheets that remain available. Documents change, so answers reflect these versions only.")

    H1("4. Tools and architecture")
    s.append(diagram())
    s.append(para("<i>Figure 1. Pipeline.</i>"))
    s.append(Spacer(1, 6))
    P("<b>Stack.</b> Python 3.12+, pypdf for text extraction, NumPy, SciPy and scikit-learn (TF-IDF and truncated SVD "
      "for the LSA vectors), FAISS for the vector index where available, matplotlib and ReportLab for results and "
      "this report, and the standard-library HTTP server for the demo. The language-model client uses only the "
      "standard library and talks to any OpenAI-compatible endpoint, so it is not tied to one vendor. Credentials "
      "are read from environment variables and never stored in the repository.")
    P("<b>Why LSA instead of neural embeddings.</b> The environment where this was built could not download "
      "pretrained embedding models, so vectors are learned from the six documents themselves. This is weaker than a "
      "neural model at matching paraphrases. The code supports a sentence-transformers model through one option, "
      "which was not tested here.")

    H1("5. Methodology")
    H2("5.1 Ingestion and chunking")
    P("Text is extracted page by page. Running headers, footers and page numbers that repeat on at least 40% of pages "
      "are removed (only for PDFs of four or more pages). HTML is parsed with navigation, scripts and forms skipped. "
      "Text is cut into passages of about 110 words with a 25-word overlap, and a passage never crosses a page, so "
      "every citation has an exact page. Passages under eight words are dropped.")
    H2("5.2 Retrieval")
    P("Two rankings are computed for each question: BM25 (k1 = 1.5, b = 0.75, light stemming, stop-word removal) and "
      "cosine similarity between LSA vectors. They are merged by reciprocal rank fusion with k = 60, which needs no "
      "score calibration. The top 5 passages are used.")
    H2("5.3 Abstention")
    P("The gate measures how much of the question's informative vocabulary, weighted by inverse document frequency, "
      "appears in the three best passages. Words never seen in the documents count as maximally informative, so a "
      "question about an unrelated subject scores low. If coverage is below a threshold, the system refuses and shows "
      f"the closest passages. The threshold ({r['gate_coverage']:.2f}) was chosen on 12 separate development questions "
      f"(accuracy {pc(r['gate_dev_accuracy'])} there) and then fixed.")
    H2("5.4 Answer generation")
    P("<b>Extractive generator (evaluated here).</b> Picks the one to three best sentences from the retrieved passages "
      "and adds a numbered citation to each. It cannot invent facts, but it cannot rephrase or combine ideas either. "
      "<b>LLM generator (optional).</b> Sends the passages to a language model with instructions to answer only from "
      "them, cite them by number, and otherwise reply with a fixed refusal token. An answer with no valid citation is "
      "turned into a refusal. This path was tested against a local stand-in server, not against a real model, in "
      "the build environment.")

    H1("6. Testing and evaluation evidence")
    P(f"The automated test suite (31 tests) covers ingestion, header removal, chunking, all three retrieval modes, "
      f"citations, the gate, index saving and loading, the LLM client against a stub server (success, refusal, bad "
      f"citation, server error), the evaluation metrics and the web application's validation.")
    P(f"The evaluation set has {m['questions']} questions: {m['answerable']} answerable, each tagged with the document "
      f"that holds the answer and a verbatim evidence phrase, and {m['unanswerable']} unanswerable. Several unanswerable "
      "questions are close to the topic on purpose (for example, the best VPN to buy). A retrieved passage is counted "
      "as correct only if it comes from the gold document and contains the evidence phrase. Metrics:")
    for t in ["<b>hit@k and MRR</b>: whether and where the gold passage appears in the retrieved list.",
              "<b>Citation correct</b>: among answered questions, a cited passage is a gold passage.",
              "<b>Key fact present</b>: the answer text contains a required fact.",
              "<b>Fully correct</b>: answered, correctly cited, key fact present.",
              "<b>Refusal rate on unanswerable</b> and overall <b>decision accuracy</b> (answer when answerable, refuse when not)."]:
        s.append(para("&bull; " + t))
    s.append(Spacer(1, 6))
    P("<b>Honest caveat.</b> The questions were written by the project author after reading the documents, so their "
      "wording is closer to the text than real users' would be. The set is small, so a single question moves a "
      "result by 4 to 12 points.")

    H1("7. Results and analysis")
    rows = [["Measure", "Extractive generator"],
            ["Gold passage in top 1 / 3 / 5", f"{pc(m['hit_at_1'])} / {pc(m['hit_at_3'])} / {pc(m['hit_at_5'])}"],
            ["Mean reciprocal rank", f"{m['mrr']:.2f}"],
            ["Answerable questions answered", pc(m["answered_rate_answerable"])],
            ["Citation correct (answered)", pc(m["citation_correct_among_answered"])],
            ["Key fact present (answered)", pc(m["key_fact_among_answered"])],
            ["Answer fully correct (all answerable)", pc(m["fully_correct_answerable"])],
            ["Unanswerable questions refused", pc(m["abstained_correctly_unanswerable"])],
            ["Decision accuracy", pc(m["decision_accuracy"])]]
    s.append(KeepTogether([table(rows, [8 * cm, 6 * cm]), para("<i>Table 2. Test results.</i>")]))
    s.append(Spacer(1, 8))
    if llm:
        lm = llm["metrics"]
        P(f"<b>LLM generator ({escape(str(llm.get('llm_model')))}).</b> Fully correct: {pc(lm['fully_correct_answerable'])}; "
          f"citation correct among answered: {pc(lm['citation_correct_among_answered'])}; unanswerable refused: "
          f"{pc(lm['abstained_correctly_unanswerable'])}; model errors: {lm['errors']}. Retrieval is identical to the "
          "extractive run, so differences come from the generator.")
    else:
        P("<b>LLM generator.</b> Not evaluated: no language model was available in the build environment, so every "
          "number in this report is for the extractive generator. The LLM mode is implemented and unit-tested "
          "against a stub server only.")
    s += figure("results/extractive/retrieval_ablation.png",
                "Figure 2. Retrieval ablation on the 16 answerable test questions.")
    P(f"<b>Retrieval ablation.</b> BM25 alone (hit@1 {ab['bm25']['hit_at_1']:.2f}, MRR {ab['bm25']['mrr']:.2f}) was as good as "
      f"or slightly better than the hybrid (hit@1 {ab['hybrid']['hit_at_1']:.2f}, MRR {ab['hybrid']['mrr']:.2f}); LSA vectors "
      f"alone were weakest (MRR {ab['dense']['mrr']:.2f}). With 16 questions these gaps are within what a single question "
      "can change, so the data does not show that hybrid search helps here. The hybrid was kept because it was chosen "
      "before testing and it recovered gold passages at top 5 that LSA alone missed.")
    s += figure("results/extractive/coverage_gate.png", "Figure 3. Evidence coverage of each test question and the gate.", 13 * cm, 6.5 * cm)
    bad = [x for x in recs if not ((x["answerable"] and x["answered"] and x["cited_gold"] and x["key_fact"])
                                   or (not x["answerable"] and not x["answered"]))]
    H2("7.1 Where it went wrong")
    rows = [["ID", "Question", "What happened"]]
    why = {
        "t01": "Gold NIST passage not in top 5; answered from a related but wrong passage.",
        "t03": "Answered from an appendix that discusses composition rules, not the normative rule; counted as a miss by the strict labelling although it is related.",
        "t04": "Gold passage ranked 4th and the coverage (0.35) fell below the gate, so it refused.",
        "t07": "Gold passage ranked 2nd but the extractive answer chose generic sentences about weak MFA.",
        "t10": "Gold passage ranked 4th; the answer used sentences about reporting instead.",
        "t15": "Question words (encrypted, address) do not appear in the gold passage; a NIST passage was returned instead.",
        "t16": "Coverage (0.36) fell below the gate, so it refused a question the sheet does answer.",
        "u06": "\"Capital\" matched the word CAPITALS in a NIST notation note, so coverage (0.42) passed the gate and an irrelevant answer was shown."}
    for x in bad:
        rows.append([x["id"], escape(x["question"]), escape(why.get(x["id"], ""))])
    s.append(table(rows, [1.2 * cm, 6.3 * cm, 8.6 * cm]))
    s.append(para("<i>Table 3. Every test question that did not pass, with the observed cause.</i>"))
    s.append(Spacer(1, 6))
    P("<b>Patterns.</b> (1) Vocabulary mismatch: LSA learned from six documents cannot bridge paraphrases such as "
      "\"encrypted\" and \"https\". (2) The long NIST document offers many passages on passwords and authentication, "
      "which crowd out shorter sources. (3) A single threshold trades wrongly refusing answerable questions (t04, t16) "
      "against wrongly answering unrelated ones (u06); on this data no threshold removes both kinds of error. "
      "(4) The extractive generator sometimes appends a loosely related sentence, as in the demonstration below.")
    H2("7.2 Demonstration")
    s += figure("results/screenshot_answer.png", "Figure 4. Answer with expandable sources (real output of the demo).", 9.5 * cm, 9 * cm)
    s += figure("results/screenshot_abstain.png", "Figure 5. Refusal with the closest passages (real output of the demo).", 9.5 * cm, 9 * cm)

    H1("8. Challenges and limitations")
    for t in ["No language model and no pretrained embeddings were available in the build environment, so the evaluated "
              "system is extractive with LSA vectors. This is the largest limit on answer quality.",
              "The question set is small and was written by the author; wording is closer to the documents than real "
              "users' wording would be. No confidence intervals are claimed.",
              "Strict gold labelling (document plus evidence phrase) undercounts valid answers from other passages.",
              "The abstention gate is lexical and can be fooled by a shared word. A semantic check would be better.",
              "The knowledge base is six documents, mostly one standard; advice may be incomplete or out of date. "
              "The assistant is educational and not professional security or legal advice.",
              "Three planned documents were reported as archived and were replaced, which changed the knowledge base from the original plan."]:
        s.append(para("&bull; " + t))
    s.append(Spacer(1, 6))

    H1("9. Conclusion and future scope")
    P("The system meets the required components: ingestion, chunking, indexed retrieval, grounded answers with "
      "page-level citations, abstention, a 24-question evaluation including unanswerable questions, and a working "
      "demo. Its measured quality is modest, and the analysis shows why: vocabulary mismatch, an imbalanced knowledge "
      "base, and a lexical refusal gate. Next steps are neural embeddings and a re-ranker, a larger question set "
      "written by other people, a semantic refusal signal, and a human review of LLM answers for faithfulness.")

    H1("10. References")
    for t in ["CISA, NSA, FBI, MS-ISAC. Phishing Guidance: Stopping the Attack Cycle at Phase One. October 2023.",
              "NIST. SP 800-63B-4, Digital Identity Guidelines: Authentication and Authenticator Management.",
              "CISA. Cybersecurity 101 tip sheet; Phishing and Spoofing tip sheet; Creating a Password; Top Cybersecurity Best Practices (Basic), December 2024.",
              "Robertson, S. and Zaragoza, H. The Probabilistic Relevance Framework: BM25 and Beyond. 2009.",
              "Cormack, G., Clarke, C., Buettcher, S. Reciprocal Rank Fusion outperforms Condorcet and individual rank learning methods. SIGIR 2009.",
              "Deerwester, S. et al. Indexing by Latent Semantic Analysis. JASIS, 1990.",
              "Johnson, J., Douze, M., Jegou, H. Billion-scale similarity search with GPUs (FAISS). 2017.",
              "Libraries: NumPy, SciPy, scikit-learn, pypdf, matplotlib, ReportLab, pytest. Code was written with the help of an AI assistant (Claude)."]:
        s.append(para("&bull; " + escape(t)))

    s.append(PageBreak())
    H1("Appendix A. All test questions")
    rows = [["ID", "Question", "Gold rank", "Outcome"]]
    for x in recs:
        if x["answerable"]:
            ok = x["answered"] and x["cited_gold"] and x["key_fact"]
            out = "correct" if ok else ("refused" if not x["answered"] else "answered, wrong or incomplete")
            rk = str(x["retrieval_rank"]) if x["retrieval_rank"] else ">5"
        else:
            out, rk = ("correctly refused" if not x["answered"] else "wrongly answered"), "n/a"
        rows.append([x["id"], escape(x["question"]), rk, out])
    s.append(table(rows, [1.2 * cm, 9 * cm, 1.8 * cm, 4.2 * cm]))

    def footer(c, doc):
        c.setFont("Helvetica", 8)
        c.drawCentredString(A4[0] / 2, 1.2 * cm, f"{doc.page}")
    SimpleDocTemplate(target, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm, topMargin=2 * cm,
                      bottomMargin=2 * cm, title="Cybersecurity Awareness Assistant", author=name).build(
        s, onFirstPage=footer, onLaterPages=footer)
    return target


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="[your name]")
    p.add_argument("--repo", default="[GitHub repository link]")
    p.add_argument("--llm", default="results/llm/evaluation.json")
    a = p.parse_args()
    print(build(a.name, a.repo, a.llm))
