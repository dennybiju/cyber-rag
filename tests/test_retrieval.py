import numpy as np

from src.pipeline import RAG
from src.retrieval import BM25, LSAEmbedder, VectorStore
from src.text import tokens


def test_tokens_stem_and_drop_stopwords():
    assert "the" not in tokens("the passwords")
    assert tokens("passwords") == tokens("password")


def test_bm25_ranks_matching_text_first_and_unseen_term_is_rare():
    texts = ["passwords should be long", "phishing emails create urgency", "update your software"]
    bm = BM25([tokens(t) for t in texts])
    scores = bm.scores(tokens("long password"))
    assert int(np.argmax(scores)) == 0
    assert bm.idf_of("zzzunseen") >= bm.idf_of("password")


def test_vector_store_returns_nearest():
    v = np.eye(3, dtype="float32")
    ids, scores = VectorStore(v).search(np.array([0, 1, 0], dtype="float32"), 1)
    assert list(ids) == [1] and scores[0] > 0.99


def test_lsa_embeddings_are_unit_length_or_zero():
    emb = LSAEmbedder(dim=4)
    texts = ["password manager stores passwords", "phishing email link click", "software update patch",
             "backup files drive", "wifi network vpn", "privacy settings posts"]
    emb.fit(texts)
    vecs = emb.encode(texts)
    norms = np.linalg.norm(vecs, axis=1)
    assert np.all(np.isfinite(vecs))
    assert np.all(np.isclose(norms, 1, atol=1e-4) | (norms < 1e-4))  # a text with no learned words maps to ~0
    assert np.sum(norms > 0.99) >= 4


def test_all_retrieval_modes_find_the_right_passage(docs_dir):
    rag = RAG.build(docs_dir)
    for mode in ("bm25", "dense", "hybrid"):
        hits = rag.retriever.retrieve("How long should a passphrase be?", 3, mode)
        assert hits and "15 characters" in " ".join(h.chunk.text for h in hits), mode


def test_coverage_is_higher_for_answerable_questions(docs_dir):
    rag = RAG.build(docs_dir)
    good = rag.retriever.signals("what is a good password manager", rag.retriever.retrieve("what is a good password manager"))
    bad = rag.retriever.signals("who won the cricket world cup", rag.retriever.retrieve("who won the cricket world cup"))
    assert good["coverage"] > bad["coverage"]
