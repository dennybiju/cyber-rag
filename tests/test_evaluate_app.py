import json
import threading
import urllib.error
import urllib.request
from http.server import HTTPServer

import pytest

from app import make_handler
from src.evaluate import ablation, evaluate, is_gold, summarise
from src.ingest import Chunk
from src.pipeline import RAG

QUESTIONS = [
    {"id": "a1", "question": "How long should a passphrase be?", "answerable": True,
     "gold_doc": "guide.pdf", "evidence": ["15 characters"], "key_facts": ["15 characters"]},
    {"id": "a2", "question": "Why use multifactor authentication?", "answerable": True,
     "gold_doc": "guide.pdf", "evidence": ["authenticator app"], "key_facts": ["authenticator"]},
    {"id": "u1", "question": "Who won the cricket world cup?", "answerable": False},
]


def test_is_gold_needs_doc_and_phrase():
    chunk = Chunk(0, "guide.pdf", "g", "p. 1", "A passphrase should be at  least 15   characters.")
    assert is_gold(chunk, {"gold_doc": "guide", "evidence": ["at least 15 characters"]})
    assert not is_gold(chunk, {"gold_doc": "other", "evidence": ["15 characters"]})
    assert not is_gold(chunk, {"gold_doc": "guide", "evidence": ["nothing like this"]})
    assert not is_gold(chunk, {"evidence": ["15 characters"]})


def test_metrics_on_small_corpus(docs_dir):
    rag = RAG.build(docs_dir)
    rag.tune_gate(QUESTIONS)
    records = evaluate(rag, QUESTIONS)
    m = summarise(records)
    assert m["hit_at_3"] == 1.0 and m["abstained_correctly_unanswerable"] == 1.0
    assert m["questions"] == 3 and m["answerable"] == 2 and m["unanswerable"] == 1
    assert 0 <= m["mrr"] <= 1 and m["decision_accuracy"] == 1.0
    assert set(ablation(rag, QUESTIONS)) == {"bm25", "dense", "hybrid"}


@pytest.fixture
def server(docs_dir):
    rag = RAG.build(docs_dir)
    httpd = HTTPServer(("127.0.0.1", 0), make_handler(rag, "extractive", None))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}"
    httpd.shutdown()


def post(url, payload):
    data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
    req = urllib.request.Request(url + "/ask", data, {"Content-Type": "application/json"}, method="POST")
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


def test_app_pages_and_answer(server):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    html = opener.open(server + "/").read().decode()
    assert "not professional security" in html
    info = json.loads(opener.open(server + "/info").read())
    assert info["mode"] == "extractive" and len(info["documents"]) == 3
    status, body = post(server, {"question": "How long should a passphrase be?"})
    assert status == 200 and not body["abstained"] and body["citations"]


def test_app_abstains_and_validates(server):
    status, body = post(server, {"question": "Who won the cricket world cup?"})
    assert status == 200 and body["abstained"]
    assert post(server, {"question": ""})[0] == 400
    assert post(server, {"question": "x" * 501})[0] == 400
    assert post(server, b"not json")[0] == 400
    assert post(server, {"question": 5})[0] == 400
