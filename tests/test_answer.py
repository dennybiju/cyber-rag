import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from src.answer import LLMAnswerer, LLMError
from src.pipeline import RAG


@pytest.fixture
def rag(docs_dir):
    return RAG.build(docs_dir)


def test_extractive_answer_cites_the_right_passage(rag):
    ans = rag.ask("How long should a passphrase be?")
    assert not ans.abstained
    assert "15 characters" in ans.answer and "[1]" in ans.answer
    assert ans.citations[0]["title"] == "guide" and ans.citations[0]["locator"] == "p. 1"


def test_gate_abstains_on_unrelated_question(rag):
    ans = rag.ask("Who won the cricket world cup in 2011?")
    assert ans.abstained and ans.closest and "coverage" in ans.reason


def test_ask_without_llm_configured_raises(rag):
    with pytest.raises(ValueError):
        rag.ask("How long should a passphrase be?", mode="llm")


def test_index_save_and_load_round_trip(rag, tmp_path):
    rag.save(tmp_path / "idx")
    again = RAG.load(tmp_path / "idx")
    a, b = rag.ask("Why use multifactor authentication?"), again.ask("Why use multifactor authentication?")
    assert a.answer == b.answer and len(again.chunks) == len(rag.chunks)
    with pytest.raises(FileNotFoundError):
        RAG.load(tmp_path / "nothing")


def test_tune_gate_picks_separating_threshold(rag):
    dev = [{"question": "How long should a passphrase be?", "answerable": True},
           {"question": "Why use multifactor authentication?", "answerable": True},
           {"question": "Who won the cricket world cup?", "answerable": False},
           {"question": "What is the capital of France?", "answerable": False}]
    gate, acc = rag.tune_gate(dev)
    assert acc == 1.0 and rag.config["gate_coverage"] == gate
    with pytest.raises(ValueError):
        rag.tune_gate(dev[:2])


def stub_server(reply, status=200):
    class H(BaseHTTPRequestHandler):
        seen = []

        def do_POST(self):
            H.seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(status)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, H


def llm_for(server):
    return LLMAnswerer(f"http://127.0.0.1:{server.server_port}/v1", "k", "m", timeout=5, retries=0)


def test_llm_answer_with_valid_citation(rag):
    server, handler = stub_server("Use at least 15 characters [1].")
    ans = rag.ask("How long should a passphrase be?", "llm", llm=llm_for(server))
    server.shutdown()
    assert not ans.abstained and ans.citations[0]["n"] == 1
    assert "ONLY the numbered passages" in handler.seen[0]["messages"][0]["content"]


def test_llm_insufficient_evidence_becomes_abstention(rag):
    server, _ = stub_server("INSUFFICIENT_EVIDENCE")
    ans = rag.ask("How long should a passphrase be?", "llm", llm=llm_for(server))
    server.shutdown()
    assert ans.abstained and ans.closest


def test_llm_answer_without_valid_citation_is_rejected(rag):
    server, _ = stub_server("Probably 12 characters [99].")
    ans = rag.ask("How long should a passphrase be?", "llm", llm=llm_for(server))
    server.shutdown()
    assert ans.abstained


def test_llm_http_error_raises(rag):
    server, _ = stub_server("x", status=500)
    with pytest.raises(LLMError):
        rag.ask("How long should a passphrase be?", "llm", llm=llm_for(server))
    server.shutdown()


def test_llm_from_env(monkeypatch):
    for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"):
        monkeypatch.delenv(k, raising=False)
    assert LLMAnswerer.from_env() is None
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:1/v1/")
    monkeypatch.setenv("LLM_MODEL", "m")
    assert LLMAnswerer.from_env().base_url == "http://localhost:1/v1"
