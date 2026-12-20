from src.ingest import (chunk_text, clean, load_corpus, make_chunks, read_html, read_pdf,
                        read_text, sentences, strip_repeated)


def test_clean_fixes_ligatures_hyphens_bullets_and_space():
    assert clean("of\ufb01ce  pass-\nword \u2022 tip\u00a0here") == "office password • tip here"


def test_strip_repeated_removes_headers_footers_and_numbers():
    pages = [(f"p. {n}", f"Security Guide 2024\nunique words {chr(96 + n) * 5} appear only here\nPage {n}") for n in range(1, 6)]
    out = strip_repeated(pages)
    assert all("Security Guide" not in t and "Page" not in t for _, t in out)
    assert "ccccc" in out[2][1]


def test_strip_repeated_leaves_short_documents_alone():
    pages = [("p. 1", "Header\nbody"), ("p. 2", "Header\nbody")]
    assert strip_repeated(pages) == pages


def test_read_pdf_pages_and_locators(docs_dir):
    title, parts = read_pdf(docs_dir / "guide.pdf")
    assert title == "guide"
    assert [loc for loc, _ in parts] == ["p. 1", "p. 2", "p. 3", "p. 4"]
    assert "passphrase" in parts[0][1]
    assert all("Security Guide 2024" not in t for _, t in parts)


def test_read_html_skips_nav_and_script_and_uses_headings(docs_dir):
    title, parts = read_html(docs_dir / "tips.html")
    assert title == "Online Tips"
    text = " ".join(t for _, t in parts)
    assert "VPN" in text and "secret" not in text and "Contact" not in text
    assert any("Public wifi" in loc for loc, _ in parts)


def test_read_text(docs_dir):
    title, parts = read_text(docs_dir / "notes.txt")
    assert title == "notes" and "privacy settings" in parts[0][1]


def test_load_corpus_ignores_unsupported_and_reports_unreadable(docs_dir):
    (docs_dir / "broken.pdf").write_bytes(b"not a pdf")
    docs, skipped = load_corpus(docs_dir)
    assert {d.name for d in docs} == {"guide.pdf", "tips.html", "notes.txt"}
    assert [name for name, _ in skipped] == ["broken.pdf"]


def test_load_corpus_errors(tmp_path):
    import pytest
    with pytest.raises(FileNotFoundError):
        load_corpus(tmp_path / "missing")
    with pytest.raises(ValueError):
        load_corpus(tmp_path)


def test_sentences_split():
    assert sentences("One thing. Another thing! Third?") == ["One thing.", "Another thing!", "Third?"]


def test_chunk_size_and_overlap():
    text = " ".join(f"Sentence number {i} says something useful here." for i in range(60))
    chunks = chunk_text(text, 50, 10)
    assert len(chunks) > 3
    assert all(len(c.split()) <= 60 for c in chunks)
    assert set(chunks[0].split()) & set(chunks[1].split())


def test_chunks_never_cross_pages(docs_dir):
    docs, _ = load_corpus(docs_dir)
    chunks = make_chunks(docs)
    by_page = {c.locator for c in chunks if c.doc == "guide.pdf"}
    assert by_page <= {"p. 1", "p. 2", "p. 3", "p. 4"}
    assert [c.id for c in chunks] == list(range(len(chunks)))
