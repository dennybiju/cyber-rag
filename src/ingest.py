"""Reading PDF, HTML and text files and splitting them into citable chunks."""
import re
from collections import Counter
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path

from pypdf import PdfReader

SUPPORTED = {".pdf", ".html", ".htm", ".txt", ".md"}
BULLETS = "•●▪◦■\uf0b7\u25aa"


@dataclass
class Document:
    name: str
    title: str
    parts: list  # [(locator, text)]


@dataclass
class Chunk:
    id: int
    doc: str
    title: str
    locator: str
    text: str


def clean(text):
    text = (text.replace("\u00a0", " ").replace("ﬁ", "fi").replace("ﬂ", "fl")
            .replace("\u2019", "'").replace("\u2018", "'"))
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    for bullet in BULLETS:
        text = text.replace(bullet, " • ")
    text = re.sub(r"[\x00-\x08\x0b-\x1f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def strip_repeated(pages):
    """Drop running headers, footers and page numbers that repeat on many pages."""
    if len(pages) < 4:
        return pages
    key = lambda line: re.sub(r"\d+", "#", line.strip())
    counts = Counter()
    for _, text in pages:
        counts.update({key(l) for l in text.splitlines() if 0 < len(l.strip()) < 100})
    limit = max(3, int(0.4 * len(pages)))
    junk = {k for k, c in counts.items() if c >= limit}
    return [(loc, "\n".join(l for l in text.splitlines() if key(l) not in junk))
            for loc, text in pages]


def read_pdf(path):
    reader = PdfReader(str(path))
    if reader.is_encrypted:
        reader.decrypt("")
    pages = []
    for number, page in enumerate(reader.pages, 1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        pages.append((f"p. {number}", text))
    return Path(path).stem.replace("_", " "), strip_repeated(pages)


class _Page(HTMLParser):
    SKIP = {"script", "style", "nav", "header", "footer", "aside", "noscript", "form", "svg",
            "button", "select"}
    BLOCK = {"p", "li", "h1", "h2", "h3", "h4", "h5", "h6", "td", "th", "pre", "blockquote",
             "dd", "dt", "div", "section", "article", "br", "tr", "ul", "ol"}

    def __init__(self):
        super().__init__()
        self.skip, self.buf, self.heading = 0, [], None
        self.title, self.in_title = "", False
        self.section, self.blocks = None, []  # blocks: (section heading, text)

    def flush(self):
        text = " ".join(self.buf).strip()
        self.buf = []
        if text:
            if self.heading:
                self.section = text
            self.blocks.append((self.section, text))

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self.in_title = True
        if tag in self.SKIP:
            self.skip += 1
        if tag in self.BLOCK:
            self.flush()
        if tag in {"h1", "h2", "h3", "h4"}:
            self.heading = tag

    def handle_endtag(self, tag):
        if tag == "title":
            self.in_title = False
        if tag in self.BLOCK:
            self.flush()
        if tag in {"h1", "h2", "h3", "h4"}:
            self.heading = None
        if tag in self.SKIP and self.skip:
            self.skip -= 1

    def handle_data(self, data):
        if self.in_title:
            self.title += data
        elif not self.skip:
            self.buf.append(data)


def read_html(path):
    parser = _Page()
    parser.feed(Path(path).read_text(encoding="utf-8", errors="replace"))
    parser.flush()
    sections = {}
    for heading, text in parser.blocks:
        sections.setdefault(heading, []).append(text)
    parts = [(f"section: {h}" if h else "page", " ".join(t)) for h, t in sections.items()]
    return clean(parser.title) or Path(path).stem.replace("_", " "), parts


def read_text(path):
    return Path(path).stem.replace("_", " "), [("text", Path(path).read_text(encoding="utf-8", errors="replace"))]


def load_corpus(folder, titles=None):
    """Return (documents, skipped files with the reason). `titles` maps file name to a display title."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder. See data/README.md.")
    docs, skipped = [], []
    for path in sorted(folder.iterdir()):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        try:
            reader = {".pdf": read_pdf, ".html": read_html, ".htm": read_html}.get(
                path.suffix.lower(), read_text)
            title, parts = reader(path)
        except Exception as error:
            skipped.append((path.name, f"unreadable: {type(error).__name__}"))
            continue
        if not any(len(clean(t).split()) >= 8 for _, t in parts):
            skipped.append((path.name, "no extractable text (scanned file?)"))
            continue
        docs.append(Document(path.name, (titles or {}).get(path.name, title), parts))
    if not docs:
        raise ValueError(f"No readable documents in {folder}")
    return docs, skipped


def sentences(text):
    pieces = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9“\"(\[•])|\s*•\s*", text)
    return [p.strip() for p in pieces if p and p.strip()]


def chunk_text(text, max_words=110, overlap_words=25):
    """Group sentences into chunks of about max_words, repeating a short overlap."""
    out, current, count = [], [], 0
    for sentence in sentences(clean(text)):
        words = sentence.split()
        if len(words) > max_words:  # one huge sentence: cut it into windows
            if current:
                out.append(" ".join(current))
                current, count = [], 0
            step = max(1, max_words - overlap_words)
            out += [" ".join(words[i:i + max_words]) for i in range(0, len(words), step)]
            continue
        if current and count + len(words) > max_words:
            out.append(" ".join(current))
            carry, n = [], 0
            for prev in reversed(current):
                w = len(prev.split())
                if n + w > overlap_words:
                    break
                carry.insert(0, prev)
                n += w
            current, count = carry, n
        current.append(sentence)
        count += len(words)
    if current:
        out.append(" ".join(current))
    return [c for c in out if len(c.split()) >= 8]


def make_chunks(docs, max_words=110, overlap_words=25):
    chunks = []
    for doc in docs:
        for locator, text in doc.parts:
            for piece in chunk_text(text, max_words, overlap_words):
                chunks.append(Chunk(len(chunks), doc.name, doc.title, locator, piece))
    return chunks
