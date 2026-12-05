"""Get plain text out of a file. No network, no code execution: parsers only read."""

from __future__ import annotations

import html
import re
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

TEXT_SUFFIXES = {
    ".txt", ".md", ".markdown", ".rst", ".csv", ".tsv", ".json", ".yaml", ".yml", ".toml", ".ini",
    ".log", ".tex", ".srt", ".vtt",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp", ".cs", ".go", ".rs",
    ".rb", ".php", ".sh", ".sql", ".kt", ".swift", ".m", ".r", ".lua", ".css", ".scss",
}
SUPPORTED = TEXT_SUFFIXES | {".pdf", ".docx", ".html", ".htm"}
MAX_BYTES = 200 * 1024**2  # refuse absurdly large files instead of filling RAM


class ExtractError(ValueError):
    pass


def supported(path: Path) -> bool:
    return path.suffix.lower() in SUPPORTED


def extract(path: Path) -> str:
    """Plain text of a file. Raises ExtractError with a message a person can act on."""
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED:
        raise ExtractError(f"{path.name}: this file type isn't supported yet "
                           f"(supported: PDF, Word .docx, HTML, text, Markdown, code)")
    if path.stat().st_size > MAX_BYTES:
        raise ExtractError(f"{path.name}: file is larger than {MAX_BYTES // 1024**2}MB")
    try:
        if suffix == ".pdf":
            text = _pdf(path)
        elif suffix == ".docx":
            text = _docx(path)
        elif suffix in (".html", ".htm"):
            text = _html(_read_text(path))
        else:
            text = _read_text(path)
    except ExtractError:
        raise
    except Exception as e:  # broken/encrypted files: report, don't crash the app
        raise ExtractError(f"{path.name}: could not read it ({type(e).__name__}: {e})") from e
    # Code and text files keep their exact spacing: indentation is part of the meaning in Python, and edit_file
    # needs text copied exactly. (Squeezing spaces was meant for PDF/Word/HTML, where they are layout noise.)
    text = clean_plain(text) if suffix in TEXT_SUFFIXES else clean(text)
    if not text:
        raise ExtractError(f"{path.name}: no text found (a scanned PDF needs OCR, which isn't supported yet)")
    return text


def clean(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t ]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def clean_plain(text: str) -> str:
    """Line endings and NULs only; spaces and indentation untouched (blank lines at the start and end removed)."""
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    return text.strip("\n").rstrip()


def _read_text(path: Path) -> str:
    raw = path.read_bytes()
    for enc in ("utf-8-sig", "utf-16", "cp1255", "latin-1"):  # cp1255: old Hebrew Windows files
        try:
            text = raw.decode(enc)
        except UnicodeDecodeError:
            continue
        if enc == "utf-16" and not raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            continue  # utf-16 without a BOM decodes almost anything into garbage
        return text
    return raw.decode("utf-8", errors="replace")


def _pdf(path: Path) -> str:
    import logging

    from pypdf import PdfReader

    logging.getLogger("pypdf").setLevel(logging.ERROR)  # its repair warnings aren't the user's problem

    reader = PdfReader(str(path))
    if reader.is_encrypted:
        try:
            reader.decrypt("")
        except Exception as e:
            raise ExtractError(f"{path.name}: the PDF is password-protected") from e
    pages = []
    for page in reader.pages:
        try:
            pages.append(page.extract_text() or "")
        except Exception:
            pages.append("")  # one bad page shouldn't lose the whole document
    return "\n\n".join(pages)


W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _docx(path: Path) -> str:
    with zipfile.ZipFile(path) as z:
        info = z.getinfo("word/document.xml")
        if info.file_size > MAX_BYTES:
            raise ExtractError(f"{path.name}: document is too large")
        root = ElementTree.fromstring(z.read(info))
    paras = []
    for p in root.iter(f"{W}p"):
        parts = []
        for node in p.iter():
            if node.tag == f"{W}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{W}tab":
                parts.append("\t")
            elif node.tag in (f"{W}br", f"{W}cr"):
                parts.append("\n")
        paras.append("".join(parts))
    return "\n".join(paras)


class _HTMLText(HTMLParser):
    SKIP = {"script", "style", "noscript", "template", "svg"}
    BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section", "article",
             "header", "footer", "pre", "blockquote", "table", "ul", "ol"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.out: list[str] = []
        self.skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self.skip += 1
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_endtag(self, tag):
        if tag in self.SKIP:
            self.skip = max(0, self.skip - 1)
        elif tag in self.BLOCK:
            self.out.append("\n")

    def handle_data(self, data):
        if not self.skip:
            self.out.append(data)


def _html(text: str) -> str:
    p = _HTMLText()
    p.feed(text)
    p.close()
    return html.unescape("".join(p.out))
