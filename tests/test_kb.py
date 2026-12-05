"""Knowledge base: extraction, chunking, storage, hybrid search, chat + web wiring (no real model)."""

import hashlib
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from smarkv.engine import chat
from smarkv.kb import chunk, extract, index
from smarkv.kb.store import KnowledgeBase

# --- extraction -------------------------------------------------------------------------


def test_text_and_hebrew_legacy_encoding(tmp_path):
    (tmp_path / "a.txt").write_text("hello\r\n\r\n\r\n\r\nworld   x", encoding="utf-8")
    assert extract.extract(tmp_path / "a.txt") == "hello\n\n\n\nworld   x", "text files keep their exact spacing"
    (tmp_path / "he.txt").write_bytes("שלום עולם".encode("cp1255"))
    assert extract.extract(tmp_path / "he.txt") == "שלום עולם"


def test_html_drops_scripts_and_styles(tmp_path):
    (tmp_path / "p.html").write_text(
        "<html><head><style>.a{}</style><script>alert(1)</script></head>"
        "<body><h1>Title</h1><p>Fish &amp; chips</p></body></html>")
    text = extract.extract(tmp_path / "p.html")
    assert "alert" not in text and ".a{}" not in text
    assert text == "Title\n\nFish & chips"


def test_docx(tmp_path):
    w = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    xml = (f'<w:document {w}><w:body>'
           '<w:p><w:r><w:t>First </w:t></w:r><w:r><w:t>paragraph</w:t></w:r></w:p>'
           '<w:p><w:r><w:t>Second</w:t><w:tab/><w:t>one</w:t></w:r></w:p>'
           '</w:body></w:document>')
    with zipfile.ZipFile(tmp_path / "d.docx", "w") as z:
        z.writestr("word/document.xml", xml)
    assert extract.extract(tmp_path / "d.docx") == "First paragraph\nSecond one"


def _tiny_pdf(text: str) -> bytes:
    """A minimal valid one-page PDF with a line of text (Helvetica)."""
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    out, offsets = b"%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return out


def test_pdf(tmp_path):
    (tmp_path / "f.pdf").write_bytes(_tiny_pdf("The launch date is March 12"))
    assert "launch date is March 12" in extract.extract(tmp_path / "f.pdf")


def test_unreadable_files_give_clear_errors(tmp_path):
    (tmp_path / "x.png").write_bytes(b"\x89PNG")
    with pytest.raises(extract.ExtractError, match="isn't supported"):
        extract.extract(tmp_path / "x.png")
    (tmp_path / "broken.pdf").write_bytes(b"not a pdf")
    with pytest.raises(extract.ExtractError, match="broken.pdf"):
        extract.extract(tmp_path / "broken.pdf")
    (tmp_path / "empty.md").write_text("  \n\n ")
    with pytest.raises(extract.ExtractError, match="no text"):
        extract.extract(tmp_path / "empty.md")


# --- chunking ---------------------------------------------------------------------------


def test_short_text_is_one_chunk():
    assert chunk.chunk("one paragraph.\n\ntwo paragraph.") == ["one paragraph.\ntwo paragraph."]


def test_chunks_respect_size_overlap_and_lose_nothing():
    paras = [f"Paragraph {i}. " + "word " * 40 for i in range(30)]
    chunks = chunk.chunk("\n\n".join(paras), target=600, overlap=150)
    assert len(chunks) > 5
    assert all(len(c) <= 600 for c in chunks)
    for p in paras:  # every paragraph survives somewhere
        assert any(p.strip() in c for c in chunks)
    # neighbours overlap: the start of each chunk appears at the end of the previous one
    assert sum(c.split("\n")[0] in prev for prev, c in zip(chunks, chunks[1:])) >= len(chunks) // 2


def test_giant_sentence_is_cut():
    chunks = chunk.chunk("x" * 5000, target=1000)
    assert all(len(c) <= 1000 for c in chunks) and "".join(chunks) == "x" * 5000


# --- store + hybrid search ------------------------------------------------------------------

DIM = 8


def vec(*hot: int) -> list[float]:
    v = np.zeros(DIM, dtype=np.float32)
    v[list(hot)] = 1
    return (v / np.linalg.norm(v)).tolist()


def test_store_add_search_remove(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    f = kb.add("wifi.md", "h1", 10, "full text", ["wifi password is otter", "parking on level 2"],
               [vec(0), vec(1)], "emb")
    assert f.chunks == 2 and kb.text(f.id) == "full text"
    hits = kb.search("password?", vec(0), "emb")
    assert hits[0].text == "wifi password is otter" and hits[0].similarity == pytest.approx(1)
    assert all(h.text != "parking on level 2" for h in hits), "unrelated passage filtered out"
    assert kb.search("x", vec(0), "other-model") == [], "vectors of another model are not compared"
    assert kb.remove(f.id) and kb.files() == [] and kb.count_chunks() == 0
    assert kb.search("password", vec(0), "emb") == []


def test_word_search_rescues_exact_terms(tmp_path):
    """Two passages equally close in meaning: the one containing the exact rare word ranks first."""
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.add("a", "h1", 1, "t", ["router manual general text", "error code ZX-9041 means overheating"],
           [vec(0, 1), vec(0, 1)], "emb")
    hits = kb.search("what does ZX-9041 mean", vec(0, 1), "emb")
    assert hits[0].text.startswith("error code ZX-9041")


def test_word_search_ignores_fts_syntax(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.add("a", "h1", 1, "t", ["hello"], [vec(0)], "emb")
    for q in ['"', "NEAR(", "a* OR -b AND", "))", ""]:
        kb.search(q, vec(0), "emb")  # must not raise


def test_same_content_replaces_old_entry(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.add("a", "same", 1, "t", ["one"], [vec(0)], "old-model")
    kb.add("a", "same", 1, "t", ["one", "two"], [vec(0), vec(1)], "new-model")
    assert len(kb.files()) == 1 and kb.files()[0].chunks == 2


# --- indexing with a fake embedder --------------------------------------------------------


class FakeEmbedder:
    available = True
    model_id = "fake-emb"
    WORDS = ["wifi", "parking", "coffee", "launch", "router", "budget", "engineer", "cat"]

    def __init__(self):
        self.doc_calls = 0
        self.gpu_used = None

    def _vec(self, text):
        v = np.array([text.lower().count(w) for w in self.WORDS], dtype=np.float32) + 0.01
        return (v / np.linalg.norm(v)).tolist()

    def embed_documents(self, texts, gpu=False, progress=None):
        self.doc_calls += 1
        self.gpu_used = gpu
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


def test_add_file_skips_known_content(tmp_path):
    kb, emb = KnowledgeBase(tmp_path / "kb.db"), FakeEmbedder()
    p = tmp_path / "notes.md"
    p.write_text("The wifi password is otter.\n\nParking is on level 2.")
    r1 = index.add_file(kb, emb, p, gpu=True)
    assert not r1.skipped and r1.file.sha256 == hashlib.sha256(p.read_bytes()).hexdigest()
    assert emb.gpu_used is True
    r2 = index.add_file(kb, emb, p)
    assert r2.skipped and emb.doc_calls == 1


def test_expand_folders_skips_hidden_and_unsupported(tmp_path):
    (tmp_path / "d" / ".git").mkdir(parents=True)
    (tmp_path / "d" / "a.md").write_text("x")
    (tmp_path / "d" / "b.png").write_bytes(b"x")
    (tmp_path / "d" / ".git" / "c.txt").write_text("x")
    assert [p.name for p in index.expand([tmp_path / "d"])] == ["a.md"]


def test_search_on_empty_kb_never_starts_embedder(tmp_path):
    class Boom(FakeEmbedder):
        def embed_query(self, text):
            raise AssertionError("embedder used on an empty knowledge base")
    assert index.search(KnowledgeBase(tmp_path / "kb.db"), Boom(), "hi") == []


# --- chat wiring --------------------------------------------------------------------------


def _chat_with_kb(tmp_path, question, history=None):
    from test_chat_flow import FakeGov

    kb, emb = KnowledgeBase(tmp_path / "kb.db"), FakeEmbedder()
    p = tmp_path / "f.md"
    p.write_text("Project launch is on March 12. The budget is 4 million.")
    index.add_file(kb, emb, p)
    gov = FakeGov()
    gov.embedder = emb
    msgs = (history or []) + [{"role": "user", "content": question}]
    return list(chat.run(gov, msgs, "normal", kb=kb)), gov


def test_chat_cites_sources_from_files(tmp_path):
    evs, gov = _chat_with_kb(tmp_path, "when is the launch?")
    src = next(e for e in evs if e["type"] == "sources")
    assert src["items"][0]["file"] == "f.md" and src["items"][0]["n"] == 1
    system = gov.server.last_msgs[0]["content"]
    assert "[1] (from f.md)" in system and "March 12" in system


def test_chat_without_relevant_files_adds_nothing(tmp_path):
    evs, gov = _chat_with_kb(tmp_path, "tell me about my cat")
    assert not any(e["type"] == "sources" for e in evs)
    assert "Excerpts" not in gov.server.last_msgs[0]["content"]


def test_short_follow_up_searches_with_previous_question():
    msgs = [{"role": "user", "content": "what is the project budget?"},
            {"role": "assistant", "content": "4 million"},
            {"role": "user", "content": "and the launch?"}]
    q = chat._retrieval_query(msgs)
    assert "budget" in q and "launch" in q


def test_search_failure_does_not_block_the_answer(tmp_path):
    from test_chat_flow import FakeGov

    class Broken(FakeEmbedder):
        def embed_query(self, text):
            raise RuntimeError("embedder crashed")
    kb = KnowledgeBase(tmp_path / "kb.db")
    kb.add("a", "h", 1, "t", ["x"], [[1.0] + [0.0] * 7], "fake-emb")
    gov = FakeGov()
    gov.embedder = Broken()
    evs = list(chat.run(gov, [{"role": "user", "content": "hi there"}], "normal", kb=kb))
    assert any(e["type"] == "status" and "Couldn't search" in e["text"] for e in evs)
    assert "".join(e.get("text", "") for e in evs if e["type"] == "content") == "Hello world"


# --- web endpoints ------------------------------------------------------------------------


def test_web_files_upload_list_delete(monkeypatch, tmp_path):
    from contextlib import contextmanager

    from test_chat_flow import FakeGov

    from smarkv.web import app as web

    fake = FakeGov()
    fake.embedder = FakeEmbedder()
    fake.stats = lambda: None

    @contextmanager
    def indexing():
        yield False
    fake.indexing = indexing
    with TestClient(web.app) as client:
        monkeypatch.setattr(web, "gov", fake)
        r = client.post("/api/files", files=[
            ("files", ("../../evil/notes.md", b"The wifi password is otter.", "text/markdown")),
            ("files", ("pic.png", b"\x89PNG", "image/png"))])
        assert r.status_code == 200
        res = r.json()["results"]
        assert res[0]["ok"] and res[0]["name"] == "notes.md", "client path stripped"
        assert not res[1]["ok"] and "supported" in res[1]["error"]

        files = client.get("/api/files").json()["files"]
        assert [f["name"] for f in files] == ["notes.md"]

        r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "wifi password?"}]})
        evs = [json.loads(l[6:]) for l in r.text.split("\n\n") if l.startswith("data: ")]
        assert any(e["type"] == "sources" for e in evs)
        r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "wifi password?"}],
                                           "use_files": False})
        assert '"sources"' not in r.text

        assert client.delete(f"/api/files/{files[0]['id']}").json() == {"ok": True}
        assert client.delete(f"/api/files/{files[0]['id']}").status_code == 404
        assert client.get("/api/files").json()["files"] == []
