"""The knowledge base on disk: one SQLite file with your passages, their vectors and a word index.

Search is hybrid: meaning (vector similarity) + exact words (SQLite FTS5, BM25), merged with
reciprocal rank fusion. Meaning finds paraphrases and other languages; words find names, codes
and rare terms that embeddings blur.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from smarkv import paths

MIN_SIMILARITY = 0.35  # below this a passage is unrelated (measured: related 0.4-0.8, unrelated 0.1-0.3)
CANDIDATES = 30
RRF_K = 60

SCHEMA = """
CREATE TABLE IF NOT EXISTS files (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    size INTEGER NOT NULL,
    chars INTEGER NOT NULL,
    added REAL NOT NULL,
    embed_model TEXT NOT NULL,
    text TEXT NOT NULL  -- full extracted text: later phases (training, flashcards) read it
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    file_id INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    text TEXT NOT NULL,
    vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS chunks_file ON chunks(file_id);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    text, content='chunks', content_rowid='id', tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


@dataclass
class FileInfo:
    id: int
    name: str
    sha256: str
    size: int
    chars: int
    chunks: int
    added: float
    embed_model: str


@dataclass
class Hit:
    chunk_id: int
    file_id: int
    file_name: str
    idx: int
    text: str
    similarity: float
    score: float


def default_path() -> Path:
    return paths.data_dir() / "knowledge.db"


class KnowledgeBase:
    def __init__(self, path: Path | None = None):
        self.path = path or default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)
        self._matrix: tuple[str, np.ndarray, np.ndarray] | None = None  # (model, ids, vectors)

    def close(self) -> None:
        with self.lock:
            self.db.close()

    # --- files ----------------------------------------------------------------------

    def find_by_hash(self, sha256: str) -> FileInfo | None:
        return next((f for f in self.files() if f.sha256 == sha256), None)

    def add(self, name: str, sha256: str, size: int, text: str, texts: list[str],
            vectors: list[list[float]], embed_model: str) -> FileInfo:
        if len(texts) != len(vectors):
            raise ValueError("one vector per passage")
        with self.lock, self.db:
            old = self.db.execute("SELECT id FROM files WHERE sha256 = ?", (sha256,)).fetchone()
            if old:  # same content again: replace (e.g. re-indexed with a new embedding model)
                self.db.execute("DELETE FROM chunks WHERE file_id = ?", (old[0],))
                self.db.execute("DELETE FROM files WHERE id = ?", (old[0],))
            cur = self.db.execute(
                "INSERT INTO files(name, sha256, size, chars, added, embed_model, text) VALUES (?,?,?,?,?,?,?)",
                (name, sha256, size, len(text), time.time(), embed_model, text))
            fid = cur.lastrowid
            self.db.executemany(
                "INSERT INTO chunks(file_id, idx, text, vec) VALUES (?,?,?,?)",
                [(fid, i, t, np.asarray(v, dtype=np.float32).tobytes()) for i, (t, v) in enumerate(zip(texts, vectors))])
            self._matrix = None
        return next(f for f in self.files() if f.id == fid)

    def remove(self, file_id: int) -> bool:
        with self.lock, self.db:
            self.db.execute("DELETE FROM chunks WHERE file_id = ?", (file_id,))
            n = self.db.execute("DELETE FROM files WHERE id = ?", (file_id,)).rowcount
            self._matrix = None
        return n > 0

    def files(self) -> list[FileInfo]:
        with self.lock:
            rows = self.db.execute(
                "SELECT f.id, f.name, f.sha256, f.size, f.chars, COUNT(c.id), f.added, f.embed_model "
                "FROM files f LEFT JOIN chunks c ON c.file_id = f.id GROUP BY f.id ORDER BY f.added DESC").fetchall()
        return [FileInfo(*r) for r in rows]

    def text(self, file_id: int) -> str | None:
        with self.lock:
            row = self.db.execute("SELECT text FROM files WHERE id = ?", (file_id,)).fetchone()
        return row[0] if row else None

    def count_chunks(self) -> int:
        with self.lock:
            return self.db.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]

    # --- search ---------------------------------------------------------------------

    def _vectors(self, embed_model: str) -> tuple[np.ndarray, np.ndarray]:
        """All vectors made by this embedding model, cached in memory (10k passages = 40MB)."""
        with self.lock:
            if self._matrix is None or self._matrix[0] != embed_model:
                rows = self.db.execute(
                    "SELECT c.id, c.vec FROM chunks c JOIN files f ON f.id = c.file_id "
                    "WHERE f.embed_model = ?", (embed_model,)).fetchall()
                ids = np.array([r[0] for r in rows], dtype=np.int64)
                mat = (np.vstack([np.frombuffer(r[1], dtype=np.float32) for r in rows])
                       if rows else np.zeros((0, 1), dtype=np.float32))
                self._matrix = (embed_model, ids, mat)
            return self._matrix[1], self._matrix[2]

    def _word_search(self, query: str) -> list[int]:
        words = [w for w in re.findall(r"\w+", query.lower()) if len(w) > 1][:24]
        if not words:
            return []
        match = " OR ".join(f'"{w}"' for w in words)  # quoted: user text can't inject FTS syntax
        with self.lock:
            try:
                rows = self.db.execute(
                    "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                    (match, CANDIDATES)).fetchall()
            except sqlite3.OperationalError:
                return []
        return [r[0] for r in rows]

    def search(self, query: str, query_vec: list[float], embed_model: str, k: int = 5,
               min_similarity: float = MIN_SIMILARITY) -> list[Hit]:
        ids, mat = self._vectors(embed_model)
        if len(ids) == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32)
        sims = mat @ q
        sim_of = dict(zip(ids.tolist(), sims.tolist()))
        by_meaning = ids[np.argsort(-sims)[:CANDIDATES]].tolist()
        by_words = [i for i in self._word_search(query) if i in sim_of]

        fused: dict[int, float] = {}
        for ranking in (by_meaning, by_words):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0) + 1 / (RRF_K + rank + 1)
        best = [cid for cid in sorted(fused, key=fused.get, reverse=True)
                if sim_of[cid] >= min_similarity][:k]
        if not best:
            return []
        with self.lock:
            rows = self.db.execute(
                f"SELECT c.id, c.file_id, f.name, c.idx, c.text FROM chunks c JOIN files f ON f.id = c.file_id "
                f"WHERE c.id IN ({','.join('?' * len(best))})", best).fetchall()
        by_id = {r[0]: r for r in rows}
        return [Hit(cid, by_id[cid][1], by_id[cid][2], by_id[cid][3], by_id[cid][4],
                    round(sim_of[cid], 3), round(fused[cid], 4)) for cid in best if cid in by_id]
