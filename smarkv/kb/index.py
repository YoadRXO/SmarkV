"""Add files to the knowledge base, and find what's relevant to a question."""

from __future__ import annotations

import hashlib
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from smarkv.kb import chunk as chunker
from smarkv.kb import extract
from smarkv.kb.embedder import Embedder
from smarkv.kb.store import FileInfo, Hit, KnowledgeBase


@dataclass
class AddResult:
    file: FileInfo
    skipped: bool  # already in the knowledge base, nothing to do
    seconds: float


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def add_file(kb: KnowledgeBase, embedder: Embedder, path: Path, name: str | None = None,
             gpu: bool = False, progress: Callable[[int, int], None] | None = None) -> AddResult:
    """Extract, split, embed and store one file. Raises extract.ExtractError for unreadable files."""
    t0 = time.monotonic()
    name = name or path.name
    sha = file_hash(path)
    existing = kb.find_by_hash(sha)
    if existing and existing.embed_model == embedder.model_id:
        return AddResult(existing, True, time.monotonic() - t0)
    text = extract.extract(path)
    passages = chunker.chunk(text)
    # The file name gives the model context a lone passage lacks ("Chapter 3" of what?).
    vectors = embedder.embed_documents([f"{name}\n{p}" for p in passages], gpu=gpu, progress=progress)
    info = kb.add(name, sha, path.stat().st_size, text, passages, vectors, embedder.model_id)
    return AddResult(info, False, time.monotonic() - t0)


def expand(paths: Iterable[Path]) -> list[Path]:
    """Files to add: the given files, plus supported files inside given folders (recursively)."""
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out += sorted(f for f in p.rglob("*")
                          if f.is_file() and extract.supported(f) and not any(
                              part.startswith(".") for part in f.relative_to(p).parts))
        else:
            out.append(p)
    return out


def search(kb: KnowledgeBase, embedder: Embedder, query: str, k: int = 5) -> list[Hit]:
    if kb.count_chunks() == 0 or not embedder.available:  # empty: don't even start the embedder
        return []
    return kb.search(query, embedder.embed_query(query), embedder.model_id, k=k)
