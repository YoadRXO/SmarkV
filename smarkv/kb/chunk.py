"""Split a document into passages that are small enough to search well and to quote.

Passages follow the text's own structure: paragraphs first, then sentences, and only cut a
sentence when it is longer than a whole passage. Neighbouring passages overlap a little so
an answer that sits on a boundary is still found whole.
"""

from __future__ import annotations

import re

TARGET_CHARS = 1200   # ~250-300 English words, ~300 tokens
OVERLAP_CHARS = 200

_SENTENCE_END = re.compile(r"(?<=[.!?。！？])\s+|\n")


def _pieces(text: str, limit: int) -> list[str]:
    """Paragraphs, or sentences of paragraphs that are too long, or hard cuts as a last resort."""
    out = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if len(para) <= limit:
            out.append(para)
            continue
        for sent in _SENTENCE_END.split(para):
            sent = sent.strip()
            while len(sent) > limit:
                cut = sent.rfind(" ", 0, limit)
                cut = cut if cut > limit // 2 else limit
                out.append(sent[:cut].strip())
                sent = sent[cut:].strip()
            if sent:
                out.append(sent)
    return out


def _tail(pieces: list[str], budget: int) -> list[str]:
    """The end of a passage, at most `budget` characters, to repeat at the start of the next one:
    whole pieces when they fit, otherwise the end of the last piece cut at a sentence/word start."""
    if budget <= 0:
        return []
    tail: list[str] = []
    used = 0
    for p in reversed(pieces):
        if used + len(p) + 1 > budget:
            break
        tail.insert(0, p)
        used += len(p) + 1
    if tail:
        return tail
    last = pieces[-1][-budget:]
    for sep in (". ", "? ", "! ", " "):
        i = last.find(sep)
        if 0 <= i < len(last) - 1:
            return [last[i + len(sep):].strip()] if last[i + len(sep):].strip() else []
    return []


def chunk(text: str, target: int = TARGET_CHARS, overlap: int = OVERLAP_CHARS) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    size = 0
    for piece in _pieces(text, target):
        if cur and size + len(piece) + 1 > target:
            chunks.append("\n".join(cur))
            tail = _tail(cur, min(overlap, target - len(piece) - 1))
            cur, size = tail, sum(len(t) + 1 for t in tail)
        cur.append(piece)
        size += len(piece) + 1
    if cur:  # always holds at least one new piece: a flush is always followed by an append
        chunks.append("\n".join(cur))
    return chunks
