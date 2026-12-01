"""Make training examples from your files: the main brain reads passages and writes question/answer
pairs, in the passage's own language. The result is a plain JSONL file you can read and edit before
training (one {"messages": [...]} per line).
"""

from __future__ import annotations

import json
import random
import re
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from smarkv.engine.chat import SOURCES_PROMPT, SYSTEM_PROMPT
from smarkv.kb.store import KnowledgeBase

QA_PROMPT = """Below is a passage from the user's own files ("{name}").

Write {n} question-and-answer pairs that teach this material:
- questions a real person studying or working with this text would ask, varied (facts, "why", "how", examples)
- answers that are correct according to the passage, clear and complete, 1-5 sentences
- write in the same language as the passage
- don't mention "the passage" or "the text"; answer as an expert would

Reply with ONLY a JSON array, like: [{{"q": "...", "a": "..."}}]

Passage:
\"\"\"
{text}
\"\"\""""

MIN_PASSAGE_CHARS = 200


def pick_passages(kb: KnowledgeBase, file_ids: list[int] | None, limit: int, seed: int = 7) -> list[tuple[str, str]]:
    """(file name, passage) pairs, spread evenly over the chosen files."""
    with kb.lock:
        rows = kb.db.execute(
            "SELECT f.id, f.name, c.text FROM chunks c JOIN files f ON f.id = c.file_id ORDER BY f.id, c.idx"
        ).fetchall()
    per_file: dict[int, list[tuple[str, str]]] = {}
    for fid, name, text in rows:
        if (file_ids is None or fid in file_ids) and len(text) >= MIN_PASSAGE_CHARS:
            per_file.setdefault(fid, []).append((name, text))
    rng = random.Random(seed)
    for lst in per_file.values():
        rng.shuffle(lst)
    out: list[tuple[str, str]] = []
    while len(out) < limit and any(per_file.values()):  # round-robin over files
        for lst in per_file.values():
            if lst and len(out) < limit:
                out.append(lst.pop())
    return out


_LOOSE_PAIR = re.compile(r'"q"\s*:\s*"(.*?)"\s*,\s*"a"\s*:\s*"(.*?)"\s*}', re.S)


def parse_pairs(reply: str) -> list[tuple[str, str]]:
    """The JSON array from a model reply, tolerating code fences and chatter around it."""
    m = re.search(r"\[.*\]", reply, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except ValueError:
        # Hebrew writes " inside words (ק"מ, צה"ל) and around names, which models often leave unescaped and which
        # breaks the JSON: read the pairs by their keys instead of dropping the whole reply.
        items = [{"q": q, "a": a} for q, a in _LOOSE_PAIR.findall(m.group(0))]
    out = []
    for it in items if isinstance(items, list) else []:
        if isinstance(it, dict):
            q, a = str(it.get("q", "")).strip(), str(it.get("a", "")).strip()
            if len(q) > 5 and len(a) > 5:
                out.append((q, a))
    return out


def example(q: str, a: str, source: tuple[str, str] | None = None) -> dict:
    """One training conversation, framed exactly like a real chat. With `source` (file name, passage)
    the passage is given the way file search gives it, and the answer cites it: the model learns to
    rely on, and cite, the passages it's shown instead of answering from memory."""
    system = SYSTEM_PROMPT
    if source:
        system += SOURCES_PROMPT.format(sources=f"[1] (from {source[0]})\n{source[1]}")
        a = a.rstrip() + " [1]"
    return {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": q}, {"role": "assistant", "content": a}]}


def generate(server, passages: list[tuple[str, str]], out: Path, per_passage: int = 3,
             cancel: Callable[[], bool] | None = None) -> Iterator[dict]:
    """Ask the model for Q&A pairs about each passage; write them to `out` as they arrive.
    Yields {"event": "data", "done", "total", "examples"} progress and a final {"event": "data_done", ...}."""
    t0 = time.monotonic()
    out.parent.mkdir(parents=True, exist_ok=True)

    def one(item: tuple[str, str]) -> list[tuple[str, str]]:
        if cancel and cancel():
            return []
        name, text = item
        r = server.chat([{"role": "user", "content": QA_PROMPT.format(name=name, n=per_passage, text=text)}],
                        thinking=False, max_tokens=max(1200, 300 * per_passage), temperature=0.7)
        return parse_pairs(r["content"])

    count = 0
    seen: set[str] = set()
    # One passage at a time: on the MoE brain two parallel requests are slower in total
    # (measured 13.8 vs 18.7 tok/s), since each sequence pulls in its own experts on the CPU.
    with out.open("w", encoding="utf-8") as f:
        for i, pairs in enumerate(map(one, passages), 1):
            for q, a in pairs:
                if q.lower() in seen:
                    continue
                seen.add(q.lower())
                # every other example comes with its passage, as file search would give it
                source = passages[i - 1] if count % 2 == 0 else None
                f.write(json.dumps(example(q, a, source), ensure_ascii=False) + "\n")
                count += 1
            f.flush()
            yield {"event": "data", "done": i, "total": len(passages), "examples": count,
                   "seconds": round(time.monotonic() - t0, 1)}
            if cancel and cancel():
                break
    yield {"event": "data_done", "examples": count, "file": str(out), "seconds": round(time.monotonic() - t0, 1)}


def count_examples(path: Path) -> int:
    n = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            msgs = json.loads(line)["messages"]  # raises on a broken line: better now than mid-training
            if not any(m.get("role") == "assistant" and m.get("content") for m in msgs):
                raise ValueError("an example has no answer")
            n += 1
    return n
