"""The brain turns your files into study material: flashcards, quizzes and summaries.

Everything is written in the file's own language, and grounded in its text (the model is given the
passage, never asked to recall it).
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterator

from smarkv.kb.store import KnowledgeBase

CARDS_PROMPT = """Make {n} flashcards for studying this passage from "{name}".
- front: one clear question or term; back: the answer, short (one or two sentences)
- one idea per card; the important ideas, not trivia
- same language as the passage; don't refer to "the passage"
Reply with ONLY a JSON array: [{{"front": "...", "back": "..."}}]

Passage:
\"\"\"
{text}
\"\"\""""

QUIZ_PROMPT = """Write {n} multiple-choice questions that test understanding of this passage from "{name}".
- 4 options each, exactly one correct; wrong options must be plausible
- "answer" is the index (0-3) of the correct option; vary its position
- "explanation": one sentence on why it's right
- same language as the passage
Reply with ONLY a JSON array:
[{{"question": "...", "options": ["...", "...", "...", "..."], "answer": 0, "explanation": "..."}}]

Passage:
\"\"\"
{text}
\"\"\""""

SUMMARY_PART_PROMPT = """Summarize this part of "{name}" as 3-6 bullet points with the key facts, terms and ideas.
Same language as the text. Only the bullets.

\"\"\"
{text}
\"\"\""""

SUMMARY_FINAL_PROMPT = """Here are notes on the parts of "{name}", in order.
Write a study summary of the whole document: a 2-3 sentence overview, then "Key points" as bullets
(at most 12), then "Terms to know" with short definitions if there are any. Same language as the notes.
Use Markdown.

{notes}"""

PART_CHARS = 6000  # text per summary step (fits the model's context comfortably)


def json_array(reply: str) -> list:
    m = re.search(r"\[.*\]", reply, re.S)
    if not m:
        return []
    try:
        v = json.loads(m.group(0))
    except ValueError:
        return []
    return v if isinstance(v, list) else []


def passages(kb: KnowledgeBase, file_id: int, limit: int, seed: int = 11) -> list[str]:
    with kb.lock:
        rows = kb.db.execute("SELECT text FROM chunks WHERE file_id = ? ORDER BY idx", (file_id,)).fetchall()
    texts = [r[0] for r in rows if len(r[0]) >= 150]
    if len(texts) <= limit:
        return texts
    rng = random.Random(seed)
    picked = sorted(rng.sample(range(len(texts)), limit))  # spread over the file, kept in order
    return [texts[i] for i in picked]


def _ask(server, prompt: str, max_tokens: int = 1500) -> str:
    return server.chat([{"role": "user", "content": prompt}], thinking=False, max_tokens=max_tokens,
                       temperature=0.5)["content"]


def make_cards(server, name: str, texts: list[str], per_passage: int = 4,
               cancel: Callable[[], bool] | None = None) -> Iterator[dict]:
    """Yields {"event": "progress", ...} and finally {"event": "cards", "cards": [(front, back, source)]}."""
    cards: list[tuple[str, str, str]] = []
    for i, text in enumerate(texts, 1):
        if cancel and cancel():
            break
        for it in json_array(_ask(server, CARDS_PROMPT.format(n=per_passage, name=name, text=text))):
            if isinstance(it, dict):
                f, b = str(it.get("front", "")).strip(), str(it.get("back", "")).strip()
                if len(f) > 2 and len(b) > 1:
                    cards.append((f, b, text[:400]))
        yield {"event": "progress", "done": i, "total": len(texts), "items": len(cards)}
    yield {"event": "cards", "cards": cards}


def valid_question(it) -> dict | None:
    if not isinstance(it, dict):
        return None
    opts = it.get("options")
    ans = it.get("answer")
    if isinstance(ans, str) and ans.strip().isdigit():
        ans = int(ans.strip())
    if (not isinstance(opts, list) or len(opts) != 4 or not isinstance(ans, int) or not 0 <= ans < 4
            or not str(it.get("question", "")).strip()):
        return None
    opts = [str(o).strip() for o in opts]
    if len(set(o.lower() for o in opts)) < 4 or not all(opts):
        return None
    return {"question": str(it["question"]).strip(), "options": opts, "answer": ans,
            "explanation": str(it.get("explanation", "")).strip()}


def make_quiz(server, name: str, texts: list[str], n: int = 8, seed: int | None = None) -> list[dict]:
    """About n questions spread over the given passages, options shuffled so the answer isn't always A."""
    rng = random.Random(seed)
    per = max(1, -(-n // max(1, len(texts))))
    out: list[dict] = []
    for text in texts:
        for it in json_array(_ask(server, QUIZ_PROMPT.format(n=per, name=name, text=text))):
            q = valid_question(it)
            if q:
                correct = q["options"][q["answer"]]
                rng.shuffle(q["options"])
                q["answer"] = q["options"].index(correct)
                out.append(q)
        if len(out) >= n:
            break
    return out[:n]


def make_summary(server, name: str, full_text: str, progress: Callable[[int, int], None] | None = None) -> str:
    """Map-reduce: notes per part, then one study summary from the notes."""
    parts = [full_text[i:i + PART_CHARS] for i in range(0, len(full_text), PART_CHARS)] or [""]
    if len(parts) > 24:  # very long documents: sample parts evenly, keep the order
        step = len(parts) / 24
        parts = [parts[int(i * step)] for i in range(24)]
    notes = []
    for i, p in enumerate(parts, 1):
        notes.append(_ask(server, SUMMARY_PART_PROMPT.format(name=name, text=p), 600).strip())
        if progress:
            progress(i, len(parts) + 1)
    final = _ask(server, SUMMARY_FINAL_PROMPT.format(name=name, notes="\n\n".join(notes)), 1500).strip()
    if progress:
        progress(len(parts) + 1, len(parts) + 1)
    return final
