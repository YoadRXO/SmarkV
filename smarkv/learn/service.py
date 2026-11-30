"""Study actions shared by the CLI and the web app."""

from __future__ import annotations

from collections.abc import Callable, Iterator

from smarkv.engine import effort
from smarkv.kb.store import FileInfo, KnowledgeBase
from smarkv.learn import make
from smarkv.learn.store import LearnStore


class LearnError(ValueError):
    pass


def _file(kb: KnowledgeBase, file_id: int) -> FileInfo:
    f = next((f for f in kb.files() if f.id == file_id), None)
    if f is None:
        raise LearnError(f"No file with ID {file_id}. See your files with `smarkv kb list`.")
    return f


def _writer(gov):
    model, _ = gov.model_for(effort.LEVELS["normal"])  # the best installed model, without thinking
    return gov.ensure(model)


def make_cards(gov, kb: KnowledgeBase, store: LearnStore, file_id: int, passages: int = 10,
               cancel: Callable[[], bool] | None = None) -> Iterator[dict]:
    f = _file(kb, file_id)
    texts = make.passages(kb, file_id, passages)
    if not texts:
        raise LearnError(f"{f.name} has too little text to make cards from.")
    server = _writer(gov)
    for ev in make.make_cards(server, f.name, texts, cancel=cancel):
        if ev["event"] == "cards":
            added = store.add_cards(f.id, f.name, ev["cards"])
            yield {"event": "done", "file": f.name, "added": added, "made": len(ev["cards"])}
        else:
            yield ev
    gov.touch()


def make_quiz(gov, kb: KnowledgeBase, store: LearnStore, file_id: int, n: int = 8) -> dict:
    f = _file(kb, file_id)
    texts = make.passages(kb, file_id, max(2, min(8, n // 2)), seed=None)
    if not texts:
        raise LearnError(f"{f.name} has too little text for a quiz.")
    questions = make.make_quiz(_writer(gov), f.name, texts, n)
    gov.touch()
    if not questions:
        raise LearnError("The model didn't produce usable questions. Try again.")
    quiz_id = store.save_quiz(f.id, f.name, questions)
    return {"id": quiz_id, "file": f.name, "questions": public_questions(questions)}


def public_questions(questions: list[dict]) -> list[dict]:
    """What the page may see before answering: no answers, no explanations."""
    return [{"question": q["question"], "options": q["options"]} for q in questions]


def summary(gov, kb: KnowledgeBase, store: LearnStore, file_id: int,
            progress: Callable[[int, int], None] | None = None) -> dict:
    f = _file(kb, file_id)
    cached = store.summary(f.id, f.sha256)
    if cached:
        return {"file": f.name, "summary": cached, "cached": True}
    text = kb.text(f.id) or ""
    if len(text) < 200:
        raise LearnError(f"{f.name} is too short to summarize.")
    s = make.make_summary(_writer(gov), f.name, text, progress)
    gov.touch()
    store.save_summary(f.id, f.sha256, s)
    return {"file": f.name, "summary": s, "cached": False}
