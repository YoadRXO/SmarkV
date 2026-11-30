"""Distillation: the big brain teaches the small fast model.

1. The brain writes varied questions (self-instruct) on many topics, in English and Hebrew.
2. The brain answers them: the teacher's answers.
3. The fast model is fine-tuned on those answers (the same QLoRA pipeline as the Train button).
4. `smarkv research eval --personal` scores the student against the plain fast model.
Benchmark questions are filtered out so the score isn't contaminated.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path

from smarkv.engine import effort
from smarkv.engine.chat import SYSTEM_PROMPT
from smarkv.learn.make import json_array
from smarkv.research.evalset import ITEMS
from smarkv.train import data as train_data
from smarkv.train import personal

TOPICS = [
    ("everyday science (physics, chemistry, biology)", "English"),
    ("mental math and short word problems, with the working shown", "English"),
    ("Python programming: small functions, bugs, explanations", "English"),
    ("history and geography", "English"),
    ("logic puzzles and careful reasoning", "English"),
    ("personal finance and everyday money questions", "English"),
    ("writing help: rewriting, summarizing, emails", "English"),
    ("science and nature", "Hebrew"),
    ("arithmetic and word problems, with the working shown", "Hebrew"),
    ("everyday life, health basics and travel", "Hebrew"),
]
QUESTIONS_PROMPT = ("Write {n} varied, realistic questions that people ask an AI assistant about {topic}. "
                    "Mix easy and harder ones. Write them in {lang}. Reply with ONLY a JSON array of strings.")


def _eval_texts() -> set[str]:
    return {i.question.strip().lower() for i in ITEMS}


def make_dataset(gov, out: Path, per_topic: int = 6, cancel: Callable[[], bool] | None = None) -> Iterator[dict]:
    model, _ = gov.model_for(effort.LEVELS["normal"])
    server = gov.ensure(model)
    banned = _eval_texts()
    questions: list[str] = []
    for topic, lang in TOPICS:
        r = server.chat([{"role": "user", "content": QUESTIONS_PROMPT.format(n=per_topic, topic=topic, lang=lang)}],
                        thinking=False, max_tokens=1200, temperature=0.9)
        for q in json_array(r["content"]):
            q = str(q).strip()
            if 8 < len(q) < 500 and q.lower() not in banned and q not in questions:
                questions.append(q)
        yield {"event": "status", "text": f"{len(questions)} questions written"}
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    t0 = time.monotonic()
    with out.open("w", encoding="utf-8") as f:
        for i, q in enumerate(questions, 1):
            if cancel and cancel():
                break
            r = server.chat([{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
                            thinking=False, max_tokens=900, temperature=0.3)
            a = r["content"].strip()
            if a:
                f.write(json.dumps(train_data.example(q, a), ensure_ascii=False) + "\n")
                n += 1
            yield {"event": "data", "done": i, "total": len(questions), "examples": n,
                   "seconds": round(time.monotonic() - t0, 1)}
    yield {"event": "data_done", "examples": n, "file": str(out), "seconds": round(time.monotonic() - t0, 1)}


def run(gov, kb, per_topic: int = 6, epochs: float = 2.0, cancel=None) -> Iterator[dict]:
    out = personal.runs_dir() / time.strftime("distill-data-%Y%m%d-%H%M%S.jsonl")
    yield from make_dataset(gov, out, per_topic, cancel)
    # a student shouldn't replace the user's own personal model: registered, not activated
    yield from personal.run(gov, kb, data_file=out, epochs=epochs, cancel=cancel, name_prefix="distill",
                            activate=False)
