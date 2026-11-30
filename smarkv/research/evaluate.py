"""Run the built-in benchmark against one setup (a level, the personal model, ...) and record the result.

Results go to ~/.smarkv/research/evals.jsonl, so setups can be compared over time:
accuracy per category, speed (words/sec), time per question.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

from smarkv import paths
from smarkv.engine import chat
from smarkv.research.evalset import CATEGORIES, ITEMS, Item, check
from smarkv.tools.sandbox import run_python


@dataclass
class ItemResult:
    id: str
    category: str
    correct: bool
    seconds: float
    tokens_per_sec: float
    answer: str


def results_file():
    return paths.home() / "research" / "evals.jsonl"


def run(gov, level: str = "normal", personal: bool = False, items: list[Item] | None = None,
        label: str = "", on_item: Callable[[ItemResult], None] | None = None) -> dict:
    items = items or ITEMS
    out: list[ItemResult] = []
    for it in items:
        t0 = time.monotonic()
        answer, tps, err = [], 0.0, ""
        for ev in chat.run(gov, [{"role": "user", "content": it.question}], level, personal=personal):
            if ev["type"] == "content":
                answer.append(ev["text"])
            elif ev["type"] == "stats":
                tps = ev.get("tokens_per_sec", 0.0)
            elif ev["type"] == "error":
                err = ev["text"]
        text = "".join(answer) or err
        r = ItemResult(it.id, it.category, bool(answer) and check(it, text, run_python),
                       round(time.monotonic() - t0, 2), tps, text[-800:])
        out.append(r)
        if on_item:
            on_item(r)
    return summarize(out, label or (f"personal" if personal else level))


def summarize(results: list[ItemResult], label: str) -> dict:
    by_cat = {}
    for c in CATEGORIES:
        rs = [r for r in results if r.category == c]
        if rs:
            by_cat[c] = round(sum(r.correct for r in rs) / len(rs), 3)
    speeds = [r.tokens_per_sec for r in results if r.tokens_per_sec]
    summary = {
        "label": label, "time": time.strftime("%Y-%m-%d %H:%M"),
        "accuracy": round(sum(r.correct for r in results) / max(1, len(results)), 3),
        "by_category": by_cat, "items": len(results),
        "avg_seconds": round(sum(r.seconds for r in results) / max(1, len(results)), 2),
        "avg_tokens_per_sec": round(sum(speeds) / len(speeds), 1) if speeds else 0.0,
        "results": [asdict(r) for r in results],
    }
    f = results_file()
    f.parent.mkdir(parents=True, exist_ok=True)
    with f.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return summary


def history() -> Iterator[dict]:
    f = results_file()
    if f.exists():
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                yield json.loads(line)
