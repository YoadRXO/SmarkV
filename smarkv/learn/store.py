"""What you're learning, on disk: cards and their schedule, every review, quizzes and summaries."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from smarkv import paths
from smarkv.learn import srs

SCHEMA = """
CREATE TABLE IF NOT EXISTS cards (
    id INTEGER PRIMARY KEY,
    file_id INTEGER, file_name TEXT NOT NULL,
    front TEXT NOT NULL, back TEXT NOT NULL, source TEXT NOT NULL DEFAULT '',
    created REAL NOT NULL,
    interval REAL NOT NULL DEFAULT 0, ease REAL NOT NULL DEFAULT 2.5,
    reps INTEGER NOT NULL DEFAULT 0, lapses INTEGER NOT NULL DEFAULT 0,
    due REAL NOT NULL, last_review REAL, suspended INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS cards_due ON cards(suspended, due);
CREATE UNIQUE INDEX IF NOT EXISTS cards_unique ON cards(file_id, front);
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY, card_id INTEGER NOT NULL REFERENCES cards(id) ON DELETE CASCADE,
    ts REAL NOT NULL, rating INTEGER NOT NULL, was_learned INTEGER NOT NULL,
    interval_before REAL NOT NULL, interval_after REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS reviews_ts ON reviews(ts);
CREATE TABLE IF NOT EXISTS quizzes (
    id INTEGER PRIMARY KEY, file_id INTEGER, file_name TEXT NOT NULL, created REAL NOT NULL,
    questions TEXT NOT NULL, score INTEGER, total INTEGER NOT NULL, finished REAL
);
CREATE TABLE IF NOT EXISTS summaries (
    file_id INTEGER NOT NULL, sha256 TEXT NOT NULL, text TEXT NOT NULL, created REAL NOT NULL,
    PRIMARY KEY (file_id, sha256)
);
"""


@dataclass
class Card:
    id: int
    file_id: int | None
    file_name: str
    front: str
    back: str
    source: str
    interval: float
    ease: float
    reps: int
    lapses: int
    due: float

    @property
    def state(self) -> srs.CardState:
        return srs.CardState(self.interval, self.ease, self.reps, self.lapses, self.due)


CARD_COLS = "id, file_id, file_name, front, back, source, interval, ease, reps, lapses, due"


def default_path() -> Path:
    return paths.data_dir() / "learn.db"


def local_day_start(now: float) -> float:
    t = time.localtime(now)
    return time.mktime((t.tm_year, t.tm_mon, t.tm_mday, 0, 0, 0, 0, 0, -1))


class LearnStore:
    def __init__(self, path: Path | None = None):
        self.path = path or default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.execute("PRAGMA journal_mode = WAL")
        self.db.executescript(SCHEMA)

    def close(self) -> None:
        with self.lock:
            self.db.close()

    # --- cards ---------------------------------------------------------------------------

    def add_cards(self, file_id: int | None, file_name: str, cards: list[tuple[str, str, str]],
                  now: float | None = None) -> int:
        """Add (front, back, source) cards; a front already in this file is skipped. Returns how many were new."""
        now = now if now is not None else time.time()
        added = 0
        with self.lock, self.db:
            for front, back, source in cards:
                cur = self.db.execute(
                    "INSERT OR IGNORE INTO cards(file_id, file_name, front, back, source, created, due) "
                    "VALUES (?,?,?,?,?,?,?)", (file_id, file_name, front.strip(), back.strip(), source, now, now))
                added += cur.rowcount
        return added

    def card(self, card_id: int) -> Card | None:
        with self.lock:
            r = self.db.execute(f"SELECT {CARD_COLS} FROM cards WHERE id = ?", (card_id,)).fetchone()
        return Card(*r) if r else None

    def due(self, now: float | None = None, limit: int = 50, new_limit: int = 20) -> list[Card]:
        """Cards to review now: overdue reviews first (oldest due first), then up to new_limit new cards."""
        now = now if now is not None else time.time()
        with self.lock:
            old = self.db.execute(
                f"SELECT {CARD_COLS} FROM cards WHERE suspended = 0 AND due <= ? AND "
                f"(reps > 0 OR last_review IS NOT NULL) ORDER BY due LIMIT ?", (now, limit)).fetchall()
            new = self.db.execute(
                f"SELECT {CARD_COLS} FROM cards WHERE suspended = 0 AND reps = 0 AND last_review IS NULL "
                f"ORDER BY created, id LIMIT ?", (max(0, min(new_limit, limit - len(old))),)).fetchall()
        return [Card(*r) for r in old + new]

    def review(self, card_id: int, rating: int, now: float | None = None) -> Card:
        now = now if now is not None else time.time()
        with self.lock, self.db:
            c = self.card(card_id)
            if c is None:
                raise KeyError(card_id)
            s = srs.schedule(c.state, rating, now)
            self.db.execute("UPDATE cards SET interval=?, ease=?, reps=?, lapses=?, due=?, last_review=? WHERE id=?",
                            (s.interval, s.ease, s.reps, s.lapses, s.due, now, card_id))
            self.db.execute("INSERT INTO reviews(card_id, ts, rating, was_learned, interval_before, interval_after) "
                            "VALUES (?,?,?,?,?,?)", (card_id, now, rating, int(c.reps > 0), c.interval, s.interval))
        return self.card(card_id)

    def delete_card(self, card_id: int) -> bool:
        with self.lock, self.db:
            return self.db.execute("DELETE FROM cards WHERE id = ?", (card_id,)).rowcount > 0

    def cards_for_file(self, file_id: int) -> list[Card]:
        with self.lock:
            rows = self.db.execute(f"SELECT {CARD_COLS} FROM cards WHERE file_id = ? ORDER BY id", (file_id,)).fetchall()
        return [Card(*r) for r in rows]

    # --- quizzes & summaries ---------------------------------------------------------------

    def save_quiz(self, file_id: int | None, file_name: str, questions: list[dict]) -> int:
        with self.lock, self.db:
            return self.db.execute(
                "INSERT INTO quizzes(file_id, file_name, created, questions, total) VALUES (?,?,?,?,?)",
                (file_id, file_name, time.time(), json.dumps(questions, ensure_ascii=False), len(questions))).lastrowid

    def quiz(self, quiz_id: int) -> dict | None:
        with self.lock:
            r = self.db.execute("SELECT id, file_name, questions, score, total FROM quizzes WHERE id = ?",
                                (quiz_id,)).fetchone()
        return {"id": r[0], "file": r[1], "questions": json.loads(r[2]), "score": r[3], "total": r[4]} if r else None

    def grade_quiz(self, quiz_id: int, answers: list[int | None]) -> dict:
        q = self.quiz(quiz_id)
        if q is None:
            raise KeyError(quiz_id)
        results = [{"correct": a == item["answer"], "answer": item["answer"], "chosen": a,
                    "explanation": item.get("explanation", "")}
                   for item, a in zip(q["questions"], list(answers) + [None] * len(q["questions"]))]
        score = sum(r["correct"] for r in results)
        with self.lock, self.db:
            self.db.execute("UPDATE quizzes SET score = ?, finished = ? WHERE id = ?", (score, time.time(), quiz_id))
        return {"score": score, "total": q["total"], "results": results}

    def summary(self, file_id: int, sha256: str) -> str | None:
        with self.lock:
            r = self.db.execute("SELECT text FROM summaries WHERE file_id = ? AND sha256 = ?", (file_id, sha256)).fetchone()
        return r[0] if r else None

    def save_summary(self, file_id: int, sha256: str, text: str) -> None:
        with self.lock, self.db:
            self.db.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?)", (file_id, sha256, text, time.time()))

    # --- progress ------------------------------------------------------------------------

    def stats(self, now: float | None = None) -> dict:
        now = now if now is not None else time.time()
        today = local_day_start(now)
        with self.lock:
            q = lambda sql, *a: self.db.execute(sql, a).fetchone()[0]  # noqa: E731
            total = q("SELECT COUNT(*) FROM cards WHERE suspended = 0")
            new = q("SELECT COUNT(*) FROM cards WHERE suspended = 0 AND reps = 0 AND last_review IS NULL")
            due = q("SELECT COUNT(*) FROM cards WHERE suspended = 0 AND due <= ? AND last_review IS NOT NULL", now)
            mastered = q("SELECT COUNT(*) FROM cards WHERE suspended = 0 AND interval >= ?", srs.MASTERED_DAYS)
            reviewed_today = q("SELECT COUNT(*) FROM reviews WHERE ts >= ?", today)
            learned_30 = q("SELECT COUNT(*) FROM reviews WHERE ts >= ? AND was_learned = 1", now - 30 * srs.DAY)
            kept_30 = q("SELECT COUNT(*) FROM reviews WHERE ts >= ? AND was_learned = 1 AND rating > 1",
                        now - 30 * srs.DAY)
            days = {int((local_day_start(r[0]) - today) // srs.DAY) for r in
                    self.db.execute("SELECT ts FROM reviews WHERE ts >= ?", (today - 400 * srs.DAY,))}
            forecast = [q("SELECT COUNT(*) FROM cards WHERE suspended = 0 AND last_review IS NOT NULL "
                          "AND due >= ? AND due < ?", today + d * srs.DAY if d else 0, today + (d + 1) * srs.DAY)
                        for d in range(7)]
            per_file = [{"file_id": r[0], "file": r[1], "cards": r[2], "mastered": r[3], "learning": r[4]}
                        for r in self.db.execute(
                            "SELECT file_id, file_name, COUNT(*), SUM(interval >= ?), SUM(reps > 0 AND interval < ?) "
                            "FROM cards WHERE suspended = 0 GROUP BY file_id, file_name ORDER BY file_name",
                            (srs.MASTERED_DAYS, srs.MASTERED_DAYS))]
            quiz_rows = self.db.execute("SELECT score, total FROM quizzes WHERE finished IS NOT NULL "
                                        "ORDER BY finished DESC LIMIT 20").fetchall()
        streak, d = 0, 0 if 0 in days else -1  # today not done yet doesn't break the streak
        while d in days:
            streak, d = streak + 1, d - 1
        return {
            "cards": total, "new": new, "due": due, "mastered": mastered, "reviewed_today": reviewed_today,
            "retention_30d": round(kept_30 / learned_30, 3) if learned_30 else None,
            "streak_days": streak, "forecast_7d": forecast, "files": per_file,
            "quiz_avg": round(sum(s for s, _ in quiz_rows) / sum(t for _, t in quiz_rows), 3) if quiz_rows else None,
            "quizzes_done": len(quiz_rows),
        }
