"""Spaced repetition: when to show each card again (an SM-2 variant with four answer buttons).

Remembered easily -> the gap grows fast. Forgot -> the card comes back in 10 minutes and its
"ease" drops, so it is shown more often from then on. Pure functions: easy to test and to trust.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

AGAIN, HARD, GOOD, EASY = 1, 2, 3, 4
RATINGS = {AGAIN: "Again", HARD: "Hard", GOOD: "Good", EASY: "Easy"}
DAY = 86400.0
RELEARN_SECONDS = 600       # a forgotten card comes back after 10 minutes
MIN_EASE, START_EASE = 1.3, 2.5
MAX_INTERVAL_DAYS = 3650
MASTERED_DAYS = 21          # a card with a 3-week gap counts as "mastered"


@dataclass(frozen=True)
class CardState:
    interval: float = 0.0   # days until the next review (0 = learning / new)
    ease: float = START_EASE
    reps: int = 0           # successful reviews in a row
    lapses: int = 0         # times forgotten after it was learned
    due: float = 0.0        # unix time


def schedule(s: CardState, rating: int, now: float) -> CardState:
    if rating not in RATINGS:
        raise ValueError(f"rating must be 1-4, not {rating}")
    if rating == AGAIN:
        return replace(s, interval=0.0, reps=0, ease=max(MIN_EASE, s.ease - 0.2),
                       lapses=s.lapses + (1 if s.reps > 0 else 0), due=now + RELEARN_SECONDS)
    if s.reps == 0:
        interval = {HARD: 1.0, GOOD: 1.0, EASY: 4.0}[rating]
    elif s.reps == 1:
        interval = {HARD: 3.0, GOOD: 6.0, EASY: 10.0}[rating]
    else:
        base = max(s.interval, 1.0)
        interval = base * {HARD: 1.2, GOOD: s.ease, EASY: s.ease * 1.3}[rating]
    ease = s.ease + {HARD: -0.15, GOOD: 0.0, EASY: 0.15}[rating]
    interval = min(round(interval, 2), MAX_INTERVAL_DAYS)
    return replace(s, interval=interval, ease=max(MIN_EASE, round(ease, 3)), reps=s.reps + 1,
                   due=now + interval * DAY)


def preview(s: CardState, now: float) -> dict[int, str]:
    """What each button would do, for labels like 'Good · 6d'."""
    return {r: human_gap(schedule(s, r, now).due - now) for r in RATINGS}


def human_gap(seconds: float) -> str:
    if seconds < 3570:  # thresholds sit just under each unit, so "59.9 minutes" reads "1h", not "60m"
        return f"{max(1, round(seconds / 60))}m"
    if seconds < DAY - 1800:
        return f"{round(seconds / 3600)}h"
    days = seconds / DAY
    if days < 30:
        return f"{round(days)}d"
    if days < 365:
        return f"{round(days / 30)}mo"
    return f"{days / 365:.1f}y"
