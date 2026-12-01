"""Effort levels and the difficulty detector.

The detector runs on the CPU in well under a millisecond: it scores the request
from simple signals (length, code, math, "hard task" words in English and Hebrew).
Phase 4 replaces it with a small trained router; the interface stays the same.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Level:
    name: str
    icon: str
    role: str            # which model role answers: "instant" or "brain"
    thinking: bool
    max_tokens: int
    temperature: float
    attempts: int = 1    # Max: several attempts, then the best one is picked


LEVELS: dict[str, Level] = {
    "instant": Level("instant", "⚡", "instant", thinking=False, max_tokens=1024, temperature=0.7),
    "normal":  Level("normal",  "🟢", "brain",   thinking=False, max_tokens=4096, temperature=0.7),
    "deep":    Level("deep",    "🔵", "brain",   thinking=True,  max_tokens=16384, temperature=0.6),
    "max":     Level("max",     "🔴", "brain",   thinking=True,  max_tokens=16384, temperature=0.6, attempts=2),
}
ORDER = ["instant", "normal", "deep", "max"]

_HARD_WORDS = re.compile(
    r"\b(prove|proof|derive|optimi[sz]e|algorithm|complexity|debug|refactor|architecture|design a|"
    r"step[- ]by[- ]step|analy[sz]e|compare|trade-?offs?|why does|edge cases?|integral|derivative|"
    r"equation|theorem|probability|implement|bug|calculate|solve)\b"
    r"|(הוכח|הוכחה|פתור|תפתור|חשב|תחשב|נתח|תנתח|אלגוריתם|משוואה|אינטגרל|נגזרת|הסבר למה|השווה|תשווה|"
    r"צעד אחר צעד|באג|תכנן|מימוש|תממש|הסתברות)",
    re.IGNORECASE,
)
_MAX_WORDS = re.compile(
    r"\b(take your time|think (very )?(hard|carefully)|be thorough|very hard|olympiad|competition)\b"
    r"|(קח את הזמן|תחשוב טוב|תחשוב לעומק|תהיה יסודי|קשה מאוד|אולימפיאדה)",
    re.IGNORECASE,
)
_SMALL_TALK = re.compile(
    r"^\s*(hi|hello|hey|thanks|thank you|ok|okay|yes|no|good morning|bye|"
    r"שלום|היי|הי|תודה|תודה רבה|אוקיי|כן|לא|בוקר טוב|ביי|מה נשמע|מה קורה)\W*$",
    re.IGNORECASE,
)
_HEBREW = re.compile(r"[\u0590-\u05FF]")
_MATH = re.compile(r"[=∑∫√π^]|\d+\s*[-+*/]\s*\d+|\\frac|\\sum|\$[^$]+\$")
_CODE = re.compile(r"```|\bdef |\bclass |\bfunction\b|=>|#include|\bimport |;\s*$", re.MULTILINE)


@dataclass
class Decision:
    level: str
    score: int
    reasons: list[str]


def detect(text: str, history_len: int = 0) -> Decision:
    """Pick an effort level for a user message."""
    t = text.strip()
    reasons: list[str] = []
    if _MAX_WORDS.search(t):
        return Decision("max", 99, ["asked to think very hard"])
    if _SMALL_TALK.match(t):
        return Decision("instant", 0, ["small talk"])

    score = 0
    words = len(t.split())
    if words > 150:
        score += 2
        reasons.append("long request")
    elif words > 40:
        score += 1
        reasons.append("medium-length request")
    hard = {m.group(0).lower() for m in _HARD_WORDS.finditer(t)}
    if hard:
        score += min(3, len(hard)) + 1
        reasons.append("hard-task words: " + ", ".join(sorted(hard)[:3]))
    if _MATH.search(t):
        score += 2
        reasons.append("math")
    if _CODE.search(t):
        score += 2
        reasons.append("code")
    if t.count("?") >= 3:
        score += 1
        reasons.append("several questions")
    if history_len >= 10:
        score += 1
        reasons.append("long conversation")

    if score == 0 and words <= 8:
        if _HEBREW.search(t):  # the small model's Hebrew is weak (wrong words, broken sentences)
            return Decision("normal", score, ["Hebrew: the main brain writes it much better"])
        return Decision("instant", score, reasons or ["short, simple"])
    if score <= 2:
        return Decision("normal", score, reasons or ["everyday request"])
    if score <= 7:
        return Decision("deep", score, reasons)
    return Decision("max", score, reasons)
