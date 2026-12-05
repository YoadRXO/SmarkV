"""The router: which expert should answer, and with what help.

Runs in microseconds on the CPU, next to the difficulty detector (effort.py):
- vision : the conversation contains images -> the vision model
- math   : calculations, equations, proofs -> the brain + run_python to compute/check
- code   : programming -> the brain + run_python to test
- general: everything else -> the brain (or the fast model for small talk)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

MATH_WORDS = re.compile(
    r"\b(calculate|compute|solve|equation|integral|derivative|probability|percent(age)?|sum of|product of|"
    r"how many|average|mean|median|variance|matrix|prime|factorial|logarithm|sqrt|square root|interest rate)\b"
    r"|(חשב|תחשב|פתור|תפתור|משוואה|אינטגרל|נגזרת|הסתברות|אחוז|סכום|ממוצע|חציון|מטריצה|ראשוני|עצרת|לוגריתם|שורש)",
    re.IGNORECASE)
MATH_SYMBOLS = re.compile(r"\d\s*[-+*/^%]\s*\d|[=∑∫√π]|\\frac|\\sum|\$[^$]+\$")
CODE_WORDS = re.compile(
    r"\b(python|javascript|typescript|java|c\+\+|c#|rust|golang|sql|regex|bash|html|css|function|class|method|"
    r"bugs?|debug|traceback|exception|compile|refactor|unit tests?|api|json|script|algorithm|code)\b"
    r"|\.(py|js|ts|tsx|jsx|java|cpp|hpp|cs|go|rs|rb|php|sh|sql|kt|swift|lua|ino)\b"  # a code file's name
    r"|(קוד|פונקציה|מחלקה|באג|שגיאה|סקריפט|אלגוריתם|תוכנית)",
    re.IGNORECASE)
CODE_SYNTAX = re.compile(r"```|\bdef |\bclass \w+|#include|=>|\bimport \w+|;\s*$|\bfunction\s*\w*\(", re.MULTILINE)

SYSTEM_HINTS = {
    "math": ("You have a run_python tool. For any calculation beyond simple mental arithmetic, compute it with "
             "run_python instead of guessing, and check your final result with it. Then give the answer clearly."),
    "code": ("You have a run_python tool. When you write Python that can be run, test it with run_python "
             "(include a few example calls) and fix it if it fails, before giving your final answer. "
             "When the user asks you to fix code in one of their files, do the whole job yourself, don't stop at a "
             "report: open the file, run it (run_python with its path) to see what fails, fix the cause in the file "
             "with edit_file (old text copied exactly from the file), run it again, and repeat until it works. "
             "Read the whole file for other bugs too, not only the first error. Change only what's wrong, with small "
             "edits: never paste a second copy of the file into it, and never change, remove or comment out its "
             "tests (asserts) unless the user asks: the tests decide what is right, fix the code to pass them. "
             "Finish by saying what you changed and the final test result."),
}


@dataclass
class Route:
    domain: str          # vision | math | code | general
    reason: str


def text_of(content) -> str:
    """The text of a message whose content is a string or a list of parts (text + images)."""
    if isinstance(content, str):
        return content
    return " ".join(p.get("text", "") for p in content or [] if isinstance(p, dict) and p.get("type") == "text")


def has_image(messages: list[dict]) -> bool:
    return any(isinstance(m.get("content"), list) and any(
        isinstance(p, dict) and p.get("type") == "image_url" for p in m["content"]) for m in messages)


def route(messages: list[dict]) -> Route:
    if has_image(messages):
        return Route("vision", "there's an image")
    user = next((text_of(m["content"]) for m in reversed(messages) if m["role"] == "user"), "")
    code = bool(CODE_SYNTAX.search(user)) or len(CODE_WORDS.findall(user)) >= 1
    math = bool(MATH_SYMBOLS.search(user)) or bool(MATH_WORDS.search(user))
    if code and not (math and not CODE_SYNTAX.search(user) and len(CODE_WORDS.findall(user)) < 2):
        return Route("code", "programming")
    if math:
        return Route("math", "math")
    # A follow-up ("now fix all of those") continues a conversation about code: still code.
    earlier = [text_of(m["content"]) for m in messages[:-1] if m["role"] == "user"][-3:]
    if any(CODE_SYNTAX.search(t) or CODE_WORDS.search(t) for t in earlier):
        return Route("code", "programming (earlier in the conversation)")
    return Route("general", "")
