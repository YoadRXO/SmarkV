"""Catch made-up program output: "I ran it and it printed X" when nothing was run.

A model without the run_python tool (the fast model, Max's parallel attempts) - or one that just doesn't call
it - can still write a Python block followed by "Output: ..." that it invented. Measured: SmarkV wrote a check
whose code really prints 08:39:30 and showed "Run output: 08:54:30", the answer it expected. So after an
answer in which Python was not run, the code it claims to have run is run for real, and the real output is shown.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

PY_BLOCK = re.compile(r"```(?:python|py|python3)[ \t]*\n(.*?)```", re.S | re.I)
OTHER_BLOCK = re.compile(r"```([\w+-]*)[ \t]*\n(.*?)```", re.S)
INLINE = re.compile(r"(?<!`)`([^`\n]{4,})`(?!`)")
# Words saying the code was run or what it prints, in English and Hebrew.
CLAIM = re.compile(
    r"\b(output|outputs|prints?|printed|ran|running|run result|execution|result of running|when (?:you )?run)\b"
    r"|פלט|הרצה|הרצתי|הרצנו|מדפיס|מדפיסה|הדפיס|תוצאת ה?הרצה|בהרצה",
    re.I)
OUTPUT_LANGS = {"", "text", "txt", "output", "console", "plaintext", "shell-session", "stdout"}


@dataclass
class Claim:
    code: str            # the program to run
    all_code: str        # every Python block of the answer, joined (for code split across blocks)
    claimed: list[str]   # lines the answer says the program printed (may be empty)


def find(answer: str) -> Claim | None:
    """The Python the answer claims to have run, and what it claims it printed; None if it claims nothing."""
    blocks = list(PY_BLOCK.finditer(answer))
    if not blocks:
        return None
    last = blocks[-1]
    after = answer[last.end():]
    # The claim may also come just before the code ("I ran this check:").
    before = answer[max(blocks[0].start() - 300, 0):blocks[0].start()]
    if not (CLAIM.search(after) or CLAIM.search(before)):
        return None
    claimed: list[str] = []
    for m in OTHER_BLOCK.finditer(after):
        if m.group(1).lower() in OUTPUT_LANGS:
            claimed += [ln for ln in m.group(2).splitlines() if ln.strip()]
    first = CLAIM.search(after)
    if first:  # inline `...` with a number, after the words that claim a run: "`Meeting time: 08:54:30`"
        claimed += [m.group(1) for m in INLINE.finditer(after[first.start():]) if re.search(r"\d", m.group(1))]
    return Claim(last.group(1), "\n\n".join(b.group(1) for b in blocks), claimed)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def missing(claimed: list[str], stdout: str) -> list[str]:
    """The claimed output lines the real output doesn't contain."""
    real = _norm(stdout)
    return [c for c in claimed if _norm(c) and _norm(c) not in real]
