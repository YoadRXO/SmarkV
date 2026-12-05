"""Stop the model going in circles, and get a useful answer out of it anyway.

Two kinds of loop, both seen in SmarkV:
- thinking loops: in thinking mode the model re-checks forever ("Wait... oops, I misread... let me re-read...").
  On a circuit photo it looped for 10+ minutes. LoopGuard watches the text as it streams and says when it's
  repeating itself, restarting again and again, or thinking far longer than a useful answer needs.
- action loops: the same tool call with the same arguments, again and again (it ran an unchanged file 14 times).
  ActionGuard notices repeated calls and repeated errors (see chat._stream_tools).

guarded() wraps a model stream: when the guard trips, generation is stopped and the model is asked once, without
thinking mode, for its best answer now (saying what it's unsure of), so the user still gets an answer.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator

THINK_BUDGET_CHARS = 28000   # ~8k tokens of thinking (~8 minutes on a laptop): far past where it helps
RESTARTS_LIMIT = 14          # "wait / oops / let me re-read..." this often...
RESTARTS_MIN_CHARS = 5000    # ...in this much thinking: dithering, not reasoning
SENTENCE_REPEATS = 3         # the same sentence this many times
TAIL = 160                   # the last characters appearing this many times: degenerate repetition
TAIL_REPEATS = 3
CHECK_EVERY = 300            # characters between checks (checking every token would be slow)

RESTART = re.compile(
    r"\b(wait|oops|hmm+|actually|no,? wait|let me (re-?read|re-?check|check again|look again|re-?examine|"
    r"reconsider|start over|recount|recalculate)|i misread|i was wrong|i made a mistake|on second thought)\b"
    r"|(רגע|אופס|טעיתי|בעצם|אקרא שוב|נבדוק שוב)", re.IGNORECASE)
SENTENCE = re.compile(r"[^.!?\n]{25,}[.!?\n]")

RECOVER = ("(SmarkV stopped your previous attempt: {why}. Don't start checking again, and don't try more cases. "
           "Using what you've worked out so far, give your best final answer now, clearly and briefly. If the "
           "question's conditions seem to contradict each other, or no answer fits them, or information is missing, "
           "say exactly that: it is a valid answer. If something is still uncertain, say exactly what.)")
GAVE_UP = ("\n\n---\n⚠️ SmarkV stopped this answer: it was going in circles ({why}). The question may contradict itself "
           "or be missing information. Try rephrasing it, adding the missing detail, or asking for one part at a time.")


def _norm(s: str) -> str:
    """Same sentence = same words and numbers ("Step 1: ..." and "Step 2: ..." are different sentences)."""
    return " ".join(re.sub(r"[^\w]+", " ", s.lower()).split())


class LoopGuard:
    """Feed it the text as it streams; .tripped says why it's looping ("" while it's fine)."""

    def __init__(self, think_budget: int = THINK_BUDGET_CHARS):
        self.budget = think_budget
        self.text = {"thinking": "", "content": ""}
        self.checked = {"thinking": 0, "content": 0}
        self.tripped = ""

    def feed(self, kind: str, chunk: str) -> str:
        if kind not in self.text or self.tripped:
            return self.tripped
        t = self.text[kind] = self.text[kind] + chunk
        if len(t) - self.checked[kind] < CHECK_EVERY:
            return ""
        self.checked[kind] = len(t)
        self.tripped = self._check(kind, t)
        return self.tripped

    def _check(self, kind: str, t: str) -> str:
        thinking = kind == "thinking"
        if thinking and len(t) > self.budget:
            return "it was thinking for far too long"
        sentences = Counter(n for n in (_norm(s) for s in SENTENCE.findall(t)) if len(n) >= 25)
        if sentences and sentences.most_common(1)[0][1] >= SENTENCE_REPEATS + (0 if thinking else 1):
            return "it was repeating the same sentence"
        tail = t[-TAIL:]
        if len(t) > TAIL * TAIL_REPEATS and len(set(tail)) > 8 and t.count(tail) >= TAIL_REPEATS:
            return "it was writing the same text over and over"
        if thinking and len(t) > RESTARTS_MIN_CHARS and len(RESTART.findall(t)) >= RESTARTS_LIMIT:
            return "it kept second-guessing and starting over"
        return ""


def guarded(server, msgs: list[dict], *, thinking: bool, max_tokens: int, temperature: float,
            tools: list[dict] | None = None, think_budget: int = THINK_BUDGET_CHARS,
            seed: int | None = None) -> Iterator[dict]:
    """server.stream() with the loop guard. On a loop: {"type": "loop", "reason"} and then the recovery answer's
    events (thinking off, same tools), so callers handle it like any other stream."""
    guard = LoopGuard(think_budget)
    kw = {**({"tools": tools} if tools else {}), **({"seed": seed} if seed is not None else {})}
    stream = server.stream(msgs, thinking=thinking, max_tokens=max_tokens, temperature=temperature, **kw)
    try:
        for ev in stream:
            if ev["type"] in ("thinking", "content") and guard.feed(ev["type"], ev.get("text", "")):
                break
            yield ev
    finally:
        stream.close()  # closing the connection makes the engine stop generating
    if not guard.tripped:
        return
    yield {"type": "loop", "reason": guard.tripped}
    note = {"role": "user", "content": RECOVER.format(why=guard.tripped)}
    partial = guard.text["content"].strip()
    extra = ([{"role": "assistant", "content": partial}] if partial else []) + [note]
    again = LoopGuard(think_budget)
    stream = server.stream([*msgs, *extra], thinking=False, max_tokens=min(max_tokens, 4096),
                           temperature=temperature, **kw)
    try:
        for ev in stream:
            if ev["type"] == "content" and again.feed("content", ev.get("text", "")):
                yield {"type": "loop", "reason": again.tripped, "final": True}
                yield {"type": "content", "text": GAVE_UP.format(why=again.tripped)}
                break
            yield ev
    finally:
        stream.close()


class ActionGuard:
    """Repeated tool calls: the same call with nothing changed gives the same result, so don't run it again."""

    def __init__(self):
        self.seen: dict[str, str] = {}      # call key -> its output
        self.repeats = 0
        self.errors: list[str] = []         # last lines of recent errors

    @staticmethod
    def key(name: str, arguments: str, state: str = "") -> str:
        try:
            args = json.dumps(json.loads(arguments or "{}"), sort_keys=True)
        except ValueError:
            args = arguments or ""
        return hashlib.sha1(f"{name}\n{args}\n{state}".encode()).hexdigest()

    def before(self, key: str) -> str | None:
        """The earlier output if this exact call (in this exact state) was already made, else None."""
        if key in self.seen:
            self.repeats += 1
            return self.seen[key]
        return None

    def after(self, key: str, output: str, ok: bool) -> str:
        """Remember the result; returns a note to add when the same error keeps coming back."""
        self.seen[key] = output
        if ok:
            self.errors.clear()
            return ""
        last = (output.strip().splitlines() or [""])[-1][:200]
        self.errors.append(last)
        if len(self.errors) >= 3 and len(set(self.errors[-3:])) == 1:
            return ("\n\n[Note from SmarkV: this is the same error 3 times in a row. Stop and re-read the error "
                    "message, check your assumption about its cause, and try a different approach.]")
        return ""

    @property
    def give_up(self) -> bool:
        return self.repeats >= 3
