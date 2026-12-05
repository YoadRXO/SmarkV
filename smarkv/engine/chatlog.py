"""Chat logs: every chat turn, and a separate list of the ones where something went wrong.

Written on this computer only, never sent anywhere:
  ~/.smarkv/logs/chats/<date>.jsonl   one line per turn: question, effort level, model, each tool step, status
                                      notes, errors, loop stops, the answer, time and speed
  ~/.smarkv/logs/problems.jsonl       only the turns with a problem: an error, a crash, a loop the guard stopped,
                                      a failed tool step, an empty answer
Turn it off with `smarkv config set chat_logs false`. Read them with `smarkv logs` (or `smarkv logs --problems`).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from smarkv import paths

MAX_ANSWER = 20000  # characters of an answer kept in the log
MAX_TOOL_TEXT = 600


def chats_dir() -> Path:
    return paths.home() / "logs" / "chats"


def problems_file() -> Path:
    return paths.home() / "logs" / "problems.jsonl"


def enabled() -> bool:
    try:
        from smarkv import config
        return bool(getattr(config.load(), "chat_logs", True))
    except Exception:
        return True


def _text(content) -> str:
    if isinstance(content, str):
        return content
    parts = []
    for p in content or []:
        if isinstance(p, dict):
            parts.append(p.get("text", "") if p.get("type") == "text" else "[picture]")
    return " ".join(parts)


class Recorder:
    def __init__(self, messages: list[dict], level_choice: str, personal: bool):
        user = next((m for m in reversed(messages) if m.get("role") == "user"), {})
        self.rec: dict = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "question": _text(user.get("content"))[:5000],
                          "turns_before": max(0, len(messages) - 1), "level_choice": level_choice,
                          "personal": personal, "decision": None, "model": None, "tools": [], "status": [],
                          "errors": [], "loops": [], "answer": "", "seconds": None, "tokens_per_sec": None}
        self.answer: list[str] = []
        self.t0 = time.monotonic()

    def observe(self, ev: dict) -> None:
        kind = ev.get("type")
        if kind == "content":
            self.answer.append(ev.get("text", ""))
        elif kind == "escalate":
            self.answer = []
            self.rec["status"].append(f"escalated: {ev.get('text', '')}")
        elif kind == "decision":
            self.rec["decision"] = {k: ev.get(k) for k in ("level", "auto", "reasons", "domain")}
        elif kind == "model":
            self.rec["model"] = ev.get("id")
        elif kind == "tool":
            self.rec["tools"].append({"name": ev.get("name"), "label": ev.get("label", ""), "ok": ev.get("ok"),
                                      "input": str(ev.get("code", ""))[:MAX_TOOL_TEXT],
                                      "output": str(ev.get("output", ""))[-MAX_TOOL_TEXT:]})
        elif kind == "status":
            text = ev.get("text", "")
            self.rec["status"].append(text)
            if "stopped it" in text or text.startswith("Stopped:"):
                self.rec["loops"].append(text)
        elif kind == "error":
            self.rec["errors"].append(ev.get("text", ""))
        elif kind == "stats":
            self.rec["tokens_per_sec"] = ev.get("tokens_per_sec")

    def finish(self, crash: BaseException | None = None) -> None:
        if not enabled():
            return
        r = self.rec
        r["answer"] = "".join(self.answer)[:MAX_ANSWER]
        r["seconds"] = round(time.monotonic() - self.t0, 1)
        if crash is not None and not isinstance(crash, GeneratorExit):
            r["errors"].append(f"crash: {type(crash).__name__}: {crash}")
        if isinstance(crash, GeneratorExit):
            r["status"].append("the user left before the answer finished")
        problems = []
        if r["errors"]:
            problems.append("error")
        if r["loops"]:
            problems.append("loop stopped")
        if any(t["ok"] is False and not t["label"].startswith("Same as before") for t in r["tools"]):
            problems.append("a tool step failed")
        if not r["answer"].strip() and not isinstance(crash, GeneratorExit):
            problems.append("empty answer")
        r["problems"] = problems
        try:
            d = chats_dir()
            d.mkdir(parents=True, exist_ok=True)
            line = json.dumps(r, ensure_ascii=False) + "\n"
            with (d / f"{time.strftime('%Y-%m-%d')}.jsonl").open("a", encoding="utf-8") as f:
                f.write(line)
            if problems:
                with problems_file().open("a", encoding="utf-8") as f:
                    f.write(line)
        except OSError:
            pass  # a full disk must never break the chat


def recent(n: int = 10, problems_only: bool = False) -> list[dict]:
    files = [problems_file()] if problems_only else sorted(chats_dir().glob("*.jsonl"))[-3:]
    out: list[dict] = []
    for f in files:
        if f.exists():
            for line in f.read_text(encoding="utf-8").splitlines():
                try:
                    out.append(json.loads(line))
                except ValueError:
                    continue
    return out[-n:]
