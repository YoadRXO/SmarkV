"""The SmarkV web app (local only: listens on 127.0.0.1)."""

from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib import resources
from typing import Literal

from fastapi import FastAPI
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from smarkv import __version__
from smarkv.engine import chat as chat_engine
from smarkv.engine import effort
from smarkv.engine.governor import Governor

gov: Governor | None = None
chat_lock = threading.Lock()  # one answer at a time; a model swap must never cut another answer


@asynccontextmanager
async def lifespan(app: FastAPI):
    global gov
    mine = gov = Governor()
    yield
    mine.shutdown()


app = FastAPI(title="SmarkV", version=__version__, lifespan=lifespan)


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str = Field(max_length=200_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=500)
    level: Literal["auto", "instant", "normal", "deep", "max"] = "auto"


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return resources.files("smarkv.web").joinpath("static/index.html").read_text(encoding="utf-8")


@app.get("/api/status")
def status() -> dict:
    s = gov.stats()
    return {"version": __version__, "stats": asdict(s),
            "levels": {k: {"icon": v.icon, "thinking": v.thinking, "attempts": v.attempts}
                       for k, v in effort.LEVELS.items()},
            "engine_installed": gov.binary is not None,
            "models": {r: (m.id if (m := gov.installed(r)) else None) for r in ("brain", "instant", "draft")}}


@app.post("/api/chat")
def chat(req: ChatRequest) -> StreamingResponse:
    messages = [m.model_dump() for m in req.messages]

    def events():
        if not chat_lock.acquire(blocking=False):
            yield _sse({"type": "status", "text": "Waiting for the previous answer to finish..."})
            chat_lock.acquire()
        try:
            for ev in chat_engine.run(gov, messages, req.level):
                yield _sse(ev)
        finally:
            chat_lock.release()
            yield _sse({"type": "done"})

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/unload")
def unload() -> dict:
    with chat_lock:
        gov.unload()
    return {"ok": True}


def _sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
