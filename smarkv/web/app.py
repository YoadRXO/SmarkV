"""The SmarkV web app (local only: listens on 127.0.0.1)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import asdict
from importlib import resources
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field, field_validator

from smarkv import __version__
from smarkv.engine import chat as chat_engine
from smarkv.engine import effort
from smarkv.engine.governor import Governor
from smarkv.kb import extract
from smarkv.kb import index as kb_index
from smarkv.kb.store import KnowledgeBase
from smarkv.learn import service as learn
from smarkv.learn import srs
from smarkv.learn.store import LearnStore

gov: Governor | None = None
kb: KnowledgeBase | None = None
study: LearnStore | None = None
chat_lock = threading.Lock()  # one answer (or indexing job) at a time; a model swap must never cut one


@asynccontextmanager
async def lifespan(app: FastAPI):
    global gov, kb, study
    mine, my_kb, my_study = Governor(), KnowledgeBase(), LearnStore()
    gov, kb, study = mine, my_kb, my_study
    from smarkv.tools import files as file_tools
    threading.Thread(target=file_tools.INDEX.ensure, name="smarkv-file-index-start", daemon=True).start()
    yield
    mine.shutdown()
    my_kb.close()
    my_study.close()


app = FastAPI(title="SmarkV", version=__version__, lifespan=lifespan)


IMAGE_PREFIX = re.compile(r"^data:image/(png|jpeg|webp|gif);base64,")
MAX_IMAGE_CHARS = 14_000_000  # ~10MB of image as base64


class TextPart(BaseModel):
    type: Literal["text"]
    text: str = Field(max_length=200_000)


class ImageURL(BaseModel):
    url: str = Field(max_length=MAX_IMAGE_CHARS)

    @field_validator("url")
    @classmethod
    def only_inline_images(cls, v: str) -> str:
        if not IMAGE_PREFIX.match(v):  # never let the engine fetch a URL: inline PNG/JPEG/WebP/GIF only
            raise ValueError("images must be inline data URLs (png, jpeg, webp or gif)")
        return v


class ImagePart(BaseModel):
    type: Literal["image_url"]
    image_url: ImageURL


class Message(BaseModel):
    role: Literal["user", "assistant", "system"]
    content: str | list[TextPart | ImagePart] = Field(max_length=200_000)


class ChatRequest(BaseModel):
    messages: list[Message] = Field(min_length=1, max_length=500)
    level: Literal["auto", "instant", "normal", "deep", "max"] = "auto"
    use_files: bool = True
    personal: bool = False  # answer with the personal model trained on the user's files


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return resources.files("smarkv.web").joinpath("static/index.html").read_text(encoding="utf-8")


FONTS = {"rubik-latin.woff2", "rubik-hebrew.woff2"}  # bundled: the page must work offline


@app.get("/fonts/{name}")
def font(name: str):
    from fastapi.responses import Response
    if name not in FONTS:
        raise HTTPException(404, "No such font")
    data = resources.files("smarkv.web").joinpath("static/fonts", name).read_bytes()
    return Response(data, media_type="font/woff2", headers={"Cache-Control": "public, max-age=604800"})


@app.get("/katex/{path:path}")
def katex_file(path: str):
    """The math renderer (KaTeX, MIT), bundled so formulas show offline."""
    from fastapi.responses import Response
    if not re.fullmatch(r"(katex\.min\.(js|css)|fonts/KaTeX_[A-Za-z0-9_-]+\.woff2)", path):
        raise HTTPException(404, "No such file")
    f = resources.files("smarkv.web").joinpath("static/katex", path)
    if not f.is_file():
        raise HTTPException(404, "No such file")
    kind = {"js": "text/javascript", "css": "text/css", "woff2": "font/woff2"}[path.rsplit(".", 1)[1]]
    return Response(f.read_bytes(), media_type=kind, headers={"Cache-Control": "public, max-age=604800"})


@app.get("/api/status")
def status() -> dict:
    s = gov.stats()
    return {"version": __version__, "stats": asdict(s),
            "levels": {k: {"icon": v.icon, "thinking": v.thinking, "attempts": v.attempts}
                       for k, v in effort.LEVELS.items()},
            "engine_installed": gov.binary is not None,
            "models": {r: (m.id if (m := gov.installed(r)) else None) for r in ("brain", "instant", "draft")},
            "files": {"count": len(kb.files()), "search_available": gov.embedder.available}}


@app.post("/api/chat")
async def chat(req: ChatRequest) -> StreamingResponse:
    messages = [m.model_dump(exclude_none=True) for m in req.messages]
    if sum(1 for m in messages if isinstance(m["content"], list)
           for p in m["content"] if p["type"] == "image_url") > 8:
        raise HTTPException(413, "Too many images in one conversation (8 at most).")
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue = asyncio.Queue()
    stop = threading.Event()  # set when the browser goes away (closed tab, stop button)

    def put(ev: dict | None) -> None:
        with contextlib.suppress(RuntimeError):  # loop already closed at shutdown
            loop.call_soon_threadsafe(queue.put_nowait, ev)

    def worker() -> None:
        # The engine runs here, not in the response generator: if the client disconnects, the
        # generator is abandoned and never resumed, so it must not be the one holding the lock.
        if not chat_lock.acquire(blocking=False):
            put({"type": "status", "text": "Waiting for the previous answer to finish..."})
            while not chat_lock.acquire(timeout=0.5):
                if stop.is_set():
                    put(None)
                    return
        try:
            gen = chat_engine.run(gov, messages, req.level, kb=kb if req.use_files else None,
                                  personal=req.personal)
            try:
                for ev in gen:
                    if stop.is_set():
                        break
                    put(ev)
            finally:
                gen.close()  # closes the stream to the engine, so it stops generating too
        finally:
            chat_lock.release()
            put(None)

    async def events():
        threading.Thread(target=worker, name="smarkv-chat", daemon=True).start()
        try:
            while (ev := await queue.get()) is not None:
                yield _sse(ev)
            yield _sse({"type": "done"})
        finally:
            stop.set()

    return StreamingResponse(events(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.post("/api/unload")
def unload() -> dict:
    with chat_lock:
        gov.unload()
    return {"ok": True}


# --- your files (knowledge base) ----------------------------------------------------

def _file_json(f) -> dict:
    return {"id": f.id, "name": f.name, "size": f.size, "chars": f.chars, "passages": f.chunks, "added": f.added}


@app.get("/api/files")
def list_files() -> dict:
    return {"files": [_file_json(f) for f in kb.files()], "search_available": gov.embedder.available}


@app.post("/api/files")
def upload_files(files: list[UploadFile]) -> dict:
    """Add files. Runs after any answer in progress (indexing borrows the GPU from the chat model)."""
    if not gov.embedder.available:
        raise HTTPException(503, "The embedding model isn't installed. Run `smarkv models download embed-0.6b`.")
    results = []
    with tempfile.TemporaryDirectory(prefix="smarkv-upload-") as tmp, chat_lock:
        with gov.indexing() as gpu:
            for up in files:
                name = Path(up.filename or "file").name[:200] or "file"  # never trust a client path
                dest = Path(tmp) / name
                try:
                    _save_upload(up, dest)
                    r = kb_index.add_file(kb, gov.embedder, dest, name=name, gpu=gpu)
                    results.append({"name": name, "ok": True, "skipped": r.skipped,
                                    "passages": r.file.chunks, "seconds": round(r.seconds, 2)})
                except extract.ExtractError as e:
                    results.append({"name": name, "ok": False, "error": str(e)})
                finally:
                    dest.unlink(missing_ok=True)
    return {"results": results}


def _save_upload(up: UploadFile, dest: Path) -> None:
    written = 0
    with dest.open("wb") as out:
        while block := up.file.read(1 << 20):
            written += len(block)
            if written > extract.MAX_BYTES:
                raise extract.ExtractError(f"{dest.name}: file is larger than {extract.MAX_BYTES // 1024**2}MB")
            out.write(block)


@app.delete("/api/files/{file_id}")
def delete_file(file_id: int) -> dict:
    if not kb.remove(file_id):
        raise HTTPException(404, "No such file")
    return {"ok": True}


# --- training (the "Train" button) ---------------------------------------------------

class TrainJob:
    """One training run in a background thread; the page polls its state."""

    def __init__(self):
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.cancel = threading.Event()
        self.state: dict = {"running": False}

    def snapshot(self) -> dict:
        with self.lock:
            return dict(self.state)

    def _set(self, **kw) -> None:
        with self.lock:
            self.state.update(kw)

    def start(self, max_passages: int) -> bool:
        with self.lock:
            if self.state.get("running"):
                return False
            self.cancel.clear()
            self.state = {"running": True, "phase": "starting", "text": "Getting ready (waiting for the current answer to finish)...",
                          "started": time.time()}
        self.thread = threading.Thread(target=self._run, args=(max_passages,), name="smarkv-train", daemon=True)
        self.thread.start()
        return True

    def _run(self, max_passages: int) -> None:
        from smarkv.train import personal

        try:
            with chat_lock:  # the brain writes examples, then the GPU trains: no answers meanwhile
                for ev in personal.run(gov, kb, max_passages=max_passages, cancel=self.cancel.is_set):
                    e = ev.get("event")
                    if e == "status":
                        self._set(phase="working", text=ev["text"])
                    elif e == "data":
                        self._set(phase="data", text=f"Step 1 of 2: reading your files and writing practice questions "
                                                     f"({ev['done']} of {ev['total']} parts)",
                                  progress=ev["done"] / max(1, ev["total"]))
                    elif e == "step":
                        self._set(phase="training", text=f"Step 2 of 2: learning ({ev['step']} of {ev['steps']})",
                                  progress=ev["step"] / max(1, ev["steps"]), loss=ev["loss"])
                    elif e == "trained":
                        self._set(running=False, phase="done", result=ev, progress=1,
                                  text="Done! SmarkV learned your files.")
            if self.snapshot().get("running"):  # ended without a result (stopped)
                self._set(running=False, phase="stopped", text="Training stopped.")
        except Exception as e:  # report everything to the page; never kill the server
            stopped = self.cancel.is_set()
            self._set(running=False, phase="stopped" if stopped else "error",
                      text="Training stopped." if stopped else str(e))


train_job = TrainJob()


@app.get("/api/train")
def train_status() -> dict:
    from smarkv.train import env, personal

    act = personal.active()
    return {"installed": env.status().ready, "job": train_job.snapshot(),
            "active": act.name if act else None,
            "learned_files": act.files if act else [],
            "models": [{"name": a.name, "examples": a.examples, "eval_before": a.eval_before,
                        "eval_after": a.eval_after, "created": a.created, "files": a.files} for a in personal.list_adapters()]}


class TrainRequest(BaseModel):
    passages: int = Field(40, ge=5, le=500)


@app.post("/api/train")
def train_start(req: TrainRequest) -> dict:
    from smarkv.train import env

    if not env.status().ready:
        raise HTTPException(409, "The trainer isn't installed yet. Run `smarkv train setup` in a terminal.")
    if not kb.files():
        raise HTTPException(409, "Add some files first: SmarkV learns from them.")
    if not train_job.start(req.passages):
        raise HTTPException(409, "Training is already running.")
    return {"ok": True}


@app.post("/api/train/stop")
def train_stop() -> dict:
    train_job.cancel.set()
    return {"ok": True}


class UseRequest(BaseModel):
    name: str | None = None


@app.post("/api/train/use")
def train_use(req: UseRequest) -> dict:
    from smarkv.train import personal

    try:
        personal.activate(req.name)
    except KeyError:
        raise HTTPException(404, "No such personal model") from None
    return {"ok": True}


# --- learning (flashcards, quizzes, summaries) ------------------------------------------

@app.get("/api/learn/stats")
def learn_stats() -> dict:
    return study.stats()


@app.get("/api/learn/due")
def learn_due(limit: int = 30) -> dict:
    now = time.time()
    return {"cards": [{"id": c.id, "file": c.file_name, "front": c.front, "back": c.back, "new": c.reps == 0,
                       "buttons": {str(r): lbl for r, lbl in srs.preview(c.state, now).items()}}
                      for c in study.due(now, limit=max(1, min(limit, 200)))]}


class ReviewRequest(BaseModel):
    card_id: int
    rating: int = Field(ge=1, le=4)


@app.post("/api/learn/review")
def learn_review(req: ReviewRequest) -> dict:
    try:
        c = study.review(req.card_id, req.rating)
    except KeyError:
        raise HTTPException(404, "No such card") from None
    return {"ok": True, "next_in": srs.human_gap(c.due - time.time())}


@app.delete("/api/learn/cards/{card_id}")
def learn_delete_card(card_id: int) -> dict:
    if not study.delete_card(card_id):
        raise HTTPException(404, "No such card")
    return {"ok": True}


class FileJob(BaseModel):
    file_id: int
    n: int = Field(8, ge=1, le=40)


def _learn_call(fn):
    """Run a study job that needs the brain: after any answer in progress, with clear errors."""
    with chat_lock:
        try:
            return fn()
        except learn.LearnError as e:
            raise HTTPException(400, str(e)) from None
        except Exception as e:  # engine trouble: tell the page, don't 500 with a traceback
            raise HTTPException(503, f"The model couldn't do it: {e}") from None


@app.post("/api/learn/cards")
def learn_make_cards(req: FileJob) -> dict:
    def run():
        last = {}
        for ev in learn.make_cards(gov, kb, study, req.file_id, passages=req.n):
            last = ev
        return last
    return _learn_call(run)


@app.post("/api/learn/quiz")
def learn_make_quiz(req: FileJob) -> dict:
    return _learn_call(lambda: learn.make_quiz(gov, kb, study, req.file_id, req.n))


class QuizAnswers(BaseModel):
    answers: list[int | None] = Field(max_length=100)


@app.post("/api/learn/quiz/{quiz_id}/grade")
def learn_grade(quiz_id: int, req: QuizAnswers) -> dict:
    try:
        return study.grade_quiz(quiz_id, req.answers)
    except KeyError:
        raise HTTPException(404, "No such quiz") from None


@app.post("/api/learn/summary")
def learn_summary(req: FileJob) -> dict:
    return _learn_call(lambda: learn.summary(gov, kb, study, req.file_id))


# --- images ---------------------------------------------------------------------------

class ImageRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=2000)
    negative: str = Field("", max_length=1000)
    width: int = Field(1024, ge=256, le=2048)
    height: int = Field(1024, ge=256, le=2048)
    seed: int | None = Field(None, ge=0, le=2**32 - 1)


@app.post("/api/images")
def make_image(req: ImageRequest) -> dict:
    from smarkv.media import images as img

    with chat_lock:  # the image model needs the GPU the chat model was using
        try:
            pic = img.generate(gov, req.prompt, req.negative, req.width, req.height, seed=req.seed)
        except img.ImageError as e:
            raise HTTPException(400, str(e)) from None
    return {**pic.__dict__, "url": f"/images/{pic.name}"}


@app.get("/api/images")
def list_images() -> dict:
    from smarkv.media import images as img
    return {"images": [{**p.__dict__, "url": f"/images/{p.name}"} for p in img.gallery()]}


@app.delete("/api/images/{name}")
def delete_image(name: str) -> dict:
    from smarkv.media import images as img
    if not img.delete(name):
        raise HTTPException(404, "No such image")
    return {"ok": True}


@app.get("/images/{name}")
def get_image(name: str):
    from fastapi.responses import FileResponse

    from smarkv.media import images as img
    f = img.gallery_dir() / name
    if not img.NAME_RE.match(name) or not f.is_file():  # our own names only: no path tricks
        raise HTTPException(404, "No such image")
    return FileResponse(f, media_type="image/png")


# --- videos ----------------------------------------------------------------------------

@app.get("/api/videos")
def list_videos() -> dict:
    from smarkv.media import video as vid
    return {"videos": [{**c.__dict__, "url": f"/videos/{c.name}"} for c in vid.gallery()]}


@app.get("/videos/{name}")
def get_video(name: str):
    from fastapi.responses import FileResponse

    from smarkv.media import video as vid
    f = vid.videos_dir() / name
    if not vid.NAME_RE.match(name) or not f.is_file():
        raise HTTPException(404, "No such video")
    return FileResponse(f, media_type="video/mp4")


# --- voice -----------------------------------------------------------------------------

@app.get("/api/voice")
def voice_status() -> dict:
    from smarkv import config as cfgmod
    from smarkv.models import catalog as cat
    from smarkv.models import store as st
    mp = cfgmod.load().models_path
    ok = lambda mid: st.is_installed(mp, cat.get(mid))  # noqa: E731
    return {"stt": ok("stt-whisper"), "tts": {"he": ok("tts-he"), "en": ok("tts-en")}}


@app.post("/api/voice/transcribe")
def voice_transcribe(audio: UploadFile, language: str | None = None) -> dict:
    from smarkv.media import voice
    if language is not None and not re.fullmatch(r"[a-z]{2,3}", language):
        raise HTTPException(422, "language must be a code like 'he' or 'en'")
    with tempfile.TemporaryDirectory(prefix="smarkv-voice-") as tmp:
        src = Path(tmp) / "input"
        try:
            _save_upload(audio, src)
        except extract.ExtractError as e:
            raise HTTPException(413, str(e)) from None
        with chat_lock:  # Whisper may borrow the GPU from the chat model
            try:
                return voice.transcribe(gov, src, language)
            except voice.VoiceError as e:
                raise HTTPException(400, str(e)) from None


class SpeakRequest(BaseModel):
    text: str = Field(min_length=1, max_length=20_000)
    language: Literal["he", "en"] | None = None


@app.post("/api/voice/speak")
def voice_speak(req: SpeakRequest):
    from fastapi.responses import Response

    from smarkv.media import voice
    try:
        return Response(voice.speak(req.text, req.language), media_type="audio/wav")
    except voice.VoiceError as e:
        raise HTTPException(400, str(e)) from None


def _sse(ev: dict) -> str:
    return f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
