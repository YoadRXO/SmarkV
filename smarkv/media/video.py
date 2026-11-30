"""Short video clips from text (experimental): Wan 2.1 1.3B, 480p, a few seconds, takes minutes on 6GB."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from smarkv import config, paths
from smarkv.media.worker import MediaError
from smarkv.models import catalog, store

MODEL_ID = "video-wan"
FPS = 16
NAME_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}\.mp4$")
VIDEO_REQUEST = re.compile(
    r"^\s*(please\s+)?(make|create|generate|render|animate)\s+(me\s+)?(an?\s+)?(short\s+)?"
    r"(video|clip|animation|movie)s?(\s+of|\s+about|\s+showing)?\b[:,]?\s*"
    r"|^\s*(בבקשה\s+)?(תעשה|תיצור|צור|תייצר|ייצר|תכין)\s+(לי\s+)?(סרטון|וידאו|סרט|אנימציה)\s*(של|על|שבו|שבה)?\s*",
    re.IGNORECASE)


class VideoError(ValueError):
    pass


@dataclass
class Clip:
    name: str
    prompt: str
    width: int
    height: int
    frames: int
    steps: int
    seed: int
    seconds: float
    created: float


def videos_dir() -> Path:
    return paths.home() / "videos"


def wants_video(text: str) -> str | None:
    m = VIDEO_REQUEST.match(text)
    if not m:
        return None
    rest = text[m.end():].strip(" .:,")
    return rest or None


def model_dir() -> Path:
    cfg = config.load()
    m = catalog.get(MODEL_ID)
    if not store.is_installed(cfg.models_path, m):
        raise VideoError(f"The video model isn't installed. Run: smarkv models download {MODEL_ID} ({m.size_gb:.1f}GB)")
    return store.model_dir(cfg.models_path, m)


def frames_for(seconds: float) -> int:
    """Wan needs 4k+1 frames; clips are 1-5 seconds."""
    n = int(round(max(1.0, min(5.0, seconds)) * FPS))
    return (n // 4) * 4 + 1


def generate(gov, prompt: str, seconds: float = 2.0, steps: int = 20, seed: int | None = None,
             wide: bool = True, on_progress: Callable[[dict], None] | None = None) -> Clip:
    prompt = prompt.strip()
    if not prompt:
        raise VideoError("Describe the video you want.")
    if len(prompt) > 1500:
        raise VideoError("That description is too long (1500 characters at most).")
    d = model_dir()
    videos_dir().mkdir(parents=True, exist_ok=True)
    w, h = (832, 480) if wide else (480, 832)
    frames, steps = frames_for(seconds), max(4, min(int(steps), 50))
    name = time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex() + ".mp4"
    worker = gov.media_for("video")
    try:
        r = worker.run("video", d, {"prompt": prompt, "width": w, "height": h, "frames": frames, "steps": steps,
                                    "seed": seed, "fps": FPS, "out": str(videos_dir() / name)},
                       on_progress=on_progress)
    except MediaError as e:
        raise VideoError(str(e)) from None
    clip = Clip(name, prompt, w, h, r.get("frames", frames), steps, r["seed"], r["seconds"], time.time())
    (videos_dir() / name).with_suffix(".json").write_text(json.dumps(asdict(clip), ensure_ascii=False))
    return clip


def gallery(limit: int = 100) -> list[Clip]:
    out = []
    for meta in sorted(videos_dir().glob("*.json"), reverse=True)[:limit]:
        try:
            out.append(Clip(**json.loads(meta.read_text())))
        except (OSError, ValueError, TypeError):
            continue
    return out
