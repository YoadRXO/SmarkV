"""Make images from text, and keep them in a local gallery (~/.smarkv/images)."""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from smarkv import config, paths
from smarkv.media.worker import MediaError
from smarkv.models import catalog, store

MODEL_ID = "image-sdxl"
SIZES = (512, 2048)
NAME_RE = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}\.png$")

# "draw a cat", "generate an image of ...", "צייר לי חתול", "תיצור תמונה של ..."
IMAGE_REQUEST = re.compile(
    r"^\s*(please\s+)?(draw|paint|sketch|illustrate|(generate|create|make|render)\s+(me\s+)?(an?\s+)?"
    r"(image|picture|photo|drawing|illustration|painting|logo|icon|wallpaper)s?(\s+of)?)\b[:,]?\s*"
    r"|^\s*(בבקשה\s+)?(צייר|תצייר|ציירי|תציירי|תיצור|צור|תצרי|צרי|תעשה|תייצר|ייצר)\s+(לי\s+)?"
    r"(תמונה|ציור|איור|לוגו)?\s*(של\s+)?",
    re.IGNORECASE)


class ImageError(ValueError):
    pass


@dataclass
class Picture:
    name: str
    prompt: str
    negative: str
    width: int
    height: int
    steps: int
    seed: int
    seconds: float
    created: float


def gallery_dir() -> Path:
    return paths.home() / "images"


def wants_image(text: str) -> str | None:
    """The image prompt if the message asks for a picture, else None."""
    m = IMAGE_REQUEST.match(text)
    if not m:
        return None
    rest = text[m.end():].strip(" .:,")
    # "a logo/icon/wallpaper for X" names the kind of picture: keep it in the prompt
    kind = re.search(r"\b(logo|icon|wallpaper)s?\b|לוגו", m.group(0), re.IGNORECASE)
    if kind and rest:
        rest = f"{kind.group(0)} {rest}"
    return rest or None


def model_dir() -> Path:
    cfg_models = config.load().models_path
    m = catalog.get(MODEL_ID)
    if not store.is_installed(cfg_models, m):
        raise ImageError(f"The image model isn't installed. Run: smarkv models download {MODEL_ID} "
                         f"({m.size_gb:.1f}GB)")
    return store.model_dir(cfg_models, m)


def _size(v: int) -> int:
    return max(SIZES[0], min(SIZES[1], int(round(v / 64)) * 64))


def generate(gov, prompt: str, negative: str = "", width: int = 1024, height: int = 1024,
             steps: int = 4, seed: int | None = None) -> Picture:
    prompt = prompt.strip()
    if not prompt:
        raise ImageError("Describe the image you want.")
    if len(prompt) > 2000:
        raise ImageError("That description is too long (2000 characters at most).")
    w, h, steps = _size(width), _size(height), max(1, min(int(steps), 8))
    d = model_dir()
    gallery_dir().mkdir(parents=True, exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S-") + os.urandom(3).hex() + ".png"
    worker = gov.media_for("image")
    try:
        r = worker.run("image", d, {"prompt": prompt, "negative": negative, "width": w, "height": h,
                                    "steps": steps, "seed": seed, "out": str(gallery_dir() / name)})
    except MediaError as e:
        raise ImageError(str(e)) from None
    pic = Picture(name, prompt, negative, w, h, steps, r["seed"], r["seconds"], time.time())
    (gallery_dir() / name).with_suffix(".json").write_text(json.dumps(asdict(pic), ensure_ascii=False))
    return pic


def gallery(limit: int = 200) -> list[Picture]:
    out = []
    for meta in sorted(gallery_dir().glob("*.json"), reverse=True)[:limit]:
        try:
            out.append(Picture(**json.loads(meta.read_text())))
        except (OSError, ValueError, TypeError):
            continue
    return out


def delete(name: str) -> bool:
    if not NAME_RE.match(name):  # only our own file names: no paths
        return False
    f = gallery_dir() / name
    existed = f.exists()
    f.unlink(missing_ok=True)
    f.with_suffix(".json").unlink(missing_ok=True)
    return existed
