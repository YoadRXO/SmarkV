"""The user's own screenshots: SmarkV can look at the newest one by itself when asked
("what's in my last screenshot?"), instead of asking the user to attach it. Read locally, never sent anywhere.
"""

from __future__ import annotations

import base64
import os
import re
import time
from pathlib import Path

ASKS = re.compile(
    r"screen\s?shots?|screen\s?capture|print\s?screen"
    r"|צילו(?:ם|מי)\s*(?:ה)?מסך|סקרינשוט|סקרין\s?שוט|צילום\s+(?:ה)?אחרון|תמונ(?:ה|ת)\s+(?:ה)?מסך",
    re.IGNORECASE,
)
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}
MAX_BYTES = 12 * 1024 * 1024


def folders() -> list[Path]:
    """Where screenshots land: Windows (seen from WSL or natively), OneDrive, Linux/macOS desktops."""
    out: list[Path] = []
    if os.environ.get("SMARKV_SCREENSHOTS"):
        out.append(Path(os.environ["SMARKV_SCREENSHOTS"]))
    for u in user_homes():
        out += [u / "Pictures" / "Screenshots"]
        try:
            out += [*sorted(u.glob("OneDrive*/Pictures/Screenshots")), *sorted(u.glob("OneDrive*/תמונות/צילומי מסך"))]
        except OSError:
            pass
    home = Path.home()
    out += [home / "Pictures" / "Screenshots", home / "Pictures", home / "Desktop"]
    return [p for p in out if _is_dir(p)]


def _is_dir(p: Path) -> bool:
    try:
        return p.is_dir()
    except OSError:  # another Windows user's folder: not ours to read
        return False


def user_homes() -> list[Path]:
    """The Windows user folders this account can read (seen from WSL as /mnt/c/Users/<name>)."""
    out = []
    for users in (Path("/mnt/c/Users"), Path("C:/Users")):
        try:
            names = sorted(users.iterdir()) if users.is_dir() else []
        except OSError:
            continue
        for u in names:
            if u.name in ("Public", "Default", "Default User", "All Users") or not _is_dir(u) \
                    or not (_is_dir(u / "Desktop") or _is_dir(u / "Documents")):  # system accounts have neither
                continue
            try:
                next(iter(u.iterdir()), None)  # readable?
            except OSError:
                continue
            out.append(u)
    return out


def latest(max_age_days: float = 30) -> Path | None:
    newest, when = None, 0.0
    for d in folders():
        try:
            for f in d.iterdir():
                if f.suffix.lower() in IMAGE_TYPES and f.is_file():
                    m = f.stat().st_mtime
                    if m > when:
                        newest, when = f, m
        except OSError:
            continue
    if newest is None or time.time() - when > max_age_days * 86400:
        return None
    return newest


def wanted(user_texts: list[str]) -> bool:
    """Asked about a screenshot now, or a short follow-up to such a question ("can you just do it yourself?")."""
    if not user_texts:
        return False
    if ASKS.search(user_texts[-1]):
        return True
    return len(user_texts) > 1 and len(user_texts[-1].split()) <= 8 and bool(ASKS.search(user_texts[-2]))


def data_url(path: Path) -> str:
    data = path.read_bytes()
    if len(data) > MAX_BYTES:
        raise ValueError("That screenshot is too big to read.")
    return f"data:{IMAGE_TYPES[path.suffix.lower()]};base64,{base64.b64encode(data).decode()}"


def ago(path: Path) -> str:
    s = time.time() - path.stat().st_mtime
    if s < 90:
        return "just now"
    if s < 3600:
        return f"{round(s / 60)} minutes ago"
    if s < 86400:
        return f"{round(s / 3600)} hours ago"
    return f"{round(s / 86400)} days ago"
