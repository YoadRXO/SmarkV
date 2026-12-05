"""Files on the user's own computer, as tools the brain can call: find a file by name, open it, and (when asked)
write or edit a text file such as code.

Only inside the user's own folders (their Windows user folder seen from WSL, and the Linux home).
Documents come back as text; a picture comes back as an image the brain looks at (it has a vision encoder).
Nothing leaves the computer.
"""

from __future__ import annotations

import json
import os
import re
import threading
import time
from pathlib import Path

from smarkv import paths
from smarkv.kb import extract
from smarkv.tools import screens

IMAGES = screens.IMAGE_TYPES
SKIP_DIRS = {"AppData", "node_modules", ".git", "__pycache__", ".cache", "site-packages", "$Recycle.Bin", ".venv",
             "venv", "Application Data", "Local Settings", ".smarkv", ".cargo", ".npm", ".rustup", "snap"}
MAX_TEXT = 15000      # characters of a document given to the model at once
SEARCH_SECONDS = 10.0  # a search never blocks the answer for long
MAX_DEPTH = 6

FIND_SPEC = {"type": "function", "function": {
    "name": "find_files",
    "description": "Find files on the user's computer (Desktop, Documents, Downloads, Pictures, OneDrive...) by "
                   "words in the file name, newest first. Use it whenever the user mentions a file, document, "
                   "picture or screenshot of theirs. Leave `name` empty to list the newest files of a kind.",
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "description": "words that appear in the file name, any language; may be empty"},
        "kind": {"type": "string", "enum": ["any", "document", "image"], "description": "what kind of file"},
        "folder": {"type": "string", "description": "optional: a word in the folder path, e.g. Downloads, "
                                                    "Screenshots, Desktop"}},
        "required": []}}}
OPEN_SPEC = {"type": "function", "function": {
    "name": "open_file",
    "description": "Open a file found with find_files and read it: documents (PDF, Word, text, code...) come back as "
                   "text, pictures are shown to you so you can see them.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "the full path exactly as find_files returned it"}},
        "required": ["path"]}}}
LIST_SPEC = {"type": "function", "function": {
    "name": "list_folder",
    "description": "Look inside a folder on the user's computer: its files and subfolders, newest first. Give a full "
                   "path, or a folder name like Downloads, Desktop, Documents, Pictures, Screenshots (Hebrew names "
                   "like הורדות, שולחן העבודה, מסמכים, תמונות work too), or a folder from an earlier result.",
    "parameters": {"type": "object", "properties": {
        "folder": {"type": "string", "description": "a full path or a folder name"}},
        "required": ["folder"]}}}
WRITE_SPEC = {"type": "function", "function": {
    "name": "write_file",
    "description": "Create a text file (code, notes, data...) in the user's own folders, e.g. a Python script they "
                   "asked you to write. Only when the user asked you to save or create a file. An existing file is "
                   "replaced only with overwrite=true (a backup copy is kept).",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "full path of the file, e.g. /home/user/project/main.py or "
                                                  "C:\\Users\\name\\Desktop\\script.py"},
        "content": {"type": "string", "description": "the whole text of the file"},
        "overwrite": {"type": "boolean", "description": "replace the file if it exists (only if the user asked)"}},
        "required": ["path", "content"]}}}
EDIT_SPEC = {"type": "function", "function": {
    "name": "edit_file",
    "description": "Change part of a text file in the user's folders (fix a bug, change a function): `old` must be "
                   "copied exactly from the file (open_file it first) and appear in it once; it is replaced by `new`. "
                   "A backup copy is kept. Only when the user asked you to change the file.",
    "parameters": {"type": "object", "properties": {
        "path": {"type": "string", "description": "the full path of the file"},
        "old": {"type": "string", "description": "the exact text to replace"},
        "new": {"type": "string", "description": "the text to put instead"}},
        "required": ["path", "old", "new"]}}}
SPECS = [FIND_SPEC, OPEN_SPEC, LIST_SPEC, WRITE_SPEC, EDIT_SPEC]
MAX_WRITE = 2_000_000
HINT = ("You can reach the user's own files and folders with list_folder, find_files and open_file, and, when they "
        "ask you to save, create or change a file (e.g. code), with write_file and edit_file. When "
        "they mention a folder, file, document, picture or screenshot of theirs (\"what's in my Downloads\", \"my CV\", "
        "\"the PDF from yesterday\"), go and look yourself instead of asking them to upload it. Say which file you used.")



def roots() -> list[Path]:
    out = list(screens.user_homes())
    home = Path.home()
    if home not in out:
        out.append(home)
    return out


def _allowed(p: Path) -> bool:
    try:
        rp = p.resolve()
    except OSError:
        return False
    return any(rp == r.resolve() or r.resolve() in rp.parents for r in roots())


def _kind_ok(p: Path, kind: str) -> bool:
    if kind == "image":
        return p.suffix.lower() in IMAGES
    if kind == "document":
        return extract.supported(p)
    return p.suffix.lower() in IMAGES or extract.supported(p)


PRIORITY = ["Desktop", "Downloads", "Pictures", "OneDrive*", "Documents", "Videos", "Music"]


def _starts(root: Path, fold: str) -> list[Path]:
    """Where to look, most likely first: big folders (Documents can hold tens of thousands of files) come after
    the usual places, so a file in Downloads is found before the time runs out. The rest of the home folder last."""
    dirs: list[Path] = []
    for pat in PRIORITY:
        try:
            dirs += [d for d in sorted(root.glob(pat)) if d.is_dir()]
        except OSError:
            continue
    if fold:  # a folder the user named: look there first
        dirs.sort(key=lambda d: fold not in d.name.lower())
    return dirs + [root]


def _walk(start: Path, root: Path, done: set[Path], deadline: float | None):
    """(path, mtime) of the files under `start`, skipping app data and hidden folders."""
    base_depth = len(start.parts)
    for dirpath, dirnames, filenames in os.walk(start, onerror=lambda e: None):
        if deadline is not None and time.monotonic() > deadline:
            return
        here = Path(dirpath)
        depth = len(here.parts) - base_depth
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
                       and depth < MAX_DEPTH and not (start == root and (here / d).resolve() in done)]
        for f in filenames:
            p = here / f
            if p.suffix.lower() in IMAGES or extract.supported(p):
                try:
                    yield p, p.stat().st_mtime
                except OSError:
                    continue


class _Index:
    """Every document and picture in the user's folders, listed in the background (Documents alone can hold
    tens of thousands of files: walking it on each question took over 20 s). Searches read this list."""

    def __init__(self):
        self.entries: dict[Path, float] = {}
        self.built = 0.0
        self.lock = threading.Lock()
        self.thread: threading.Thread | None = None
        self.loaded = False

    def path(self) -> Path:
        return paths.home() / "data" / "file-index.json"

    def load(self) -> None:
        """The list from the last run, so a restart doesn't wait minutes for a new one."""
        self.loaded = True
        try:
            d = json.loads(self.path().read_text(encoding="utf-8"))
            self.entries = {Path(p): m for p, m in d["entries"]}
            self.built = d["built"]
        except (OSError, ValueError, KeyError):
            pass

    def ensure(self) -> None:
        if not self.loaded:
            self.load()
        if not self.fresh():
            self.refresh()

    def refresh(self, wait: bool = False) -> None:
        with self.lock:
            if self.thread and self.thread.is_alive():
                running = self.thread
            else:
                running = self.thread = threading.Thread(target=self._build, name="smarkv-file-index", daemon=True)
                running.start()
        if wait:
            running.join()

    def _build(self) -> None:
        entries: dict[Path, float] = {}
        for root in roots():
            starts = _starts(root, "")
            done = {d.resolve() for d in starts[:-1]}
            for start in starts:
                for p, m in _walk(start, root, done, None):
                    entries[p] = m
                    if len(entries) >= MAX_INDEX:
                        break
        self.entries, self.built = entries, time.time()
        try:
            self.path().parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path().with_suffix(".tmp")
            tmp.write_text(json.dumps({"built": self.built, "entries": [[str(p), m] for p, m in entries.items()]},
                                      ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.path())
        except OSError:
            pass

    def fresh(self) -> bool:
        return bool(self.built) and time.time() - self.built < INDEX_MAX_AGE


INDEX = _Index()
MAX_INDEX = 300_000
INDEX_MAX_AGE = 60 * 60  # rebuilding reads every folder (minutes on a Windows drive): at most hourly


def _score(name: str, words: list[str]) -> int:
    tokens = re.split(r"[^\w]+", name)
    return sum(2 if w in tokens else 1 if any(t.startswith(w) for t in tokens) else 0 for w in words)


def find(name: str = "", kind: str = "any", folder: str = "", limit: int = 12) -> list[dict]:
    words = [w for w in name.lower().replace("_", " ").replace("-", " ").split() if w]
    fold = folder.lower().strip()
    found: dict[Path, float] = {}
    # 1. the places new files land (fast): a screenshot taken a moment ago is found
    deadline = time.monotonic() + SEARCH_SECONDS
    for root in roots():
        quick = [d for d in _starts(root, fold)[:-1] if d.name.split()[0] in ("Desktop", "Downloads", "Pictures")
                 or (fold and fold in d.name.lower())]
        for start in quick:
            for p, m in _walk(start, start, set(), deadline):
                found[p] = m
    # 2. everything else, from the index (rebuilt in the background when old; a live search only before the first)
    INDEX.ensure()
    if INDEX.entries:
        found = {**INDEX.entries, **found}
    else:
        for root in roots():
            starts = _starts(root, fold)
            done = {d.resolve() for d in starts[:-1]}
            for start in starts:
                for p, m in _walk(start, root, done, deadline):
                    found[p] = m
    hits = []
    for p, m in found.items():
        low = p.name.lower().replace("_", " ").replace("-", " ")
        if words and not all(w in low for w in words):  # or the words name its folder
            low = low + " " + p.parent.name.lower().replace("_", " ").replace("-", " ")
        if words and not all(w in low for w in words):
            continue
        if fold and fold not in str(p.parent).lower():
            continue
        if not _kind_ok(p, kind):
            continue
        hits.append((_score(low, words), m, p))
    hits.sort(key=lambda x: (-x[0], -x[1]))  # whole-word matches first ("lease" before "release"), then newest
    out = []
    for _, m, p in hits[:limit]:
        try:
            size = max(1, p.stat().st_size // 1024)
        except OSError:
            continue  # deleted since it was listed
        out.append({"path": str(p), "name": p.name, "size_kb": size,
                    "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(m))})
    return out


def open_path(path: str) -> dict:
    """{"kind": "text", "text"} or {"kind": "image", "url", "name"} or {"kind": "error", "text"}."""
    p = Path(from_windows(path))
    if not p.is_absolute() or not _allowed(p):
        return {"kind": "error", "text": "That path isn't in the user's own folders. Use a path from find_files."}
    if not p.is_file():
        return {"kind": "error", "text": f"No such file: {path}. Search again with find_files."}
    if p.suffix.lower() in IMAGES:
        try:
            return {"kind": "image", "url": screens.data_url(p), "name": p.name}
        except (OSError, ValueError) as e:
            return {"kind": "error", "text": f"Couldn't open the picture: {e}"}
    try:
        text = extract.extract(p)
    except extract.ExtractError as e:
        return {"kind": "error", "text": str(e)}
    more = f"\n\n[... the file continues: {len(text) - MAX_TEXT} more characters not shown]" if len(text) > MAX_TEXT else ""
    return {"kind": "text", "text": f"File: {p.name}\n\n{text[:MAX_TEXT]}{more}", "name": p.name}


HEBREW_FOLDERS = {"הורדות": "Downloads", "ההורדות": "Downloads", "שולחן העבודה": "Desktop", "שולחן עבודה": "Desktop",
                  "מסמכים": "Documents", "המסמכים": "Documents", "תמונות": "Pictures", "התמונות": "Pictures",
                  "צילומי מסך": "Screenshots", "סרטונים": "Videos", "וידאו": "Videos", "מוזיקה": "Music"}


def from_windows(path: str) -> str:
    """C:\\Users\\x or C:/Users/x -> /mnt/c/Users/x when SmarkV runs in WSL (models often write Windows paths)."""
    m = re.match(r"^([A-Za-z]):[\\/](.*)$", path.strip())
    if m and Path("/mnt/c").is_dir():
        return f"/mnt/{m.group(1).lower()}/" + m.group(2).replace("\\", "/")
    return path


def resolve_folder(name: str) -> list[Path]:
    """Folders matching a full path or a name (English or Hebrew), most likely first."""
    name = from_windows(name.strip())
    if not name.strip("/\\ "):
        return []
    p = Path(name)
    if not p.is_absolute():
        name = name.strip("/\\ ")
    if p.is_absolute():
        return [p] if _allowed(p) and p.is_dir() else []
    want = HEBREW_FOLDERS.get(name, name).lower()
    found: list[Path] = []
    for root in roots():
        for cand in [root / HEBREW_FOLDERS.get(name, name), *(_starts(root, ""))]:
            try:
                if cand.is_dir() and cand.name.lower() == want and cand not in found:
                    found.append(cand)
            except OSError:
                continue
        if not found:  # a subfolder in the usual places, found live (a folder made a minute ago isn't indexed yet)
            deadline = time.monotonic() + 3.0
            for start in [d for d in _starts(root, "")[:-1] if d.name.split()[0] in ("Desktop", "Downloads",
                                                                                     "Documents", "Pictures")]:
                base = len(start.parts)
                for dirpath, dirnames, _ in os.walk(start, onerror=lambda e: None):
                    if time.monotonic() > deadline:
                        break
                    dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS and not d.startswith(".")
                                   and len(Path(dirpath).parts) - base < 3]
                    for d in dirnames:
                        if d.lower() == want:
                            found.append(Path(dirpath) / d)
        if not found:  # deeper: look through the index's folders
            INDEX.ensure()
            for f in INDEX.entries:
                for parent in f.parents:
                    if parent.name.lower() == want and parent not in found and _allowed(parent):
                        found.append(parent)
                    if len(found) >= 5:
                        break
    return found


def list_folder(name: str, limit: int = 60) -> dict:
    """{"folder", "items": [...], "more", "others"} or {"error"}."""
    folders = resolve_folder(name)
    if not folders:
        return {"error": f"No folder called {name!r} in the user's folders. Try find_files, or a full path."}
    d = folders[0]
    entries = []
    try:
        for e in d.iterdir():
            if e.name.startswith(".") or e.name in ("desktop.ini", "Thumbs.db"):
                continue
            try:
                st = e.stat()
            except OSError:
                continue
            entries.append((st.st_mtime, e, st.st_size, e.is_dir()))
    except OSError as e:
        return {"error": f"Couldn't open {d}: {e.strerror or e}"}
    entries.sort(key=lambda x: (not x[3], -x[0]))  # folders first, then newest files
    items = [{"name": e.name + ("/" if is_dir else ""), "modified": time.strftime("%Y-%m-%d %H:%M", time.localtime(m)),
              **({} if is_dir else {"size_kb": max(1, size // 1024)})} for m, e, size, is_dir in entries[:limit]]
    return {"folder": str(d), "items": items, "more": max(0, len(entries) - limit),
            "others": [str(f) for f in folders[1:4]]}


def mentions_files(text: str) -> bool:
    """The question refers to a file of the user's: give the brain the file tools (and no tiny model)."""
    return bool(_MENTIONS.search(text))


_MENTIONS = re.compile(
    r"\b(files?|documents?|docs?|pdf|docx|word file|spreadsheet|folder|desktop|downloads?|pictures?|photos?|images?|"
    r"screen\s?shots?|my (cv|resume|notes|homework|essay|report))\b"
    r"|קובץ|קבצים|מסמך|מסמכים|תיקי?ה|תיקייה|שולחן העבודה|הורדות|תמונה|תמונות|צילום|צילומי|סקרינשוט|פי די אף|קורות חיים|"
    r"הסיכום שלי|המחברת|העבודה שלי|\.pdf|\.docx|\.png|\.jpg",
    re.IGNORECASE,
)


def backups_dir() -> Path:
    return paths.home() / "backups"


def _backup(p: Path) -> Path:
    d = backups_dir()
    d.mkdir(parents=True, exist_ok=True)
    b = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{p.name}"
    n = 1
    while b.exists():
        b, n = d / f"{time.strftime('%Y%m%d-%H%M%S')}-{n}-{p.name}", n + 1
    b.write_bytes(p.read_bytes())
    return b


def _writable(path: str) -> tuple[Path | None, str]:
    p = Path(from_windows(path)).expanduser()
    if not p.is_absolute():
        return None, "Give a full path (e.g. /home/<user>/project/file.py or C:\\Users\\<name>\\Desktop\\file.py)."
    if not _allowed(p) or paths.home().resolve() in p.resolve().parents:
        return None, "That path isn't in the user's own folders: files can only be written there."
    if any(part in (".git",) for part in p.parts):
        return None, "Files inside .git are not changed."
    return p, ""


def read_python(path: str) -> dict:
    """{"ok", "text"}: the exact text of one of the user's Python files, to run it in the sandbox."""
    p = Path(from_windows(path)).expanduser()
    if not p.is_absolute() or not _allowed(p):
        return {"ok": False, "text": "That path isn't in the user's own folders."}
    if p.suffix.lower() != ".py" or not p.is_file():
        return {"ok": False, "text": f"No Python file at {path}."}
    try:
        return {"ok": True, "text": p.read_text(encoding="utf-8"), "name": p.name}
    except (OSError, UnicodeDecodeError) as e:
        return {"ok": False, "text": f"Couldn't read {p}: {e}"}


def write_file(path: str, content: str, overwrite: bool = False) -> dict:
    """{"ok", "text"}: create a text file (or replace one, keeping a backup)."""
    p, err = _writable(path)
    if p is None:
        return {"ok": False, "text": err}
    if len(content) > MAX_WRITE:
        return {"ok": False, "text": "That's too much text for one file."}
    if p.is_dir():
        return {"ok": False, "text": f"{p} is a folder. Give a file name inside it."}
    backup = None
    if p.exists():
        if not overwrite:
            return {"ok": False, "text": f"{p} already exists. Use edit_file to change part of it, or overwrite=true "
                                         "only if the user asked to replace it."}
        backup = _backup(p)
    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
    except OSError as e:
        return {"ok": False, "text": f"Couldn't write {p}: {e}"}
    note = f" (the old version is saved as {backup})" if backup else ""
    return {"ok": True, "text": f"Saved {p} ({len(content.splitlines())} lines){note}.", "path": str(p)}


def edit_file(path: str, old: str, new: str) -> dict:
    """{"ok", "text"}: replace one exact piece of a text file, keeping a backup."""
    p, err = _writable(path)
    if p is None:
        return {"ok": False, "text": err}
    if not p.is_file():
        return {"ok": False, "text": f"No such file: {p}."}
    try:
        text = p.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as e:
        return {"ok": False, "text": f"Couldn't read {p} as text: {e}"}
    n = text.count(old) if old else 0
    if n != 1:
        return {"ok": False, "text": ("The text to replace isn't in the file" if n == 0 else
                                      f"The text to replace appears {n} times") +
                ": open_file it and copy a longer, exact, unique piece."}
    backup = _backup(p)
    p.write_text(text.replace(old, new, 1), encoding="utf-8")
    return {"ok": True, "text": f"Changed {p} (the old version is saved as {backup}).", "path": str(p)}
