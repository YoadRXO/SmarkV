"""Download, verify, list and remove model files on disk.

Layout: <models_dir>/<model id>/<file>
A download is only marked complete after its SHA-256 matches the catalog,
so a half-downloaded or corrupted file is never used.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
from pathlib import Path

from smarkv import net
from smarkv.models.catalog import ModelEntry

VERIFIED_MARK = ".verified"


class VerifyError(RuntimeError):
    pass


def model_dir(models_dir: Path, model: ModelEntry) -> Path:
    return models_dir / model.id


def model_path(models_dir: Path, model: ModelEntry) -> Path:
    return model_dir(models_dir, model) / model.local_file


def extra_path(models_dir: Path, model: ModelEntry, file: str) -> Path:
    return model_dir(models_dir, model) / file


def _all_files(model: ModelEntry) -> list[tuple[str, str, int, str]]:
    """(url, file name, size, sha256) for every file of the model, main file first."""
    out = [(url_for(model), model.local_file, model.size_bytes, model.sha256)]
    for f in model.extra_files:
        repo, rev = f.get("repo", model.repo), f.get("revision", model.revision if "repo" not in f else "main")
        # "dest": where it goes locally when that differs from its path in the repo (diffusers layouts)
        out.append((f"https://huggingface.co/{repo}/resolve/{rev}/{f['file']}", f.get("dest", f["file"]),
                    f["size_bytes"], f["sha256"]))
    return out


def is_installed(models_dir: Path, model: ModelEntry) -> bool:
    mark = model_dir(models_dir, model) / VERIFIED_MARK
    if not mark.exists() or not all((model_dir(models_dir, model) / name).exists()
                                    for _, name, _, _ in _all_files(model)):
        return False
    try:
        return json.loads(mark.read_text()).get("sha256") == model.sha256
    except (OSError, ValueError):
        return False


def verify(models_dir: Path, model: ModelEntry, progress: Callable[[int], None] | None = None) -> None:
    for _, name, size_expected, sha in _all_files(model):
        path = model_dir(models_dir, model) / name
        if not path.exists():
            raise VerifyError(f"{path} does not exist")
        size = path.stat().st_size
        if size != size_expected:
            raise VerifyError(f"{name}: size is {size} bytes, expected {size_expected}")
        digest = net.sha256_file(path, progress)
        if digest != sha:
            raise VerifyError(f"{name}: SHA-256 mismatch: got {digest}, expected {sha}")
    (model_dir(models_dir, model) / VERIFIED_MARK).write_text(json.dumps({"sha256": model.sha256}))


def url_for(model: ModelEntry) -> str:
    return f"https://huggingface.co/{model.repo}/resolve/{model.revision}/{model.file}"


def download(models_dir: Path, model: ModelEntry, progress: Callable[[int], None] | None = None) -> Path:
    """Download (resumable, IPv4-first) and verify. Returns the model file path."""
    target_dir = model_dir(models_dir, model)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / VERIFIED_MARK).unlink(missing_ok=True)

    files = _all_files(model)
    need = 0
    for _, name, size, _ in files:
        dest = target_dir / name
        part = dest.with_name(dest.name + ".part")
        if not (dest.exists() and dest.stat().st_size == size):
            need += size - (part.stat().st_size if part.exists() else 0)
    free = shutil.disk_usage(target_dir).free
    if free < need * 1.02:
        raise OSError(f"Not enough disk space: need {need / 1024**3:.1f}GB, have {free / 1024**3:.1f}GB free")
    for url, name, size, sha in files:
        dest = target_dir / name
        if dest.exists() and dest.stat().st_size == size and net.sha256_file(dest) == sha:
            if progress:
                progress(size)
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            net.download(url, dest, size, sha, progress)
        except net.DownloadError as e:
            raise VerifyError(f"{name}: {e}") from e
    (target_dir / VERIFIED_MARK).write_text(json.dumps({"sha256": model.sha256}))
    return model_path(models_dir, model)


def remove(models_dir: Path, model: ModelEntry) -> bool:
    d = model_dir(models_dir, model)
    if not d.exists():
        return False
    shutil.rmtree(d)
    return True


def disk_used_bytes(models_dir: Path) -> int:
    if not models_dir.exists():
        return 0
    return sum(p.stat().st_size for p in models_dir.rglob("*") if p.is_file())
