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
    return model_dir(models_dir, model) / model.file


def is_installed(models_dir: Path, model: ModelEntry) -> bool:
    mark = model_dir(models_dir, model) / VERIFIED_MARK
    if not mark.exists() or not model_path(models_dir, model).exists():
        return False
    try:
        return json.loads(mark.read_text()).get("sha256") == model.sha256
    except (OSError, ValueError):
        return False


def verify(models_dir: Path, model: ModelEntry, progress: Callable[[int], None] | None = None) -> None:
    path = model_path(models_dir, model)
    if not path.exists():
        raise VerifyError(f"{path} does not exist")
    size = path.stat().st_size
    if size != model.size_bytes:
        raise VerifyError(f"size is {size} bytes, expected {model.size_bytes}")
    digest = net.sha256_file(path, progress)
    if digest != model.sha256:
        raise VerifyError(f"SHA-256 mismatch: got {digest}, expected {model.sha256}")
    (model_dir(models_dir, model) / VERIFIED_MARK).write_text(json.dumps({"sha256": digest}))


def url_for(model: ModelEntry) -> str:
    return f"https://huggingface.co/{model.repo}/resolve/main/{model.file}"


def download(models_dir: Path, model: ModelEntry, progress: Callable[[int], None] | None = None) -> Path:
    """Download (resumable, IPv4-first) and verify. Returns the model file path."""
    target_dir = model_dir(models_dir, model)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / VERIFIED_MARK).unlink(missing_ok=True)

    part = model_path(models_dir, model).with_name(model.file + ".part")
    have = part.stat().st_size if part.exists() else 0
    free = shutil.disk_usage(target_dir).free
    if free < (model.size_bytes - have) * 1.02:
        raise OSError(f"Not enough disk space: need {(model.size_bytes - have) / 1024**3:.1f}GB, "
                      f"have {free / 1024**3:.1f}GB free")
    try:
        net.download(url_for(model), model_path(models_dir, model), model.size_bytes, model.sha256, progress)
    except net.DownloadError as e:
        raise VerifyError(str(e)) from e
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
