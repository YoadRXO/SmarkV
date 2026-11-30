"""Download, verify, list and remove model files on disk.

Layout: <models_dir>/<model id>/<file>
A download is only marked complete after its SHA-256 matches the catalog,
so a half-downloaded or corrupted file is never used.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from collections.abc import Callable
from pathlib import Path

from smarkv.models.catalog import ModelEntry

VERIFIED_MARK = ".verified"
CHUNK = 8 * 1024 * 1024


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


def sha256_file(path: Path, progress: Callable[[int], None] | None = None) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(CHUNK):
            h.update(chunk)
            if progress:
                progress(len(chunk))
    return h.hexdigest()


def verify(models_dir: Path, model: ModelEntry, progress: Callable[[int], None] | None = None) -> None:
    path = model_path(models_dir, model)
    if not path.exists():
        raise VerifyError(f"{path} does not exist")
    size = path.stat().st_size
    if size != model.size_bytes:
        raise VerifyError(f"size is {size} bytes, expected {model.size_bytes}")
    digest = sha256_file(path, progress)
    if digest != model.sha256:
        raise VerifyError(f"SHA-256 mismatch: got {digest}, expected {model.sha256}")
    (model_dir(models_dir, model) / VERIFIED_MARK).write_text(json.dumps({"sha256": digest}))


def download(models_dir: Path, model: ModelEntry, progress: Callable[[int], None] | None = None) -> Path:
    """Download (resumable) and verify. Returns the model file path."""
    from huggingface_hub import hf_hub_download  # heavy import, only when needed

    target_dir = model_dir(models_dir, model)
    target_dir.mkdir(parents=True, exist_ok=True)
    (target_dir / VERIFIED_MARK).unlink(missing_ok=True)

    free = shutil.disk_usage(target_dir).free
    if free < model.size_bytes * 1.05:
        raise OSError(f"Not enough disk space: need {model.size_bytes / 1024**3:.1f}GB, "
                      f"have {free / 1024**3:.1f}GB free")

    hf_hub_download(repo_id=model.repo, filename=model.file, local_dir=target_dir)
    verify(models_dir, model, progress)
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
