"""The list of models SmarkV knows how to get."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from importlib import resources

GB = 1024**3


@dataclass(frozen=True)
class ModelEntry:
    id: str
    role: str
    title: str
    repo: str
    file: str
    size_bytes: int
    sha256: str
    license: str
    moe: bool = False
    layers: int = 0          # transformer layers (0 = unknown); MoE tuning sweeps over these
    active_fraction: float = 1.0
    profiles: list[str] = field(default_factory=list)
    revision: str = "main"   # a commit hash pins the exact files
    # More files the model needs (e.g. a vision projector, a text encoder, a VAE):
    # [{"file", "size_bytes", "sha256", optional "repo", optional "revision"}]
    extra_files: list[dict] = field(default_factory=list)
    kind: str = "llm"        # llm | embed | image | video | stt | tts (which engine runs it)
    dest: str = ""           # local name of the main file when it differs from its path in the repo

    @property
    def local_file(self) -> str:
        return self.dest or self.file

    @property
    def total_bytes(self) -> int:
        return self.size_bytes + sum(f["size_bytes"] for f in self.extra_files)

    @property
    def size_gb(self) -> float:
        return self.total_bytes / GB  # everything that gets downloaded


def load_catalog() -> list[ModelEntry]:
    text = resources.files("smarkv.models").joinpath("catalog.json").read_text(encoding="utf-8")
    return [ModelEntry(**m) for m in json.loads(text)["models"]]


def get(model_id: str) -> ModelEntry:
    for m in load_catalog():
        if m.id == model_id:
            return m
    ids = ", ".join(m.id for m in load_catalog())
    raise KeyError(f"No model '{model_id}'. Available: {ids}")


def for_profile(profile_name: str) -> list[ModelEntry]:
    return [m for m in load_catalog() if profile_name in m.profiles]
