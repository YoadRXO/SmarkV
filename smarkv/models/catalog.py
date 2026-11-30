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

    @property
    def size_gb(self) -> float:
        return self.size_bytes / GB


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
