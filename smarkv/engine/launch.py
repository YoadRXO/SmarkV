"""Turn a model + this computer into a LaunchPlan, using the auto-benchmark results when available."""

from __future__ import annotations

import json
from pathlib import Path

from smarkv import hardware, paths
from smarkv.config import Config
from smarkv.engine.server import LaunchPlan
from smarkv.models import catalog, store

DEFAULT_CTX = 16384


def tuning_file() -> Path:
    return paths.home() / "tuning.json"


def load_tuning() -> dict:
    try:
        return json.loads(tuning_file().read_text())
    except (OSError, ValueError):
        return {}


def save_tuning(model_id: str, settings: dict) -> None:
    data = load_tuning()
    data[model_id] = settings
    tuning_file().parent.mkdir(parents=True, exist_ok=True)
    tuning_file().write_text(json.dumps(data, indent=2) + "\n")


def draft_for(model: catalog.ModelEntry, cfg: Config) -> catalog.ModelEntry | None:
    """The draft model for speculative decoding, if it's installed (brain only)."""
    if model.role != "brain":
        return None
    for m in catalog.load_catalog():
        if m.role == "draft" and store.is_installed(cfg.models_path, m):
            return m
    return None


def plan_for(model: catalog.ModelEntry, hw: hardware.Hardware, cfg: Config,
             overrides: dict | None = None, lora: Path | None = None) -> LaunchPlan:
    tuned = {**load_tuning().get(model.id, {}), **(overrides or {})}
    threads = tuned.get("threads") or cfg.cpu_threads or hardware.default_threads(hw)
    gpu = hw.best_gpu
    plan = LaunchPlan(
        model_path=store.model_path(cfg.models_path, model),
        ctx=tuned.get("ctx", DEFAULT_CTX),
        parallel=tuned.get("parallel", 2 if model.role == "brain" else 1),
        threads=threads,
        threads_batch=tuned.get("threads_batch", hw.cpu_threads),
        gpu_layers=None if gpu else 0,           # GPU: llama.cpp --fit decides; CPU-only: none
        n_cpu_moe=tuned.get("n_cpu_moe") if gpu else None,
        fit_margin_mb=cfg.vram_reserve_mb,
        flash_attn=True,
    )
    # Untuned default: n-gram (free, never slower). A draft model can cost more than it saves when it
    # takes VRAM from the main model (measured 3-9x slower on a 6GB GPU), so only the benchmark picks it.
    spec = tuned.get("spec", "ngram" if model.role == "brain" else "off")
    draft = draft_for(model, cfg) if spec == "draft" else None
    if spec == "draft" and draft:
        plan.spec = "draft"
        plan.draft_path = store.model_path(cfg.models_path, draft)
        plan.draft_on_gpu = tuned.get("draft_on_gpu", bool(gpu))
        plan.draft_max = tuned.get("draft_max", 16)
    elif spec in ("draft", "ngram"):
        plan.spec = "ngram"  # no draft model available: free n-gram speculation instead
    if lora:
        plan.extra += ["--lora", str(lora)]  # a personal adapter trained on the user's files
    for f in model.extra_files:
        if "mmproj" in f["file"]:  # vision: the image encoder that turns pictures into tokens
            plan.extra += ["--mmproj", str(store.extra_path(cfg.models_path, model, f["file"]))]
            if not gpu:
                plan.extra += ["--no-mmproj-offload"]
    return plan
