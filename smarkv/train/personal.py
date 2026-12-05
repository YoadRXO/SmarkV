"""Your personal model: the fast model + an adapter trained on your files.

Adapters live in ~/.smarkv/adapters/<name>.gguf with a small registry (adapters.json) that says which
one is active. The pipeline: make examples with the brain -> free the GPU -> train -> convert -> activate.
"""

from __future__ import annotations

import json
import shutil
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from smarkv import paths
from smarkv.engine import effort
from smarkv.kb.store import KnowledgeBase
from smarkv.train import data as train_data
from smarkv.train import env


@dataclass
class Adapter:
    name: str
    file: str
    created: float
    examples: int
    eval_before: float | None = None
    eval_after: float | None = None
    base: str = env.BASE_MODEL_ID
    files: list[str] = field(default_factory=list)  # the files it learned (names), for "Learned ✓" in the UI


def adapters_dir() -> Path:
    return paths.home() / "adapters"


def runs_dir() -> Path:
    return paths.home() / "train" / "runs"


def _registry_path() -> Path:
    return adapters_dir() / "adapters.json"


def _load() -> dict:
    try:
        return json.loads(_registry_path().read_text())
    except (OSError, ValueError):
        return {"active": None, "adapters": {}}


def _save(reg: dict) -> None:
    adapters_dir().mkdir(parents=True, exist_ok=True)
    tmp = _registry_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, indent=2) + "\n")
    tmp.replace(_registry_path())


def list_adapters() -> list[Adapter]:
    reg = _load()
    return sorted((Adapter(**a) for a in reg["adapters"].values()), key=lambda a: a.created, reverse=True)


def active() -> Adapter | None:
    reg = _load()
    a = reg["adapters"].get(reg.get("active") or "")
    return Adapter(**a) if a and Path(a["file"]).exists() else None


def activate(name: str | None) -> None:
    reg = _load()
    if name is not None and name not in reg["adapters"]:
        raise KeyError(name)
    reg["active"] = name
    _save(reg)


def remove(name: str) -> bool:
    reg = _load()
    a = reg["adapters"].pop(name, None)
    if not a:
        return False
    Path(a["file"]).unlink(missing_ok=True)
    if reg.get("active") == name:
        reg["active"] = None
    _save(reg)
    shutil.rmtree(runs_dir() / name, ignore_errors=True)
    return True


def register(a: Adapter, make_active: bool = True) -> None:
    reg = _load()
    reg["adapters"][a.name] = asdict(a)
    if make_active:
        reg["active"] = a.name
    _save(reg)


def run(gov, kb: KnowledgeBase, *, file_ids: list[int] | None = None, data_file: Path | None = None,
        max_passages: int = 40, per_passage: int = 3, epochs: float = 3.0,
        cancel: Callable[[], bool] | None = None, name_prefix: str = "personal",
        activate: bool = True, lr: float = 2e-4) -> Iterator[dict]:
    """The whole "Train" button. Yields progress events; raises env.TrainerError / ValueError on failure."""
    if not env.status().ready:
        raise env.TrainerError("The trainer isn't installed yet. Run `smarkv train setup` first.")
    name = time.strftime(f"{name_prefix}-%Y%m%d-%H%M%S")
    run_dir = runs_dir() / name
    run_dir.mkdir(parents=True, exist_ok=True)

    # 1. Examples: from the user's file, or written by the brain from their files.
    if data_file:
        examples = train_data.count_examples(data_file)
        learned = []
        shutil.copyfile(data_file, run_dir / "data.jsonl")
        yield {"event": "data_done", "examples": examples, "file": str(run_dir / "data.jsonl"), "seconds": 0}
    else:
        passages = train_data.pick_passages(kb, file_ids, max_passages)
        learned = sorted({name for name, _ in passages})
        # A short file has few passages: ask more questions about each, so one page of notes is enough to learn from.
        per_passage = max(per_passage, min(10, -(-24 // len(passages))))
        if not passages:
            raise ValueError("No files to learn from. Add some first (smarkv kb add, or the Files panel).")
        model, _ = gov.model_for(effort.LEVELS["normal"])  # the best writer installed
        yield {"event": "status", "text": f"Writing practice questions from {len(passages)} passages with {model.id}..."}
        server = gov.ensure(model)
        examples = 0
        for ev in train_data.generate(server, passages, run_dir / "data.jsonl", per_passage, cancel=cancel):
            examples = ev["examples"]
            yield ev
    if examples < 8:
        raise ValueError(f"Only {examples} training examples: add more (or longer) files and try again.")
    if not data_file:
        # One adapter is active at a time: every training on the user's files also includes the verified general
        # examples (smarkv research teach), so learning the files never undoes what made the model smarter.
        from smarkv.research import teach
        general = teach.verified_examples()
        if general:
            with (run_dir / "data.jsonl").open("a", encoding="utf-8") as f:
                for ex in general:
                    f.write(json.dumps({"messages": ex["messages"]}, ensure_ascii=False) + "\n")
            examples += len(general)
            yield {"event": "status", "text": f"Adding {len(general)} verified general examples, so SmarkV stays smart."}

    # 2-3. Train on a free GPU. Holding the governor lock keeps chat from loading a model meanwhile.
    with gov.lock:
        gov.unload()
        gov.embedder.stop()
        gov.media.stop()   # image/video models and Whisper hold GPU memory training needs
        gov.stop_voice()
        yield {"event": "status", "text": f"Training on {examples} examples (the chat is paused meanwhile)..."}
        result: dict = {}
        for ev in env.train(run_dir / "data.jsonl", run_dir / "adapter", epochs=epochs, lr=lr, cancel=cancel):
            if ev.get("event") == "done":
                result = ev
            yield ev
        gov.touch()

    # 4. Convert for llama.cpp and make it the active personal model.
    yield {"event": "status", "text": "Packing the trained adapter..."}
    out = adapters_dir() / f"{name}.gguf"
    adapters_dir().mkdir(parents=True, exist_ok=True)
    env.convert(run_dir / "adapter", out)
    a = Adapter(name=name, file=str(out), created=time.time(), examples=examples,
                eval_before=result.get("eval_before"), eval_after=result.get("eval_after"), files=learned)
    register(a, make_active=activate)
    yield {"event": "trained", **asdict(a)}
