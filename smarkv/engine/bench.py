"""Auto-benchmark: try several ways to run a model on THIS computer and keep the fastest.

What it compares (each one is a real load + real generation):
- speculative decoding: off / free n-gram / draft model on GPU / draft model on CPU
- CPU threads: physical cores vs all threads (matters for MoE experts on CPU)
- MoE on a GPU: llama.cpp's automatic --fit vs keeping only the experts of the first N layers on
  the CPU (fills VRAM more fully; measured ~16 -> ~22 tok/s on a 6GB GPU)
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from smarkv import config, hardware, paths
from smarkv.engine import launch, runtime
from smarkv.engine.server import LlamaServer, ServerError
from smarkv.models import catalog, store

PROMPTS = [
    "Explain how a hash map works, including collisions and resizing. Use a short example.",
    "Write a Python function that returns the n-th Fibonacci number iteratively, with a docstring "
    "and two example calls.",
]
GEN_TOKENS = 256
MIN_VRAM_FREE_MB = 256  # a split must leave this much VRAM free, or another app could break it


@dataclass
class Trial:
    name: str
    settings: dict
    load_s: float = 0
    tokens_per_sec: float = 0
    prompt_tokens_per_sec: float = 0
    draft_accept: float | None = None
    vram_free_mb: int | None = None
    error: str = ""


def _measure(server: LlamaServer) -> tuple[float, float, float | None]:
    server.chat([{"role": "user", "content": "Hi"}], thinking=False, max_tokens=8, temperature=0)  # warm-up
    tps, pps, acc_n, acc_ok = [], [], 0, 0
    for p in PROMPTS:
        r = server.chat([{"role": "user", "content": p}], thinking=False, max_tokens=GEN_TOKENS,
                        temperature=0.7, seed=42)
        t = r["timings"]
        tps.append(t.get("predicted_per_second", 0))
        pps.append(t.get("prompt_per_second", 0))
        acc_n += t.get("draft_n", 0) or 0
        acc_ok += t.get("draft_n_accepted", 0) or 0
    return sum(tps) / len(tps), sum(pps) / len(pps), (acc_ok / acc_n if acc_n else None)


def candidates(model: catalog.ModelEntry, hw: hardware.Hardware, has_draft: bool) -> list[tuple[str, dict]]:
    physical = max(1, hw.cpu_physical_cores)
    out = [("no speculation", {"spec": "off", "threads": physical}),
           ("n-gram speculation", {"spec": "ngram", "threads": physical})]
    if model.role == "brain" and has_draft:
        if hw.best_gpu:
            out.append(("draft model on GPU", {"spec": "draft", "draft_on_gpu": True, "threads": physical}))
        out.append(("draft model on CPU", {"spec": "draft", "draft_on_gpu": False, "threads": physical}))
    return out


def run(model_id: str | None = None, log: Callable[[str], None] = print) -> dict:
    cfg = config.load()
    hw = hardware.detect(cfg.models_path)
    binary = runtime.find_server()
    if binary is None:
        raise RuntimeError("Engine not installed. Run `smarkv engine install`.")
    if model_id:
        model = catalog.get(model_id)
    else:
        model = next((m for role in ("brain", "instant") for m in catalog.load_catalog()
                      if m.role == role and store.is_installed(cfg.models_path, m)), None)
    if model is None or not store.is_installed(cfg.models_path, model):
        raise RuntimeError("No installed model to benchmark. Run `smarkv setup` first.")
    has_draft = launch.draft_for(model, cfg) is not None

    log(f"Benchmarking {model.id} ({model.title})")
    trials: list[Trial] = []

    def trial(name: str, settings: dict) -> Trial:
        t = Trial(name, settings)
        plan = launch.plan_for(model, hw, cfg, overrides=settings)
        server = LlamaServer(binary, plan, f"bench-{model.id}")
        try:
            t.load_s = round(server.start(), 1)
            tps, pps, acc = _measure(server)
            t.tokens_per_sec, t.prompt_tokens_per_sec = round(tps, 1), round(pps, 1)
            t.draft_accept = round(acc, 2) if acc is not None else None
            gpus = hardware.detect_gpus()
            t.vram_free_mb = max((g.vram_total_mb - g.vram_used_mb for g in gpus), default=None)
            extra = f", draft accepted {t.draft_accept:.0%}" if t.draft_accept is not None else ""
            log(f"  {name:<22} {t.tokens_per_sec:6.1f} tok/s  (prompt {t.prompt_tokens_per_sec:.0f} tok/s, "
                f"load {t.load_s}s{extra})")
        except (ServerError, Exception) as e:
            t.error = str(e)[:200]
            log(f"  {name:<22} failed: {t.error}")
        finally:
            server.stop()
        trials.append(t)
        return t

    for name, settings in candidates(model, hw, has_draft):
        trial(name, settings)

    ok = [t for t in trials if not t.error]
    if not ok:
        raise RuntimeError("Every configuration failed. See ~/.smarkv/logs/ for details.")
    best = max(ok, key=lambda t: t.tokens_per_sec)

    # Threads matter when MoE experts run on the CPU: try all logical threads on the best setup.
    if model.moe and hw.cpu_threads > hw.cpu_physical_cores:
        t = trial(f"{best.name}, {hw.cpu_threads} threads", {**best.settings, "threads": hw.cpu_threads})
        if not t.error and t.tokens_per_sec > best.tokens_per_sec * 1.03:
            best = t

    if model.moe and model.layers and hw.best_gpu:
        best = _sweep_moe(model, best, trial)

    launch.save_tuning(model.id, best.settings)
    result = {"model": model.id, "time": time.strftime("%Y-%m-%d %H:%M"), "best": asdict(best),
              "trials": [asdict(t) for t in trials]}
    hist = paths.home() / "bench-history.jsonl"
    with hist.open("a") as f:
        f.write(json.dumps(result) + "\n")
    log(f"Best: {best.name} at {best.tokens_per_sec} tok/s (saved, used from now on)")
    return result


def moe_steps(layers: int) -> list[int]:
    """n_cpu_moe values to try, from mostly-CPU towards mostly-GPU."""
    return list(range(layers - 4, max(0, layers // 2) - 1, -2))


def _sweep_moe(model: catalog.ModelEntry, best: Trial, trial: Callable[[str, dict], Trial]) -> Trial:
    """Move MoE experts onto the GPU layer by layer while it gets faster and VRAM stays safe.
    Speed is not monotonic (it jumps once enough experts fit, then drops when VRAM spills), so it
    stops at the first failure, when VRAM gets too full, or two trials past a split that won."""
    found, misses = False, 0
    for n in moe_steps(model.layers):
        t = trial(f"{best.name.split(',')[0]}, experts of {n} layers on CPU",
                  {**best.settings, "n_cpu_moe": n})
        if t.error or (t.vram_free_mb is not None and t.vram_free_mb < MIN_VRAM_FREE_MB):
            break
        if t.tokens_per_sec > best.tokens_per_sec * 1.03:
            best, found, misses = t, True, 0
        elif found:
            misses += 1
            if misses >= 2:
                break
    return best
