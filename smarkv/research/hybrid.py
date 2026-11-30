"""Hybrid compute experiments: how fast does the brain run with less RAM (weights streamed from the SSD),
less GPU, or no GPU? Each setup is a real load + real generation, like `smarkv bench`.

RAM is capped with a systemd scope (cgroup MemoryMax, no swap). The model file is evicted from the OS
cache first (posix_fadvise DONTNEED), so the cap really applies and pages are read back from the SSD.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

from smarkv import config, hardware, paths
from smarkv.engine import launch, runtime
from smarkv.engine.server import LlamaServer
from smarkv.models import catalog, store

PROMPT = "Explain how a hash map works, including collisions and resizing, with a short example."
TOKENS = 128


@dataclass
class Setup:
    label: str
    ram_cap_gb: float | None = None
    overrides: dict | None = None


@dataclass
class Result:
    label: str
    ram_cap_gb: float | None
    load_s: float = 0.0
    tokens_per_sec: float = 0.0
    first_token_s: float = 0.0
    ssd_read_gb: float = 0.0
    error: str = ""


def default_setups(model: catalog.ModelEntry) -> list[Setup]:
    out = [Setup("GPU + RAM (tuned)")]
    for cap in (10, 6, 4):
        out.append(Setup(f"GPU + {cap}GB RAM + SSD", cap))
    if model.moe and model.layers:
        out.append(Setup("less GPU: all experts on CPU", None, {"n_cpu_moe": model.layers}))
    out.append(Setup("CPU only (no GPU)", None, {"n_cpu_moe": None, "cpu_only": True}))
    return out


def evict_from_cache(path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def scope_prefix(cap_gb: float | None) -> list[str]:
    if cap_gb is None:
        return []
    exe = shutil.which("systemd-run")
    if not exe:
        raise RuntimeError("Capping RAM needs systemd-run (systemd user session).")
    return [exe, "--user", "--scope", "--quiet", "-p", f"MemoryMax={int(cap_gb * 1024)}M", "-p", "MemorySwapMax=0"]


def _read_bytes(pid: int) -> int:
    try:
        for line in open(f"/proc/{pid}/io"):
            if line.startswith("read_bytes:"):
                return int(line.split()[1])
    except OSError:
        pass
    return 0


def run(model_id: str = "brain-moe", setups: list[Setup] | None = None,
        log: Callable[[str], None] = print) -> list[Result]:
    cfg = config.load()
    hw = hardware.detect(cfg.models_path)
    binary = runtime.find_server()
    model = catalog.get(model_id)
    if binary is None or not store.is_installed(cfg.models_path, model):
        raise RuntimeError(f"Needs the engine and {model_id} installed.")
    path = store.model_path(cfg.models_path, model)
    results = []
    for st in setups or default_setups(model):
        r = Result(st.label, st.ram_cap_gb)
        ov = dict(st.overrides or {})
        cpu_only = ov.pop("cpu_only", False)
        plan = launch.plan_for(model, hardware.Hardware(**{**hw.__dict__, "gpus": []}) if cpu_only else hw, cfg, ov)
        if cpu_only:
            plan.extra += ["-dev", "none"]
        evict_from_cache(path)
        server = LlamaServer(binary, plan, f"hybrid-{model_id}", prefix=scope_prefix(st.ram_cap_gb))
        try:
            r.load_s = round(server.start(timeout=900), 1)
            before = _read_bytes(server.proc.pid)
            t0 = time.monotonic()
            first = None
            n = 0
            for ev in server.stream([{"role": "user", "content": PROMPT}], thinking=False, max_tokens=TOKENS,
                                    temperature=0, seed=1):
                if ev["type"] == "content":
                    n += 1
                    first = first or time.monotonic() - t0
                elif ev["type"] == "timings":
                    r.tokens_per_sec = round(ev.get("predicted_per_second", 0), 2)
            r.first_token_s = round(first or 0, 2)
            r.ssd_read_gb = round((_read_bytes(server.proc.pid) - before) / 1024**3, 2)
        except Exception as e:
            r.error = str(e)[:200]
        finally:
            server.stop()
        log(f"{r.label:32} " + (f"failed: {r.error}" if r.error else
            f"{r.tokens_per_sec:6.2f} tok/s  first token {r.first_token_s:5.1f}s  load {r.load_s:5.1f}s  "
            f"read from SSD while answering {r.ssd_read_gb:.1f}GB"))
        results.append(r)
    out = paths.home() / "research" / "hybrid.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%d %H:%M"), "model": model_id,
                            "results": [asdict(x) for x in results]}) + "\n")
    return results
