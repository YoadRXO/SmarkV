"""The resource governor.

- Keeps at most ONE heavy model loaded (swaps when another is needed).
- Refuses to load anything that would go over the RAM limit.
- Unloads the model after it sits idle, so idle SmarkV uses almost nothing.
- Reports live RAM / VRAM / CPU use.
- Picks which model answers each effort level, avoiding needless swaps.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psutil

from smarkv import budget, config, hardware
from smarkv.engine import launch, runtime
from smarkv.engine.effort import LEVELS, Level
from smarkv.engine.server import LlamaServer, ServerError
from smarkv.kb.embedder import Embedder
from smarkv.models import catalog, store

GB = 1024**3
VOICE_VRAM_MB = 2200  # Whisper large-v3-turbo in fp16 + working memory


class GovernorError(RuntimeError):
    pass


@dataclass
class Stats:
    ram_used_gb: float          # SmarkV processes only: memory they really hold (not reclaimable)
    ram_cache_gb: float         # model file mapped from disk: the OS can reclaim it any time
    ram_system_free_gb: float
    ram_limit_gb: float
    vram_used_gb: float
    vram_total_gb: float
    cpu_percent: float
    loaded: str | None
    idle_seconds: float


class Governor:
    def __init__(self, idle_unload_s: float | None = None):
        self.cfg = config.load()
        self.hw = hardware.detect(self.cfg.models_path)
        self.binary = runtime.find_server()
        self.server: LlamaServer | None = None
        self.model: catalog.ModelEntry | None = None
        self.lora: Path | None = None  # adapter loaded on top of self.model (personal model)
        self.last_used = time.monotonic()
        self.idle_unload_s = idle_unload_s if idle_unload_s is not None else self.cfg.idle_unload_minutes * 60
        self.lock = threading.RLock()
        self.busy = 0
        self.embedder = Embedder(self.binary, self.cfg.models_path, self.hw)  # small, CPU unless indexing
        from smarkv.media.worker import MediaWorker
        self.media = MediaWorker()  # image / video models (GPU environment), one heavy thing at a time
        self.voice = MediaWorker()  # speech to text; small enough to share the GPU with the fast model
        self.voice_device: str | None = None
        self._stop = threading.Event()
        self._watcher = threading.Thread(target=self._watch, daemon=True)
        self._watcher.start()

    # --- which model -----------------------------------------------------------

    def installed(self, role: str, allow_ssd: bool = True) -> catalog.ModelEntry | None:
        ok = ("fast", "ok", "ssd") if allow_ssd else ("fast", "ok")
        for m in catalog.load_catalog():
            if m.role == role and store.is_installed(self.cfg.models_path, m):
                if budget.plan_fit(m, self.hw, self.cfg).verdict in ok:
                    return m
        return None

    def model_for(self, level: Level) -> tuple[catalog.ModelEntry, Level]:
        """Choose the model for a level. Returns (model, level actually used)."""
        brain, fast = self.installed("brain"), self.installed("instant")
        if level.role == "instant":
            # The brain without thinking is also fast: never swap it out just for "hi".
            if self.model and self.model.role == "brain":
                return self.model, level
            if fast:
                return fast, level
            if brain:
                return brain, level
        else:
            streamed = brain is not None and budget.plan_fit(brain, self.hw, self.cfg).verdict == "ssd"
            if streamed and fast and not level.thinking:
                # On this machine the brain would stream from the SSD (2-6 words/s): everyday answers
                # come from the fast model; Deep/Max still use the brain for its accuracy.
                return fast, level
            if brain:
                return brain, level
            if fast:  # weaker machine / brain not downloaded: best effort with the fast model
                return fast, level
        raise GovernorError("No model installed. Run `smarkv setup` first.")

    # --- loading ---------------------------------------------------------------

    def ensure(self, model: catalog.ModelEntry, on_status=None, lora: Path | None = None) -> LlamaServer:
        with self.lock:
            self.last_used = time.monotonic()
            if (self.server and self.server.running and self.model and self.model.id == model.id
                    and self.lora == lora):
                return self.server
            if self.binary is None:
                raise GovernorError("The engine is not installed. Run `smarkv engine install`.")
            self.unload()
            self.media.stop()  # a chat model needs the GPU the media models were using

            fit = budget.plan_fit(model, self.hw, self.cfg)
            avail = psutil.virtual_memory().available / GB
            if fit.ram_gb > avail * 1.15 and not model.moe:  # mmap lets the OS page cache absorb a little
                raise GovernorError(
                    f"Not enough free RAM for {model.id}: needs ~{fit.ram_gb:.1f}GB, "
                    f"{avail:.1f}GB free. Close some apps and try again.")
            if fit.ram_gb > avail * 1.15 and on_status:  # MoE: runs, streaming experts from the SSD
                on_status(f"Only {avail:.1f}GB of RAM free: {model.id} runs partly from the SSD (slower).")

            overrides = None
            if model.moe and model.layers and self.voice_device == "cuda" and self.voice.running:
                # Lean brain: all experts on the CPU (3.3GB VRAM instead of 5.8GB, measured 16-20 vs
                # 20-23 words/s) so Whisper keeps its place on the GPU.
                overrides = {"n_cpu_moe": model.layers}
            plan = launch.plan_for(model, self.hw, self.cfg, overrides, lora=lora)
            if on_status:
                on_status(f"Loading {model.title}...")
            server = LlamaServer(self.binary, plan, model.id)
            try:
                server.start()
            except ServerError:
                if plan.spec != "draft":
                    raise
                # Retry with free n-gram speculation instead of the draft model (it may not fit).
                plan.spec, plan.draft_path = "ngram", None
                server = LlamaServer(self.binary, plan, model.id)
                server.start()
            self.server, self.model, self.lora = server, model, lora
            return server

    def unload(self) -> None:
        with self.lock:
            if self.server:
                self.server.stop()
            self.server, self.model, self.lora = None, None, None

    def media_for(self, task: str):
        """The media worker, with the GPU freed for it (chat model and GPU embedder unloaded)."""
        with self.lock:
            self.last_used = time.monotonic()
            if self.server:
                self.unload()
            self.embedder.release_gpu()
            self.stop_voice()
            return self.media

    def voice_for_stt(self):
        """(worker, device) for speech to text. Whisper needs ~2GB of VRAM: next to the fast model it
        fits; the brain is unloaded for it (it reloads in ~3s); no GPU at all -> CPU (slow)."""
        with self.lock:
            self.last_used = time.monotonic()
            if self.voice.running and self.voice_device:
                return self.voice, self.voice_device
            if not self.hw.best_gpu:
                self.voice_device = "cpu"
                return self.voice, "cpu"
            self.media.stop()
            self.embedder.release_gpu()
            if self._vram_free_mb() < VOICE_VRAM_MB and self.server:
                self.unload()
            self.voice_device = "cuda" if self._vram_free_mb() >= VOICE_VRAM_MB else "cpu"
            return self.voice, self.voice_device

    def stop_voice(self) -> None:
        self.voice.stop()
        self.voice_device = None

    def _vram_free_mb(self) -> int:
        gpus = hardware.detect_gpus()
        return max((g.vram_total_mb - g.vram_used_mb for g in gpus), default=0)

    @contextmanager
    def indexing(self) -> Iterator[bool]:
        """Bulk-embed files. Yields True when the GPU was freed for it (~46x faster than CPU).
        Holds the lock: no answer starts meanwhile; the chat model reloads on the next question."""
        with self.lock:
            gpu = self.hw.best_gpu is not None
            if gpu:
                self.unload()
            try:
                yield gpu
            finally:
                self.embedder.release_gpu()
                self.last_used = time.monotonic()

    def touch(self) -> None:
        self.last_used = time.monotonic()

    def _watch(self) -> None:
        while not self._stop.wait(5):
            with self.lock:
                idle = time.monotonic() - self.last_used
                if self.busy == 0 and self.idle_unload_s and idle > self.idle_unload_s:
                    if self.server:
                        self.unload()
                    self.embedder.stop()
                    self.media.stop()
                    self.stop_voice()

    def shutdown(self) -> None:
        self._stop.set()
        self.unload()
        self.embedder.stop()
        self.media.stop()
        self.stop_voice()

    # --- stats -----------------------------------------------------------------

    def stats(self) -> Stats:
        ram, cache = process_memory(psutil.Process().pid)
        pids = [srv.proc.pid for srv in (self.server, self.embedder.server) if srv and srv.proc]
        pids += [w.proc.pid for w in (self.media, self.voice) if w.running]
        for pid in pids:
            used, mapped = process_memory(pid)
            ram, cache = ram + used, cache + mapped
        gpus = hardware.detect_gpus()
        g = max(gpus, key=lambda x: x.vram_total_mb, default=None)
        return Stats(
            ram_used_gb=round(ram, 2),
            ram_cache_gb=round(cache, 2),
            ram_system_free_gb=round(psutil.virtual_memory().available / GB, 1),
            ram_limit_gb=budget.ram_limit(self.cfg, self.hw),
            vram_used_gb=round(g.vram_used_mb / 1024, 2) if g else 0,
            vram_total_gb=round(g.vram_total_mb / 1024, 1) if g else 0,
            cpu_percent=psutil.cpu_percent(interval=None),
            loaded=self.model.id if self.model else (f"{self.media.task} model" if self.media.task else None),
            idle_seconds=round(time.monotonic() - self.last_used),
        )


def process_memory(pid: int) -> tuple[float, float]:
    """(really used, file cache) in GB. Plain RSS would count the whole memory-mapped model file
    (~15GB for the brain) as used, though the engine itself holds only a few hundred MB."""
    try:
        with open(f"/proc/{pid}/status") as f:
            kb = {k: int(v.split()[0]) for k, v in (line.split(":", 1) for line in f)
                  if k in ("RssAnon", "RssFile", "RssShmem")}
        return (kb.get("RssAnon", 0) + kb.get("RssShmem", 0)) * 1024 / GB, kb.get("RssFile", 0) * 1024 / GB
    except (OSError, ValueError):
        pass
    try:  # not Linux: best effort
        return psutil.Process(pid).memory_info().rss / GB, 0.0
    except psutil.Error:
        return 0.0, 0.0


__all__ = ["Governor", "GovernorError", "LEVELS", "Stats"]
