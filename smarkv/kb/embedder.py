"""Turns text into vectors with the small embedding model, through the same llama.cpp engine.

Two ways to run it (measured on an RTX 4050 6GB, Qwen3-Embedding-0.6B):
- GPU: ~14,500 tokens/s. Used for bulk indexing; the caller frees the GPU first (the brain
  reloads in ~3s from the OS file cache afterwards).
- CPU: ~300 tokens/s. Plenty for a search query (~20 tokens, <0.1s) while the brain keeps the GPU.
"""

from __future__ import annotations

import threading
from pathlib import Path

from smarkv import hardware
from smarkv.engine.server import LaunchPlan, LlamaServer
from smarkv.models import catalog, store

# Qwen3-Embedding is trained with an instruction on the query side only (documents are embedded as-is).
QUERY_INSTRUCTION = "Instruct: Given a question, retrieve passages from the user's files that answer it\nQuery:"
BATCH = 32
CTX_PER_TEXT = 2048  # tokens; a passage is ~1200 characters (<1k tokens even in Hebrew)
GPU_MIN_FREE_MB = 1200  # model (~0.65GB) + compute buffers


class EmbedderError(RuntimeError):
    pass


def installed_model(models_dir: Path) -> catalog.ModelEntry | None:
    return next((m for m in catalog.load_catalog()
                 if m.role == "embed" and store.is_installed(models_dir, m)), None)


class Embedder:
    def __init__(self, binary: Path | None, models_dir: Path, hw: hardware.Hardware):
        self.binary, self.models_dir, self.hw = binary, models_dir, hw
        self.server: LlamaServer | None = None
        self.on_gpu = False
        self.lock = threading.RLock()

    @property
    def model(self) -> catalog.ModelEntry | None:
        return installed_model(self.models_dir)

    @property
    def available(self) -> bool:
        return self.binary is not None and self.model is not None

    @property
    def model_id(self) -> str:
        m = self.model
        return m.id if m else ""

    def gpu_possible(self) -> bool:
        if not self.hw.best_gpu:
            return False
        gpus = hardware.detect_gpus()
        return any(g.vram_total_mb - g.vram_used_mb >= GPU_MIN_FREE_MB for g in gpus)

    def ensure(self, gpu: bool = False) -> LlamaServer:
        """Start (or switch) the embedding server. gpu=True only when the caller freed the GPU."""
        with self.lock:
            if not self.available:
                raise EmbedderError("The embedding model isn't installed. Run `smarkv models download embed-0.6b`.")
            gpu = gpu and self.gpu_possible()
            if self.server and self.server.running and (self.on_gpu == gpu or self.on_gpu):
                return self.server  # a GPU server also serves queries fine
            self.stop()
            threads = max(1, self.hw.cpu_threads)
            # One passage is <1k tokens: a small context keeps the cache small (32k would reserve ~3.7GB
            # and take 10s to start). Parallel slots only pay off on the GPU.
            plan = LaunchPlan(model_path=store.model_path(self.models_dir, self.model), embedding=True,
                              ctx=CTX_PER_TEXT, parallel=4 if gpu else 1, threads=threads,
                              threads_batch=threads, gpu_layers=99 if gpu else 0)
            server = LlamaServer(self.binary, plan, f"embed-{'gpu' if gpu else 'cpu'}")
            server.start(timeout=120)
            self.server, self.on_gpu = server, gpu
            return server

    def stop(self) -> None:
        with self.lock:
            if self.server:
                self.server.stop()
            self.server, self.on_gpu = None, False

    def release_gpu(self) -> None:
        """After bulk indexing: give the GPU back to the chat model."""
        with self.lock:
            if self.on_gpu:
                self.stop()

    def embed_documents(self, texts: list[str], gpu: bool = False, progress=None) -> list[list[float]]:
        with self.lock:
            server = self.ensure(gpu=gpu)
            out: list[list[float]] = []
            for i in range(0, len(texts), BATCH):
                out += server.embed(texts[i:i + BATCH])
                if progress:
                    progress(min(i + BATCH, len(texts)), len(texts))
            return out

    def embed_query(self, text: str) -> list[float]:
        with self.lock:
            return self.ensure(gpu=False).embed([QUERY_INSTRUCTION + text])[0]
