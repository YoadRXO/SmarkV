"""Will this model fit? Decides before anything is loaded, so the computer never freezes.

The estimate follows how llama.cpp places a GGUF model:
- As many layers as fit go to the GPU (minus a reserve for the desktop).
- The rest stays in RAM.
- For MoE models the experts can live in RAM while the GPU holds the shared layers,
  so a model bigger than VRAM still runs fast.
On top of the weights we add room for the conversation memory (KV cache) and runtime buffers.
"""

from __future__ import annotations

from dataclasses import dataclass

from smarkv.config import Config
from smarkv.hardware import Hardware, default_ram_limit_gb
from smarkv.models.catalog import GB, ModelEntry

RUNTIME_OVERHEAD_GB = 0.6  # compute buffers, CUDA context, etc.
CONTEXT_GB = 1.0           # KV cache for a normal-length chat (8-bit cache)
SSD_MIN_RAM_GB = 4.0       # below this even SSD streaming thrashes (1.5 words/s measured at 4GB)


@dataclass
class FitResult:
    verdict: str            # "fast", "ok", "slow", "ssd" (MoE streamed from SSD), "no"
    gpu_gb: float           # weights placed on the GPU
    ram_gb: float           # weights + buffers in RAM
    reason: str


def ram_limit(cfg: Config, hw: Hardware) -> float:
    return cfg.ram_limit_gb or default_ram_limit_gb(hw)


def plan_fit(model: ModelEntry, hw: Hardware, cfg: Config) -> FitResult:
    weights = model.size_bytes / GB
    limit = ram_limit(cfg, hw)

    gpu = hw.best_gpu
    usable_vram = max(0.0, (gpu.vram_total_mb - cfg.vram_reserve_mb) / 1024) if gpu else 0.0
    # Leave room on the GPU for the KV cache + buffers if anything is placed there.
    gpu_room = max(0.0, usable_vram - CONTEXT_GB - RUNTIME_OVERHEAD_GB)

    on_gpu = min(weights, gpu_room)
    in_ram = weights - on_gpu + (RUNTIME_OVERHEAD_GB if on_gpu == 0 else 0.3)
    if on_gpu == 0:
        in_ram += CONTEXT_GB

    if model.moe and (in_ram > hw.ram_total_gb * 0.95 or in_ram > limit):
        # MoE: each word uses only a few experts, so weights that don't fit in RAM are read from the SSD
        # on demand (memory-mapped). Measured with Qwen3-30B-A3B on an NVMe SSD: 5.8 words/s with 10GB
        # of RAM, 2.7 with 6GB, 1.5 with 4GB - slow, but it runs instead of refusing.
        if hw.ram_total_gb < SSD_MIN_RAM_GB:
            return FitResult("no", on_gpu, in_ram, f"needs at least {SSD_MIN_RAM_GB}GB RAM even streaming from SSD")
        return FitResult("ssd", on_gpu, in_ram,
                         f"needs ~{in_ram:.1f}GB RAM: runs partly from the SSD (slower, ~2-6 words/sec)")
    if in_ram > hw.ram_total_gb * 0.95:
        return FitResult("no", on_gpu, in_ram, f"needs ~{in_ram:.1f}GB RAM, machine has {hw.ram_total_gb:.1f}GB")
    if in_ram > limit:
        return FitResult(
            "slow", on_gpu, in_ram,
            f"needs ~{in_ram:.1f}GB RAM, over your {limit:.1f}GB limit; would stream from disk (slow)",
        )
    if on_gpu >= weights:
        return FitResult("fast", on_gpu, in_ram, "fits fully on the GPU")
    if model.moe and gpu_room >= weights * model.active_fraction * 2:
        return FitResult("fast", on_gpu, in_ram, "MoE: shared layers on GPU, experts in RAM")
    if on_gpu > 0:
        return FitResult("ok", on_gpu, in_ram, f"split: {on_gpu:.1f}GB on GPU, rest in RAM")
    return FitResult("ok", 0.0, in_ram, "runs on CPU only")
