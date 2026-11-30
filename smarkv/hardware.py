"""Detect what this computer has: RAM, CPU, NVIDIA GPU, disk.

Used to pick a hardware profile and to make sure SmarkV never
asks for more than the machine can give.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import psutil

GB = 1024**3


@dataclass
class GPU:
    name: str
    vram_total_mb: int
    vram_used_mb: int
    driver: str = ""
    compute_capability: str = ""

    @property
    def vram_free_mb(self) -> int:
        return max(0, self.vram_total_mb - self.vram_used_mb)


@dataclass
class Hardware:
    ram_total_gb: float
    ram_available_gb: float
    cpu_name: str
    cpu_physical_cores: int
    cpu_threads: int
    disk_free_gb: float
    gpus: list[GPU] = field(default_factory=list)
    is_wsl: bool = False

    @property
    def best_gpu(self) -> GPU | None:
        return max(self.gpus, key=lambda g: g.vram_total_mb, default=None)


# Profiles, from strongest to weakest. A machine gets the first one it satisfies.
# (name, min RAM GB, min VRAM MB, description)
PROFILES = [
    ("full", 15, 6000, "Everything: MoE brain on GPU+CPU, image generation, fine-tuning"),
    ("standard", 15, 0, "MoE brain on CPU, slower images, no fine-tuning"),
    ("lite", 7, 0, "Small models only (4B brain), no image generation"),
    ("minimal", 0, 0, "Tiny models only; SmarkV will be limited on this machine"),
]


def parse_nvidia_smi(output: str) -> list[GPU]:
    """Parse `nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version,compute_cap
    --format=csv,noheader,nounits` output."""
    gpus = []
    for line in output.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            total, used = int(float(parts[1])), int(float(parts[2]))
        except ValueError:
            continue
        gpus.append(
            GPU(
                name=parts[0],
                vram_total_mb=total,
                vram_used_mb=used,
                driver=parts[3] if len(parts) > 3 else "",
                compute_capability=parts[4] if len(parts) > 4 and parts[4] != "[N/A]" else "",
            )
        )
    return gpus


def detect_gpus() -> list[GPU]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.used,driver_version,compute_cap",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True,
        ).stdout
    except (subprocess.SubprocessError, OSError):
        return []
    return parse_nvidia_smi(out)


def _cpu_name() -> str:
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _is_wsl() -> bool:
    try:
        return "microsoft" in Path("/proc/version").read_text().lower()
    except OSError:
        return False


def detect(disk_path: Path | None = None) -> Hardware:
    vm = psutil.virtual_memory()
    disk_path = disk_path or Path.home()
    while not disk_path.exists():
        disk_path = disk_path.parent
    return Hardware(
        ram_total_gb=vm.total / GB,
        ram_available_gb=vm.available / GB,
        cpu_name=_cpu_name(),
        cpu_physical_cores=psutil.cpu_count(logical=False) or os.cpu_count() or 1,
        cpu_threads=psutil.cpu_count(logical=True) or os.cpu_count() or 1,
        disk_free_gb=shutil.disk_usage(disk_path).free / GB,
        gpus=detect_gpus(),
        is_wsl=_is_wsl(),
    )


def profile(hw: Hardware) -> tuple[str, str]:
    vram = hw.best_gpu.vram_total_mb if hw.best_gpu else 0
    for name, min_ram, min_vram, desc in PROFILES:
        if hw.ram_total_gb >= min_ram and vram >= min_vram:
            return name, desc
    return PROFILES[-1][0], PROFILES[-1][3]


def default_ram_limit_gb(hw: Hardware) -> float:
    """Default ceiling: 16GB (the project target), but never more than 80% of the machine."""
    return round(min(16.0, hw.ram_total_gb * 0.8), 1)


def default_threads(hw: Hardware) -> int:
    """AI math runs best on physical cores; leave one free so the desktop stays smooth."""
    return max(1, hw.cpu_physical_cores - 1)
