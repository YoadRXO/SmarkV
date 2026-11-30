"""Install and locate the llama.cpp runtime (pinned, SHA-256 verified, no compiling, no sudo).

We use the official prebuilt llama.cpp releases. The GPU build bundles the CUDA
runtime, so only an NVIDIA driver is needed on the machine.
"""

from __future__ import annotations

import shutil
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from smarkv import net, paths

LLAMA_CPP_VERSION = "b12858"
_BASE = f"https://github.com/ggml-org/llama.cpp/releases/download/{LLAMA_CPP_VERSION}"


@dataclass(frozen=True)
class Asset:
    name: str
    size: int
    sha256: str

    @property
    def url(self) -> str:
        return f"{_BASE}/{self.name}"


BUILDS: dict[str, list[Asset]] = {
    "cuda": [
        Asset(f"llama-{LLAMA_CPP_VERSION}-bin-ubuntu-cuda-12.8-x64.tar.gz", 227424194,
              "1fcf3e855342092dbecc4146a7f018a8825a521abb74182694dba1b2b983a844"),
        Asset(f"cudart-llama-{LLAMA_CPP_VERSION}-bin-ubuntu-cuda-12.8-x64.tar.gz", 594379598,
              "8b5f8a33ff1987573b5aff6645aa4fab05e407322e9cc8cd8acf671c600e9a88"),
    ],
    "cpu": [
        Asset(f"llama-{LLAMA_CPP_VERSION}-bin-ubuntu-x64.tar.gz", 23598475,
              "ad3157ecc1cc5be078d3b3928b425bd57dfea1b180e5788cc11bf3571aa9ece6"),
    ],
}


def engine_dir(build: str) -> Path:
    return paths.home() / "engine" / f"{LLAMA_CPP_VERSION}-{build}"


def find_server(build: str | None = None) -> Path | None:
    """Path to an installed llama-server, preferring the GPU build."""
    for b in ([build] if build else ["cuda", "cpu"]):
        d = engine_dir(b)
        if (d / ".installed").exists():
            hits = sorted(d.rglob("llama-server"))
            if hits:
                return hits[0]
    return None


def _safe_extract(archive: Path, dest: Path) -> None:
    with tarfile.open(archive) as tar:
        tar.extractall(dest, filter="data")  # blocks ../ paths, absolute paths, device files


def install(build: str, progress: Callable[[int], None] | None = None) -> Path:
    if build not in BUILDS:
        raise ValueError(f"Unknown build '{build}'")
    d = engine_dir(build)
    if (d / ".installed").exists():
        return find_server(build)
    dl = d / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    bin_dir = d / "bin"
    shutil.rmtree(bin_dir, ignore_errors=True)
    for asset in BUILDS[build]:
        archive = dl / asset.name
        if not archive.exists():
            net.download(asset.url, archive, asset.size, asset.sha256, progress)
        _safe_extract(archive, bin_dir)
    server = find_server_in(bin_dir)
    if server is None:
        raise RuntimeError("llama-server not found in the downloaded build")
    # The CUDA runtime libs ship in a separate archive; put them next to the binary.
    for lib in bin_dir.rglob("*.so*"):
        target = server.parent / lib.name
        if lib.parent != server.parent and not target.exists():
            shutil.move(str(lib), target)
    (d / ".installed").write_text(LLAMA_CPP_VERSION)
    shutil.rmtree(dl, ignore_errors=True)
    return server


def find_server_in(root: Path) -> Path | None:
    hits = sorted(root.rglob("llama-server"))
    return hits[0] if hits else None


def total_download_size(build: str) -> int:
    return sum(a.size for a in BUILDS[build])
