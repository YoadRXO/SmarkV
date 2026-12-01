"""The trainer environment: PyTorch + PEFT in their own venv, a 4-bit copy of the base model, and
llama.cpp's LoRA converter. Installed on demand (`smarkv train setup`), so plain chat never needs torch.

Everything downloaded is pinned (exact revision) and verified (size + SHA-256), like the models.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tarfile
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from smarkv import net, paths
from smarkv.engine import runtime

# The base we fine-tune = the model behind `fast-gemma4` (Gemma 4 E4B, uncensored), so the trained adapter runs
# on the GGUF that is installed, and what SmarkV learns comes out in Gemma's much better Hebrew (it replaced
# Qwen3-4B: on SmarkV's Hebrew tasks Qwen3-4B wrote nonsense, e.g. "the meeting was guessed because of the wind").
# The weights are plain bf16 (16GB): the trainer compresses them to 4-bit while loading, and keeps the 5.6GB of
# per-layer embeddings plus the unused audio/vision parts in RAM on the CPU, which leaves the 6GB GPU to learn.
BASE_MODEL_ID = "fast-gemma4"
BASE_REPO = "llmfan46/gemma-4-E4B-it-ultra-uncensored-heretic"
BASE_REV = "794492d6512b6e0914792c4e6487f8d7d41ac974"
BASE_FILES: dict[str, tuple[int, str]] = {
    "model.safetensors": (15992595884, "7aa9c63984dca0aef542466c38a43296e058c6976e4bac2267a2898b86700ea7"),
    "chat_template.jinja": (16804, "33204f1acb5bd0002713e16a593847f24ceeafe711ed88bda2a352dc996a3373"),
    "config.json": (5373, "794c3040aa549c76b35dc89ede451de523131b366efb8281256b952368ac0db4"),
    "generation_config.json": (217, "857bd7826fd84d2522f7bd1d07d9b42bba84b715718984e931bc6d46b01c226c"),
    "tokenizer_config.json": (2807, "ad917d2dc4d73967d2c18b29566fb074f625aba6f22569eb3b2d2a0b41b2fa15"),
    "processor_config.json": (1689, "32bdf45d2ad4cc29a0822ddd157a182de76644f0419a6228d151495256e9813c"),
    "tokenizer.json": (32169780, "a2619fe11b50dbed06ac443c51d757b354d0b62d64baa514404d4e84e6713519"),
}
QUANTIZE_ON_LOAD = True
CPU_MODULES = ["model.language_model.embed_tokens_per_layer", "model.audio_tower", "model.vision_tower",
               "model.embed_audio", "model.embed_vision"]
# The converter reads the base model's plain config: here the base itself is plain (not pre-quantized).
ORIG_CONFIG = None
# llama.cpp source at the same version as the engine: convert_lora_to_gguf.py + conversion/ + gguf-py/
CONVERTER_SRC = (f"https://github.com/ggml-org/llama.cpp/archive/refs/tags/{runtime.LLAMA_CPP_VERSION}.tar.gz",
                 39964187, "6cecd8a319d2ebc64ec96101254e57ba9d3e5be262ea590e91db26ab388b6997")

TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
TORCH_REQ = ["torch==2.11.0"]
# Exact versions verified together on an RTX 4050 (WSL2, driver 610, CUDA 12.8 wheels).
PY_REQS = ["transformers==5.24.1", "peft==0.22.0", "bitsandbytes==0.50.2", "accelerate==1.16.0",
           "safetensors==0.8.0", "sentencepiece==0.2.3", "huggingface_hub==2.5.0", "numpy==2.5.5",
           "pyyaml==6.0.4", "gguf==0.19.0",
           "diffusers==0.43.0",  # image and video generation in the media worker
           "imageio==2.38.2", "imageio-ffmpeg==0.8.2"]  # writing video clips


class TrainerError(RuntimeError):
    pass


def root() -> Path:
    return paths.home() / "trainer"


def venv_python() -> Path:
    return root() / "venv" / "bin" / "python"


def base_dir() -> Path:
    return root() / "base" / BASE_REPO.replace("/", "--")


def convert_config_dir() -> Path:
    return base_dir() if ORIG_CONFIG is None else root() / "base-config"


def converter_dir() -> Path:
    return root() / f"llama.cpp-{runtime.LLAMA_CPP_VERSION}"


def download_bytes() -> int:
    return sum(s for s, _ in BASE_FILES.values()) + CONVERTER_SRC[1]


@dataclass
class Status:
    venv: bool
    base: bool
    converter: bool

    @property
    def ready(self) -> bool:
        return self.venv and self.base and self.converter


def status() -> Status:
    return Status(
        venv=(root() / "venv" / ".installed").exists(),
        base=all((base_dir() / f).exists() for f in BASE_FILES),
        converter=(converter_dir() / ".installed").exists(),
    )


# --- setup ------------------------------------------------------------------------------------

def _run(cmd: list[str], log: Callable[[str], None]) -> None:
    log("$ " + " ".join(cmd[:4]) + (" ..." if len(cmd) > 4 else ""))
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        tail = "\n".join((p.stderr or p.stdout).strip().splitlines()[-8:])
        raise TrainerError(f"Command failed ({cmd[0]} {cmd[1] if len(cmd) > 1 else ''}):\n{tail}")


def setup_venv(log: Callable[[str], None] = print) -> None:
    if status().venv:
        return
    venv = root() / "venv"
    _run([sys.executable, "-m", "venv", str(venv)], log)
    pip = [str(venv / "bin" / "python"), "-m", "pip", "install", "--quiet", "--disable-pip-version-check"]
    _run(pip + ["--upgrade", "pip"], log)
    log("Installing PyTorch with CUDA (~3GB, takes a few minutes)...")
    _run(pip + ["--index-url", TORCH_INDEX, *TORCH_REQ], log)
    log("Installing training libraries...")
    _run(pip + PY_REQS, log)
    probe = subprocess.run([str(venv / "bin" / "python"), "-c",
                            "import torch, peft, transformers, bitsandbytes; print(torch.cuda.is_available())"],
                           capture_output=True, text=True)
    if probe.returncode != 0:
        raise TrainerError("The training libraries didn't import:\n" + probe.stderr.strip()[-600:])
    if probe.stdout.strip() != "True":
        raise TrainerError("PyTorch can't see the GPU. Training needs an NVIDIA GPU with a working driver.")
    (venv / ".installed").write_text("ok\n")


def setup_base(progress: Callable[[int], None] | None = None) -> None:
    d = base_dir()
    for name, (size, sha) in BASE_FILES.items():
        dest = d / name
        if dest.exists() and dest.stat().st_size == size:
            if progress:
                progress(size)
            continue
        net.download(f"https://huggingface.co/{BASE_REPO}/resolve/{BASE_REV}/{name}", dest, size, sha, progress)
    if ORIG_CONFIG is None:
        return  # the base is plain: the converter reads its config directly
    # converter base: the plain config + the tokenizer files
    cfg_dir = convert_config_dir()
    cfg_dir.mkdir(parents=True, exist_ok=True)
    url, size, sha = ORIG_CONFIG
    net.download(url, cfg_dir / "config.json", size, sha)
    for name in ("tokenizer.json", "tokenizer_config.json", "vocab.json", "merges.txt", "added_tokens.json",
                 "special_tokens_map.json", "generation_config.json"):
        shutil.copyfile(d / name, cfg_dir / name)


def setup_converter(progress: Callable[[int], None] | None = None) -> None:
    if status().converter:
        return
    url, size, sha = CONVERTER_SRC
    archive = root() / "downloads" / f"llama.cpp-{runtime.LLAMA_CPP_VERSION}-src.tar.gz"
    if not (archive.exists() and archive.stat().st_size == size):
        net.download(url, archive, size, sha, progress)
    out = converter_dir()
    prefix = f"llama.cpp-{runtime.LLAMA_CPP_VERSION}/"
    keep = ("convert_lora_to_gguf.py", "conversion/", "gguf-py/")
    with tarfile.open(archive) as tar:
        members = []
        for m in tar.getmembers():
            rel = m.name[len(prefix):] if m.name.startswith(prefix) else ""
            if rel.startswith(keep) and (m.isfile() or m.isdir()):
                m.name = rel
                members.append(m)
        out.mkdir(parents=True, exist_ok=True)
        tar.extractall(out, members=members, filter="data")  # "data": no links, no paths outside `out`
    (out / ".installed").write_text(runtime.LLAMA_CPP_VERSION)
    archive.unlink(missing_ok=True)


# --- running ----------------------------------------------------------------------------------

def train(data: Path, out: Path, *, epochs: float = 3.0, lr: float = 2e-4, rank: int = 16,
          cancel: Callable[[], bool] | None = None) -> Iterator[dict]:
    """Run the trainer process; yields its JSON events. Raises TrainerError on failure."""
    if not status().ready:
        raise TrainerError("The trainer isn't installed. Run `smarkv train setup`.")
    script = Path(__file__).with_name("trainer_script.py")
    cmd = [str(venv_python()), "-u", str(script), "--base", str(base_dir()), "--data", str(data),
           "--out", str(out), "--epochs", str(epochs), "--lr", str(lr), "--rank", str(rank)]
    if QUANTIZE_ON_LOAD:
        cmd.append("--quantize")
    if CPU_MODULES:
        cmd += ["--cpu-modules", ",".join(CPU_MODULES)]
    log_path = paths.home() / "logs" / "train.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "TOKENIZERS_PARALLELISM": "false",
           "HF_HUB_OFFLINE": "1", "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1"}
    with log_path.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log, text=True, env=env, start_new_session=True)
        error = None
        try:
            for line in proc.stdout:
                if cancel and cancel():
                    proc.terminate()
                    raise TrainerError("Training stopped.")
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("event") == "error":
                    error = ev["text"]
                yield ev
        finally:
            if proc.poll() is None:
                proc.terminate()
            code = proc.wait()
    if error or code != 0:
        raise TrainerError(error or f"The trainer stopped unexpectedly (see {log_path}).")


def convert(adapter_dir: Path, out_file: Path) -> Path:
    """PEFT adapter -> GGUF LoRA that llama.cpp loads with --lora."""
    conv = converter_dir()
    env = {**os.environ, "PYTHONPATH": f"{conv / 'gguf-py'}:{conv}", "HF_HUB_OFFLINE": "1",
           "NO_LOCAL_GGUF": ""}
    p = subprocess.run([str(venv_python()), str(conv / "convert_lora_to_gguf.py"), "--base", str(convert_config_dir()),
                        "--outtype", "f16", "--outfile", str(out_file), str(adapter_dir)],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0 or not out_file.exists():
        raise TrainerError("Converting the adapter failed:\n" + "\n".join((p.stderr or p.stdout).splitlines()[-8:]))
    return out_file
