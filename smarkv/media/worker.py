"""Runs the media worker process (in the GPU environment) and talks to it."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path

from smarkv import paths
from smarkv.train import env


class MediaError(RuntimeError):
    pass


class MediaWorker:
    def __init__(self):
        self.proc: subprocess.Popen | None = None
        self.task: str | None = None
        self.lock = threading.RLock()

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def _start(self) -> None:
        if not env.status().venv:
            raise MediaError("Image, video and voice need the GPU environment. Run `smarkv train setup` "
                             "(it installs PyTorch once for training and media).")
        log = (paths.home() / "logs" / "media.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        script = Path(__file__).with_name("worker_script.py")
        e = {**os.environ, "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True", "HF_HUB_OFFLINE": "1",
             "TOKENIZERS_PARALLELISM": "false", "TRANSFORMERS_NO_ADVISORY_WARNINGS": "1",
             "DIFFUSERS_VERBOSITY": "error"}
        self.proc = subprocess.Popen([str(env.venv_python()), "-u", str(script)], stdin=subprocess.PIPE,
                                     stdout=subprocess.PIPE, stderr=log.open("a"), text=True, env=e,
                                     start_new_session=True)
        self.task = None

    def call(self, cmd: dict, on_progress=None) -> dict:
        """Send a command and wait for its reply; {"progress": ...} lines before it go to on_progress."""
        with self.lock:
            if not self.running:
                self._start()
            try:
                self.proc.stdin.write(json.dumps(cmd, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
                while True:
                    line = self.proc.stdout.readline()
                    if not line or '"progress"' not in line[:20]:
                        break
                    if on_progress:
                        on_progress(json.loads(line))
            except (BrokenPipeError, OSError) as e:
                self.stop()
                raise MediaError(f"The media worker stopped ({e}). See ~/.smarkv/logs/media.log") from None
            if not line:
                self.stop()
                raise MediaError("The media worker stopped unexpectedly. See ~/.smarkv/logs/media.log")
            r = json.loads(line)
            if not r.get("ok"):
                raise MediaError(r.get("error", "unknown error"))
            return r

    def load(self, task: str, model_dir: Path, device: str | None = None) -> float:
        with self.lock:
            if self.running and self.task == task:
                return 0.0
            cmd = {"op": "load", "task": task, "dir": str(model_dir)}
            if device:
                cmd["device"] = device
            r = self.call(cmd)
            self.task = task
            return r.get("seconds", 0.0)

    def run(self, task: str, model_dir: Path, cmd: dict, device: str | None = None, on_progress=None) -> dict:
        with self.lock:
            self.load(task, model_dir, device)
            try:
                return self.call({"op": task, **cmd}, on_progress)
            except MediaError as e:
                if "isn't loaded" not in str(e):  # it freed itself after running out of memory: reload once
                    raise
                self.task = None
                self.load(task, model_dir, device)
                return self.call({"op": task, **cmd}, on_progress)

    def stop(self) -> None:
        with self.lock:
            if self.proc and self.proc.poll() is None:
                try:
                    self.proc.stdin.write('{"op": "quit"}\n')
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=10)
                except (OSError, subprocess.TimeoutExpired):
                    self.proc.kill()
                    self.proc.wait()
            self.proc, self.task = None, None
