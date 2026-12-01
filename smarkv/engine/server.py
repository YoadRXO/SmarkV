"""Start, talk to and stop one llama-server process.

Every model runs in its own llama-server. SmarkV decides how it is placed
(GPU layers, MoE experts on CPU, draft model, threads) through a LaunchPlan.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import httpx

from smarkv import paths


@dataclass
class LaunchPlan:
    model_path: Path
    ctx: int = 16384
    parallel: int = 1
    gpu_layers: int | None = None  # None = automatic (llama.cpp --fit picks what fits in VRAM)
    n_cpu_moe: int | None = None   # MoE: layers whose experts stay on CPU. None = automatic (--fit)
    fit_margin_mb: int = 512       # VRAM kept free by --fit
    threads: int = 4
    threads_batch: int = 0         # 0 = same as threads
    flash_attn: bool = True
    kv_type: str = "q8_0"          # compressed conversation memory
    # Prompt micro-batch. 2048 reads long prompts (e.g. passages from your files) ~70% faster than
    # llama.cpp's 512 when MoE experts run on the CPU (measured 431 -> 762 tok/s), for +64MB VRAM.
    ubatch: int = 2048
    # Speculative decoding: "draft" (tiny draft model), "ngram" (reuses repeated text, free), "off"
    spec: str = "off"
    draft_path: Path | None = None
    draft_on_gpu: bool = True
    draft_max: int = 16
    draft_min: int = 2
    embedding: bool = False        # embedding server (knowledge base search) instead of chat
    extra: list[str] = field(default_factory=list)

    def args(self, port: int) -> list[str]:
        if self.embedding:
            return self._embedding_args(port) + self.extra
        a = [
            "-m", str(self.model_path),
            "--host", "127.0.0.1", "--port", str(port),
            "-c", str(self.ctx * self.parallel), "--parallel", str(self.parallel),
            "-t", str(self.threads), "-tb", str(self.threads_batch or self.threads),
            "--jinja", "--no-webui", "--metrics",
            "--reasoning-format", "deepseek",
            "-b", str(max(2048, self.ubatch)), "-ub", str(self.ubatch),
        ]
        if self.n_cpu_moe is not None:
            # Benchmarked MoE split: all layers on GPU except the experts of the first N layers.
            # Measured faster than --fit, which leaves VRAM unused to stay safe.
            a += ["-ngl", "99", "--n-cpu-moe", str(self.n_cpu_moe), "-fit", "off"]
        else:
            a += ["--fit-target", str(self.fit_margin_mb)]
            if self.gpu_layers is not None:
                a += ["-ngl", str(self.gpu_layers)]
        if self.flash_attn:
            a += ["-fa", "on", "-ctk", self.kv_type, "-ctv", self.kv_type]
        else:
            a += ["-fa", "off"]
        if self.spec == "draft" and self.draft_path:
            a += ["-md", str(self.draft_path), "--spec-type", "draft-simple",
                  "--spec-draft-n-max", str(self.draft_max), "--spec-draft-n-min", str(self.draft_min)]
            a += ["-ngld", "all"] if self.draft_on_gpu else ["-ngld", "0", "-devd", "none"]
        elif self.spec == "ngram":
            a += ["--spec-type", "ngram-mod"]
        return a + self.extra

    def _embedding_args(self, port: int) -> list[str]:
        # The whole batch is processed at once; ctx is shared by the parallel sequences.
        a = ["-m", str(self.model_path), "--host", "127.0.0.1", "--port", str(port),
             "--embedding", "--pooling", "last", "--no-webui",
             "-c", str(self.ctx * self.parallel), "--parallel", str(self.parallel),
             "-b", str(self.ctx), "-ub", str(self.ctx),  # each text must fit in one micro-batch
             "-t", str(self.threads), "-tb", str(self.threads_batch or self.threads)]
        a += ["-ngl", "99"] if self.gpu_layers else ["-ngl", "0", "-dev", "none"]
        return a


class ServerError(RuntimeError):
    pass


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class LlamaServer:
    def __init__(self, binary: Path, plan: LaunchPlan, name: str, prefix: list[str] | None = None):
        self.binary = binary
        self.prefix = prefix or []  # e.g. a memory-capped systemd scope for experiments
        self.plan = plan
        self.name = name
        self.port = free_port()
        self.proc: subprocess.Popen | None = None
        self.log_path = paths.home() / "logs" / f"{name}.log"
        self.base = f"http://127.0.0.1:{self.port}"

    # --- lifecycle -----------------------------------------------------------------

    def start(self, timeout: float = 300) -> float:
        """Start and wait until the model is loaded. Returns load time in seconds."""
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ)
        libdir = str(self.binary.parent)
        env["LD_LIBRARY_PATH"] = libdir + (":" + env["LD_LIBRARY_PATH"] if env.get("LD_LIBRARY_PATH") else "")
        log = self.log_path.open("w")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(
            [*self.prefix, str(self.binary), *self.plan.args(self.port)],
            stdout=log, stderr=subprocess.STDOUT, env=env, start_new_session=True,
        )
        while time.monotonic() - t0 < timeout:
            if self.proc.poll() is not None:
                raise ServerError(f"{self.name} exited while loading: {self.failure_reason()}")
            try:
                r = httpx.get(f"{self.base}/health", timeout=2)
                if r.status_code == 200:
                    return time.monotonic() - t0
            except httpx.HTTPError:
                pass
            time.sleep(0.25)
        self.stop()
        raise ServerError(f"{self.name} did not become ready in {timeout:.0f}s")

    def failure_reason(self) -> str:
        try:
            lines = self.log_path.read_text(errors="replace").splitlines()
        except OSError:
            return "unknown error"
        for line in reversed(lines):
            low = line.lower()
            if "out of memory" in low or "failed to allocate" in low or "cudamalloc" in low:
                return "out of GPU memory"
        tail = [l for l in lines[-5:] if l.strip()]
        return tail[-1] if tail else "unknown error"

    @property
    def running(self) -> bool:
        return self.proc is not None and self.proc.poll() is None

    def stop(self) -> None:
        if not self.proc:
            return
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
        self.proc = None

    # --- talking -------------------------------------------------------------------

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embedding vectors (L2-normalised by the engine), one per text, in order."""
        r = httpx.post(f"{self.base}/v1/embeddings", json={"input": texts}, timeout=None)
        r.raise_for_status()
        return [d["embedding"] for d in sorted(r.json()["data"], key=lambda d: d["index"])]

    def chat(self, messages: list[dict], *, thinking: bool, max_tokens: int,
             temperature: float, top_p: float = 0.95, seed: int | None = None) -> dict:
        """Non-streaming chat. Returns {'content', 'reasoning', 'timings'}."""
        r = httpx.post(f"{self.base}/v1/chat/completions", timeout=None,
                       json=self._body(messages, thinking, max_tokens, temperature, top_p, seed, stream=False))
        r.raise_for_status()
        d = r.json()
        msg = d["choices"][0]["message"]
        return {"content": msg.get("content") or "", "reasoning": msg.get("reasoning_content") or "",
                "timings": d.get("timings", {}),
                "cut_off": d["choices"][0].get("finish_reason") == "length"}  # hit max_tokens mid-answer

    def stream(self, messages: list[dict], *, thinking: bool, max_tokens: int,
               temperature: float, top_p: float = 0.95, seed: int | None = None,
               tools: list[dict] | None = None) -> Iterator[dict]:
        """Yields {'type': 'thinking'|'content', 'text'}, {'type': 'tool_call', 'id', 'name', 'arguments'}
        (once complete, at the end) and finally {'type': 'timings', ...}.
        Closing the iterator early closes the connection, which makes the engine stop generating."""
        body = self._body(messages, thinking, max_tokens, temperature, top_p, seed, stream=True)
        if tools:
            body["tools"] = tools
        calls: dict[int, dict] = {}
        with httpx.stream("POST", f"{self.base}/v1/chat/completions", json=body, timeout=None) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line.startswith("data: "):
                    continue
                data = line[6:]
                if data == "[DONE]":
                    break
                d = json.loads(data)
                if d.get("timings"):
                    yield {"type": "timings", **d["timings"]}
                for ch in d.get("choices", []):
                    delta = ch.get("delta", {})
                    if delta.get("reasoning_content"):
                        yield {"type": "thinking", "text": delta["reasoning_content"]}
                    if delta.get("content"):
                        yield {"type": "content", "text": delta["content"]}
                    for tc in delta.get("tool_calls") or []:  # streamed in pieces: collect them
                        c = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                        c["id"] = tc.get("id") or c["id"]
                        fn = tc.get("function") or {}
                        c["name"] = fn.get("name") or c["name"]
                        c["arguments"] += fn.get("arguments") or ""
        for i in sorted(calls):
            yield {"type": "tool_call", **calls[i]}

    @staticmethod
    def _body(messages, thinking, max_tokens, temperature, top_p, seed, stream) -> dict:
        b = {
            "messages": messages, "stream": stream, "max_tokens": max_tokens,
            "temperature": temperature, "top_p": top_p, "top_k": 20,
            "cache_prompt": True,  # reuse already-processed text, never compute it twice
            "chat_template_kwargs": {"enable_thinking": thinking},
            "timings_per_token": False,
        }
        if stream:
            b["stream_options"] = {"include_usage": True}
        if seed is not None:
            b["seed"] = seed
        return b
