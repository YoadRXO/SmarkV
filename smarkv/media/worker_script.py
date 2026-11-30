"""The media worker: image (and later video / voice) models, running INSIDE the GPU environment
(~/.smarkv/trainer/venv) as one long-lived process that keeps the loaded pipeline between requests.

Protocol: one JSON object per line on stdin; one JSON reply per line on stdout.
  {"op": "load", "task": "image", "dir": "..."}         -> {"ok": true, "seconds": ...}
  {"op": "image", "prompt", "negative", "width", "height", "steps", "seed", "out"}
                                                         -> {"ok": true, "file", "seed", "seconds"}
  {"op": "ping"} / {"op": "quit"}
Errors: {"ok": false, "error": "..."}. Library chatter goes to stderr (a log file), never stdout.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

_out = sys.stdout
sys.stdout = sys.stderr  # anything libraries print must not corrupt the protocol

STATE: dict = {"task": None, "pipe": None}


def reply(**kw) -> None:
    _out.write(json.dumps(kw, ensure_ascii=False) + "\n")
    _out.flush()


def free() -> None:
    import gc

    import torch
    STATE.update(task=None, pipe=None)
    gc.collect()
    torch.cuda.empty_cache()


def load_image(model_dir: str):
    import torch
    from diffusers import AutoencoderKL, EulerDiscreteScheduler, StableDiffusionXLPipeline, UNet2DConditionModel
    from safetensors.torch import load_file

    unet_file = next(f for f in os.listdir(model_dir) if f.endswith("_unet.safetensors"))
    unet = UNet2DConditionModel.from_config(UNet2DConditionModel.load_config(os.path.join(model_dir, "unet")))
    unet.load_state_dict(load_file(os.path.join(model_dir, unet_file)))
    unet = unet.to(torch.float16)
    vae = AutoencoderKL.from_pretrained(os.path.join(model_dir, "vae"), torch_dtype=torch.float16)
    pipe = StableDiffusionXLPipeline.from_pretrained(model_dir, unet=unet, vae=vae, torch_dtype=torch.float16,
                                                     variant="fp16", use_safetensors=True)
    # SDXL-Lightning: Euler with "trailing" timesteps, no classifier-free guidance.
    pipe.scheduler = EulerDiscreteScheduler.from_config(pipe.scheduler.config, timestep_spacing="trailing")
    pipe.enable_model_cpu_offload()  # 6GB GPUs: each part visits the GPU only while it works
    pipe.vae.enable_tiling()  # decode 1024px+ images in tiles: less VRAM
    pipe.set_progress_bar_config(disable=True)
    return pipe


def make_image(cmd: dict) -> dict:
    import torch

    pipe = STATE["pipe"]
    seed = int(cmd.get("seed") if cmd.get("seed") is not None else int.from_bytes(os.urandom(4), "little"))
    g = torch.Generator("cpu").manual_seed(seed)
    t0 = time.monotonic()
    img = pipe(prompt=cmd["prompt"], negative_prompt=cmd.get("negative") or None,
               width=int(cmd.get("width", 1024)), height=int(cmd.get("height", 1024)),
               num_inference_steps=int(cmd.get("steps", 4)), guidance_scale=0.0, generator=g).images[0]
    img.save(cmd["out"])
    return {"file": cmd["out"], "seed": seed, "seconds": round(time.monotonic() - t0, 2)}


def load_stt(model_dir: str, device: str = "cpu"):
    import torch
    from transformers import pipeline

    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    gpu = device == "cuda" and torch.cuda.is_available()
    return pipeline("automatic-speech-recognition", model=model_dir, device=0 if gpu else -1,
                    dtype=torch.float16 if gpu else torch.float32)


def read_wav(path: str):
    """16-bit PCM WAV -> float32 mono samples (the app converts other formats first)."""
    import wave

    import numpy as np
    with wave.open(path) as w:
        if w.getsampwidth() != 2:
            raise ValueError("expected 16-bit PCM WAV")
        rate, ch = w.getframerate(), w.getnchannels()
        data = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    if ch > 1:
        data = data.reshape(-1, ch).mean(axis=1)
    return data, rate


def transcribe(cmd: dict) -> dict:
    audio, rate = read_wav(cmd["audio"])
    t0 = time.monotonic()
    kw = {"return_timestamps": len(audio) / rate > 30}  # long audio is transcribed in 30s windows
    gen = {"task": "transcribe"}
    if cmd.get("language"):
        gen["language"] = cmd["language"]
    r = STATE["pipe"]({"raw": audio, "sampling_rate": rate}, generate_kwargs=gen, **kw)
    return {"text": r["text"].strip(), "seconds": round(time.monotonic() - t0, 2),
            "audio_seconds": round(len(audio) / rate, 2)}


def load_video(model_dir: str):
    import torch
    from diffusers import AutoencoderKLWan, UniPCMultistepScheduler, WanPipeline, WanTransformer3DModel
    from transformers import UMT5EncoderModel

    te_dir = os.path.join(model_dir, "text_encoder")
    gguf = next(f for f in os.listdir(te_dir) if f.endswith(".gguf"))
    # The 5.7B-parameter text encoder stays on the CPU (bf16 is ~11GB): it runs once per prompt.
    te = UMT5EncoderModel.from_pretrained(te_dir, gguf_file=gguf, dtype=torch.bfloat16)
    vae = AutoencoderKLWan.from_pretrained(os.path.join(model_dir, "vae"), dtype=torch.float32)
    tr = WanTransformer3DModel.from_pretrained(os.path.join(model_dir, "transformer"), dtype=torch.bfloat16)
    pipe = WanPipeline.from_pretrained(model_dir, text_encoder=te, transformer=tr, vae=vae, dtype=torch.bfloat16)
    pipe.scheduler = UniPCMultistepScheduler.from_config(pipe.scheduler.config, flow_shift=3.0)  # 480p setting
    pipe.enable_model_cpu_offload()  # transformer and VAE take turns on the GPU
    # ...but never the text encoder: offloading would try to move all ~11GB of it onto the 6GB GPU
    # ("CUDA driver error: device not ready"). It runs on the CPU, once per prompt.
    from accelerate.hooks import remove_hook_from_module
    remove_hook_from_module(pipe.text_encoder, recurse=True)
    pipe.text_encoder.to("cpu")
    # Decoding all frames at once ran out of GPU memory (WSL reports it as "device not ready"): use tiles.
    pipe.vae.enable_tiling()
    pipe.set_progress_bar_config(disable=True)
    return pipe


VIDEO_NEGATIVE = "blurry, low quality, distorted, deformed, static, still frame, watermark, text, subtitles, worst quality"


def make_video(cmd: dict) -> dict:
    import torch
    from diffusers.utils import export_to_video

    pipe = STATE["pipe"]
    seed = int(cmd.get("seed") if cmd.get("seed") is not None else int.from_bytes(os.urandom(4), "little"))
    t0 = time.monotonic()
    with torch.no_grad():
        pe, ne = pipe.encode_prompt(cmd["prompt"], cmd.get("negative") or VIDEO_NEGATIVE,
                                    do_classifier_free_guidance=True, device=torch.device("cpu"), dtype=torch.bfloat16)
    encode_s = time.monotonic() - t0
    steps = int(cmd.get("steps", 20))

    def progress(p, step, timestep, kw):
        _out.write(json.dumps({"progress": (step + 1) / steps, "step": step + 1, "steps": steps}) + "\n")
        _out.flush()
        return kw

    frames = pipe(prompt_embeds=pe.to("cuda"), negative_prompt_embeds=ne.to("cuda"),
                  height=int(cmd.get("height", 480)), width=int(cmd.get("width", 832)),
                  num_frames=int(cmd.get("frames", 33)), num_inference_steps=steps, guidance_scale=5.0,
                  generator=torch.Generator("cpu").manual_seed(seed), callback_on_step_end=progress).frames[0]
    export_to_video(frames, cmd["out"], fps=int(cmd.get("fps", 16)))
    return {"file": cmd["out"], "seed": seed, "seconds": round(time.monotonic() - t0, 1),
            "encode_seconds": round(encode_s, 1), "frames": len(frames)}


LOADERS = {"image": load_image, "stt": load_stt, "video": load_video}
OPS = {"image": make_image, "stt": transcribe, "video": make_video}


def main() -> None:
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            cmd = json.loads(line)
            op = cmd.get("op")
            if op == "quit":
                reply(ok=True)
                return
            if op == "ping":
                reply(ok=True, task=STATE["task"])
            elif op == "load":
                if STATE["task"] != cmd["task"]:
                    free()
                    t0 = time.monotonic()
                    extra = {"device": cmd["device"]} if cmd.get("device") else {}
                    STATE["pipe"] = LOADERS[cmd["task"]](cmd["dir"], **extra)
                    STATE["task"] = cmd["task"]
                    reply(ok=True, seconds=round(time.monotonic() - t0, 1))
                else:
                    reply(ok=True, seconds=0)
            elif op in OPS:
                if STATE["task"] != op:
                    reply(ok=False, error=f"The {op} model isn't loaded.")
                else:
                    reply(ok=True, **OPS[op](cmd))
            else:
                reply(ok=False, error=f"unknown op {op!r}")
        except Exception as e:
            traceback.print_exc()
            msg = str(e)
            if "out of memory" in msg.lower():
                free()
                msg = "The GPU ran out of memory. Try a smaller size."
            reply(ok=False, error=f"{type(e).__name__}: {msg}"[:500])


if __name__ == "__main__":
    main()
