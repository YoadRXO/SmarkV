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


LOADERS = {"image": load_image}
OPS = {"image": make_image}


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
                    STATE["pipe"] = LOADERS[cmd["task"]](cmd["dir"])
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
