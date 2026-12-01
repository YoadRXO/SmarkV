"""QLoRA fine-tuning. Runs INSIDE the trainer environment (~/.smarkv/trainer/venv), as its own process,
so the main app never imports torch. Talks to SmarkV only through arguments and JSON lines on stdout:

  {"event": "loaded", ...} {"event": "eval", "loss": ...} {"event": "step", "step", "steps", "loss"}
  {"event": "done", "adapter": "...", "eval_before", "eval_after", "seconds"} | {"event": "error", "text"}

Data: a JSONL file, one example per line: {"messages": [{"role": "user"|"assistant"|"system", "content"}]}.
Only assistant tokens are learned (the model learns how to answer, not to repeat questions).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path


LOSS_CHUNK = 256  # answer positions per logits chunk


def emit(**ev) -> None:
    print(json.dumps(ev, ensure_ascii=False), flush=True)


def load_examples(path: Path) -> list[list[dict]]:
    out = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        msgs = json.loads(line)["messages"]
        if not any(m["role"] == "assistant" for m in msgs):
            raise ValueError(f"line {n}: no assistant answer to learn from")
        out.append(msgs)
    return out


def end_of_turn(tok) -> str:
    """What the chat template writes after an assistant's answer ("<|im_end|>\n" for Qwen, "<turn|>\n" for
    Gemma 4), found by rendering a sample conversation, so any model's format works."""
    cached = getattr(tok, "_smarkv_end_of_turn", None)
    if cached is None:
        mark = "XQZJ"
        q = [{"role": "user", "content": "hi"}]
        full = tok.apply_chat_template(q + [{"role": "assistant", "content": mark}], tokenize=False)
        prompt = tok.apply_chat_template(q, tokenize=False, add_generation_prompt=True)
        tail = full[len(prompt):] if full.startswith(prompt) else full[full.rfind(mark) - 1:]
        cached = tail.split(mark, 1)[1] if mark in tail else "\n"
        tok._smarkv_end_of_turn = cached
    return cached


def tokenize(tok, msgs: list[dict], max_len: int) -> tuple[list[int], list[int]] | None:
    """input_ids and labels with everything but assistant replies masked (-100)."""
    def render(part: list[dict], gen_prompt: bool) -> list[int]:
        text = tok.apply_chat_template(part, tokenize=False, add_generation_prompt=gen_prompt)
        return tok(text, add_special_tokens=False)["input_ids"]

    # The answer is appended exactly as the model produces it at inference: after the generation
    # prompt, "answer" + the template's end-of-turn text. Rendering the answer through the chat template
    # instead would add Qwen3's empty "<think>\n\n</think>" block, which the instruct model never generates:
    # training on it teaches the wrong format (measured: the model then answers with garbage like "<tool_call>").
    end = tok(end_of_turn(tok), add_special_tokens=False)["input_ids"]
    ids: list[int] = []
    labels: list[int] = []
    for i, m in enumerate(msgs):
        if m["role"] != "assistant":
            continue
        prompt = render(msgs[:i], gen_prompt=True)       # ...question + "<|im_start|>assistant\n"
        if prompt[: len(ids)] != ids:
            return None  # template doesn't extend the earlier turns cleanly: skip rather than mislabel
        answer = tok(m["content"].strip(), add_special_tokens=False)["input_ids"] + end
        labels += [-100] * (len(prompt) - len(ids)) + answer
        ids = prompt + answer
    if not any(l != -100 for l in labels):
        return None
    return ids[:max_len], labels[:max_len]


def load_model(base: Path, quantize: bool, cpu_modules: list[str]):
    """The base model for QLoRA on a small GPU.

    Without `cpu_modules`: a pre-quantized checkpoint loaded straight onto the GPU.
    With them: the parts are placed by hand. The model is read into RAM, the language layers' linear weights are
    compressed to 4-bit on the GPU, and `cpu_modules` stay in RAM and run on the CPU. Gemma 4's per-layer
    embeddings are 5.6GB (more than the whole GPU) but are only a table lookup, cheap on the CPU. (Letting
    accelerate place them "on the CPU" streams them to the GPU on every use: measured, out of memory.)"""
    import torch
    from peft import prepare_model_for_kbit_training
    from transformers import AutoConfig, AutoModelForCausalLM, AutoModelForImageTextToText

    cfg = AutoConfig.from_pretrained(base)
    multimodal = any("ConditionalGeneration" in x for x in (cfg.architectures or []))
    cls = AutoModelForImageTextToText if multimodal else AutoModelForCausalLM
    if not cpu_modules:
        model = cls.from_pretrained(base, device_map={"": 0}, dtype=torch.bfloat16)
        return prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    import bitsandbytes as bnb

    model = cls.from_pretrained(base, device_map={"": "cpu"}, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    keep = [model.get_submodule(m) for m in cpu_modules]
    keep_ids = {id(m) for k in keep for m in k.modules()}

    def to_4bit(lin: torch.nn.Linear) -> torch.nn.Module:
        q = bnb.nn.Linear4bit(lin.in_features, lin.out_features, bias=lin.bias is not None,
                              compute_dtype=torch.bfloat16, quant_type="nf4", compress_statistics=True)
        q.weight = bnb.nn.Params4bit(lin.weight.data, requires_grad=False, quant_type="nf4", compress_statistics=True)
        if lin.bias is not None:
            q.bias = torch.nn.Parameter(lin.bias.data, requires_grad=False)
        return q.to("cuda")  # compressed while moving to the GPU

    text = getattr(model.model, "language_model", model.model)
    layers = text.layers
    for layer in layers:  # one layer at a time: never the whole model on the GPU uncompressed
        for name, child in list(layer.named_modules()):
            for cname, c in list(child.named_children()):
                if isinstance(c, torch.nn.Linear) and quantize:
                    setattr(child, cname, to_4bit(c))
        layer.to("cuda")
    for mod in model.modules():  # everything else small (embedding, norms, projections) to the GPU
        if id(mod) in keep_ids or mod is model:
            continue
        for pname, prm in list(mod.named_parameters(recurse=False)):
            if prm.device.type == "cpu":
                prm.data = prm.data.to("cuda")
        for bname, buf in list(mod.named_buffers(recurse=False)):
            if buf.device.type == "cpu":
                setattr(mod, bname, buf.to("cuda"))
    for k in keep:  # stays in RAM; an embedding looks up on the CPU and hands the result to the GPU
        if isinstance(k, torch.nn.Embedding):
            fwd = k.forward
            k.forward = lambda ids, *a, _f=fwd, **kw: _f(ids.to("cpu"), *a, **kw).to("cuda")
    for p in model.parameters():
        p.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    torch.cuda.empty_cache()
    return model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, type=Path)
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=1024)
    ap.add_argument("--grad-accum", type=int, default=4)  # more, smaller steps learn facts better
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quantize", action="store_true", help="compress the weights to 4-bit while loading")
    ap.add_argument("--cpu-modules", default="", help="comma-separated modules kept in RAM on the CPU (too big "
                                                      "for the GPU, cheap to run there, e.g. per-layer embeddings)")
    a = ap.parse_args()

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoTokenizer

    t0 = time.monotonic()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    if not torch.cuda.is_available():
        emit(event="error", text="No CUDA GPU visible to PyTorch: training needs an NVIDIA GPU.")
        return 2

    tok = AutoTokenizer.from_pretrained(a.base)
    examples = load_examples(a.data)
    encoded = [e for e in (tokenize(tok, m, a.max_len) for m in examples) if e]
    if len(encoded) < 4:
        emit(event="error", text=f"Only {len(encoded)} usable examples: need at least 4.")
        return 2
    random.shuffle(encoded)
    n_eval = max(1, len(encoded) // 10)
    eval_set, train_set = encoded[:n_eval], encoded[n_eval:]

    model = load_model(a.base, a.quantize, [m for m in a.cpu_modules.split(",") if m])
    lin = "q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj"
    model = get_peft_model(model, LoraConfig(
        r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0.05, bias="none", task_type="CAUSAL_LM",
        # only the language model learns (a multimodal checkpoint also has vision/audio layers with these names)
        target_modules=rf"^(?!.*(vision|audio)).*\.({lin})$"))
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    emit(event="loaded", train=len(train_set), eval=len(eval_set), trainable_params=trainable,
         vram_gb=round(torch.cuda.memory_allocated() / 1024**3, 2))

    inner = model.get_base_model()  # the model under the LoRA wrapper
    text_model = getattr(inner.model, "language_model", inner.model)  # multimodal: the text part
    cfg = getattr(inner.config, "text_config", inner.config)
    softcap = getattr(cfg, "final_logit_softcapping", None)  # Gemma: logits = cap * tanh(logits / cap)
    from torch.utils.checkpoint import checkpoint

    def loss_of(ids, labels) -> torch.Tensor:
        """Mean cross-entropy over answer tokens only, computed in chunks. A full [tokens x 152k vocab]
        fp32 logits table (+ its gradient) for a 1k-token example ran a 6GB GPU out of memory."""
        x = torch.tensor([ids], device="cuda")
        hidden = text_model(input_ids=x).last_hidden_state[0]            # [T, H]
        y = torch.tensor(labels[1:], device="cuda")                       # token t+1 is predicted at t
        pos = (y != -100).nonzero(as_tuple=True)[0]
        if len(pos) == 0:
            return hidden.sum() * 0
        head = inner.lm_head

        def chunk_loss(h, t):
            logits = head(h).float()
            if softcap:
                logits = softcap * torch.tanh(logits / softcap)
            return torch.nn.functional.cross_entropy(logits, t, reduction="sum")
        total = hidden.new_zeros((), dtype=torch.float32)
        for i in range(0, len(pos), LOSS_CHUNK):
            p = pos[i:i + LOSS_CHUNK]
            total = total + checkpoint(chunk_loss, hidden[p], y[p], use_reentrant=False)
        return total / len(pos)

    def is_oom(e: BaseException) -> bool:
        m = str(e).lower()
        return isinstance(e, torch.cuda.OutOfMemoryError) or "out of memory" in m or "device not ready" in m

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = [loss_of(i, l).item() for i, l in eval_set]
        model.train()
        return sum(losses) / len(losses)

    before = evaluate()
    emit(event="eval", when="before", loss=round(before, 4))

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    steps = max(1, math.ceil(len(train_set) * a.epochs / a.grad_accum))
    warmup = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warmup) * max(0.0, (steps - s) / max(1, steps - warmup)) if s >= warmup
        else (s + 1) / warmup)

    model.train()
    order: list[int] = []
    running = [0.0]
    skipped = 0
    for step in range(steps):
        for _ in range(a.grad_accum):
            if not order:
                order = list(range(len(train_set)))
                random.shuffle(order)
            ids, labels = train_set[order.pop()]
            try:
                loss = loss_of(ids, labels) / a.grad_accum
                loss.backward()
                running.append(loss.item() * a.grad_accum)
            except (RuntimeError, torch.cuda.OutOfMemoryError) as e:
                if not is_oom(e):
                    raise
                skipped += 1  # too long for this GPU: skip it rather than lose the whole run
                loss = None
                torch.cuda.empty_cache()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        emit(event="step", step=step + 1, steps=steps, loss=round(sum(running[-a.grad_accum:]) / a.grad_accum, 4),
             seconds=round(time.monotonic() - t0, 1))

    after = evaluate()
    emit(event="eval", when="after", loss=round(after, 4))
    a.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(a.out)
    emit(event="done", adapter=str(a.out), eval_before=round(before, 4), eval_after=round(after, 4),
         steps=steps, skipped=skipped, seconds=round(time.monotonic() - t0, 1))
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:  # report, don't dump a traceback on the user
        emit(event="error", text=f"{type(e).__name__}: {e}")
        import traceback
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)
