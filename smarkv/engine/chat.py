"""Run one chat turn: pick the effort level, make sure the right model is loaded, stream the answer.

Events (dicts) yielded to the UI:
  decision  {level, auto, reasons}
  status    {text, transient?}  (transient: progress that replaces the previous one)
  model     {id, title}
  thinking  {text}
  content   {text}
  stats     {tokens, seconds, tokens_per_sec, prompt_tokens_per_sec, draft_accept}
  sources   {items: [{n, file, text, similarity}]}  (passages from your files given to the model)
  error     {text}
"""

from __future__ import annotations

import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait

from smarkv.engine import effort
from smarkv.engine.governor import Governor, GovernorError
from smarkv.engine.server import ServerError
from smarkv.kb import index as kb_index
from smarkv.kb.store import Hit, KnowledgeBase

SYSTEM_PROMPT = (
    "You are SmarkV, a smart, direct assistant running locally on the user's own computer. "
    "Answer in the same language the user writes in. Be clear and helpful, without unnecessary warnings."
)

JUDGE_PROMPT = (
    "Below are {n} independent attempts at answering the user's last message. "
    "Check them against each other, find mistakes, and write the single best final answer. "
    "Write only the final answer, as if you were answering the user directly.\n\n{attempts}"
)


SOURCES_PROMPT = (
    "\n\nExcerpts from the user's own files that may be relevant to their last message are below. "
    "When you use one, cite it like [1]. If they don't contain the answer, say so briefly and answer "
    "from your own knowledge.\n\n{sources}"
)


def _retrieval_query(messages: list[dict]) -> str:
    users = [m["content"] for m in messages if m["role"] == "user"]
    if not users:
        return ""
    # A short follow-up ("and the second one?") means little alone: add the previous question.
    if len(users) > 1 and len(users[-1].split()) < 6:
        return users[-2][-500:] + "\n" + users[-1]
    return users[-1]


def _with_sources(msgs: list[dict], hits: list[Hit]) -> list[dict]:
    block = "\n\n".join(f"[{i + 1}] (from {h.file_name})\n{h.text}" for i, h in enumerate(hits))
    system = {**msgs[0], "content": msgs[0]["content"] + SOURCES_PROMPT.format(sources=block)}
    return [system, *msgs[1:]]


def _with_system(messages: list[dict]) -> list[dict]:
    if messages and messages[0].get("role") == "system":
        return messages
    return [{"role": "system", "content": SYSTEM_PROMPT}, *messages]


def _stats(timings: dict, wall: float, tokens: int) -> dict:
    n = timings.get("predicted_n") or tokens
    tps = timings.get("predicted_per_second") or (n / wall if wall else 0)
    out = {"type": "stats", "tokens": n, "seconds": round(wall, 2), "tokens_per_sec": round(tps, 1),
           "prompt_tokens_per_sec": round(timings.get("prompt_per_second", 0), 1)}
    if timings.get("draft_n"):
        out["draft_accept"] = round(timings.get("draft_n_accepted", 0) / timings["draft_n"], 2)
    return out


def run(gov: Governor, messages: list[dict], level_choice: str = "auto",
        kb: KnowledgeBase | None = None, personal: bool = False) -> Iterator[dict]:
    user_text = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    if personal:
        # The personal model is the fast model + your adapter: it answers directly, without thinking.
        level = effort.LEVELS["normal"]
        yield {"type": "decision", "level": level.name, "auto": False, "reasons": ["your personal model"]}
    elif level_choice == "auto":
        d = effort.detect(user_text, history_len=len(messages))
        yield {"type": "decision", "level": d.level, "auto": True, "reasons": d.reasons}
        level = effort.LEVELS[d.level]
    else:
        level = effort.LEVELS[level_choice]
        yield {"type": "decision", "level": level.name, "auto": False, "reasons": ["chosen by you"]}

    gov.busy += 1
    try:
        hits: list[Hit] = []
        if kb is not None:
            try:
                hits = kb_index.search(kb, gov.embedder, _retrieval_query(messages))
            except Exception as e:  # search trouble must never block the answer
                yield {"type": "status", "text": f"Couldn't search your files ({e}). Answering without them."}
            if hits:
                yield {"type": "sources", "items": [
                    {"n": i + 1, "file": h.file_name, "text": h.text, "similarity": h.similarity}
                    for i, h in enumerate(hits)]}

        lora = None
        if personal:
            model, lora, title = _personal_model(gov)
        else:
            model, level = gov.model_for(level)
            title = model.title
        if not (gov.model and gov.model.id == model.id and gov.server and gov.server.running
                and getattr(gov, "lora", None) == lora):
            yield {"type": "status", "text": f"Loading {title}..."}
            t0 = time.monotonic()
            server = gov.ensure(model, lora=lora) if lora else gov.ensure(model)
            yield {"type": "status", "text": f"Loaded in {time.monotonic() - t0:.1f}s"}
        else:
            server = gov.ensure(model, lora=lora) if lora else gov.ensure(model)
        yield {"type": "model", "id": "personal" if lora else model.id, "title": title}

        msgs = _with_system(messages)
        if hits:
            msgs = _with_sources(msgs, hits)
        if level.attempts > 1:
            yield from _run_max(server, msgs, level)
        else:
            yield from _stream(server, msgs, level)
    except (GovernorError, ServerError) as e:
        yield {"type": "error", "text": str(e)}
    except Exception as e:  # network errors to the local server etc.
        yield {"type": "error", "text": f"Engine error: {e}"}
    finally:
        gov.busy -= 1
        gov.touch()


def _personal_model(gov: Governor):
    from pathlib import Path

    from smarkv.train import env as train_env
    from smarkv.train import personal as personal_mod

    adapter = personal_mod.active()
    if adapter is None:
        raise GovernorError("You don't have a personal model yet. Train one first (smarkv train run).")
    base = gov.installed("instant")
    if base is None or base.id != train_env.BASE_MODEL_ID:
        raise GovernorError(f"The personal model runs on {train_env.BASE_MODEL_ID}, which isn't installed.")
    return base, Path(adapter.file), f"your personal model ({adapter.name})"


def _stream(server, msgs, level) -> Iterator[dict]:
    t0 = time.monotonic()
    count, timings = 0, {}
    for ev in server.stream(msgs, thinking=level.thinking, max_tokens=level.max_tokens,
                            temperature=level.temperature):
        if ev["type"] == "timings":
            timings = ev
            continue
        count += 1
        yield ev
    yield _stats(timings, time.monotonic() - t0, count)


def _attempt(server, msgs, level, seed: int, cancel: threading.Event, progress: list, i: int) -> dict:
    """One Max attempt, streamed so it can be stopped between tokens (e.g. the user left)."""
    reasoning, content, timings = [], [], {}
    for ev in server.stream(msgs, thinking=True, max_tokens=level.max_tokens,
                            temperature=level.temperature, seed=seed):
        if cancel.is_set():
            break  # leaving the loop closes the stream: the engine stops this attempt
        if ev["type"] == "timings":
            timings = ev
        else:
            (reasoning if ev["type"] == "thinking" else content).append(ev["text"])
            progress[i] += 1
    return {"content": "".join(content), "reasoning": "".join(reasoning), "timings": timings}


def _run_max(server, msgs, level, heartbeat_s: float = 5) -> Iterator[dict]:
    """Several thinking attempts in parallel (server has 2 slots), then one judged final answer."""
    n = level.attempts
    yield {"type": "status", "text": f"Max: {n} attempts thinking in parallel..."}
    t0 = time.monotonic()
    cancel, progress = threading.Event(), [0] * n
    pool = ThreadPoolExecutor(n)
    try:
        futures = [pool.submit(_attempt, server, msgs, level, 1000 + i, cancel, progress, i) for i in range(n)]
        while wait(futures, timeout=heartbeat_s).not_done:
            # Regular events keep the UI alive and let the caller stop us if the user leaves.
            yield {"type": "status", "transient": True,
                   "text": f"Max: {n} attempts thinking... {sum(progress)} tokens, {time.monotonic() - t0:.0f}s"}
        results = [f.result() for f in futures]
    finally:
        cancel.set()
        pool.shutdown(wait=True)
    total_tokens = sum(r["timings"].get("predicted_n", 0) for r in results)
    yield {"type": "thinking", "text": "".join(
        f"── Attempt {i + 1} ──\n{r['reasoning']}\n\n→ {r['content']}\n\n" for i, r in enumerate(results))}
    yield {"type": "status", "text": f"{n} attempts done in {time.monotonic() - t0:.0f}s. Checking them..."}

    attempts = "\n\n".join(f"### Attempt {i + 1}\n{r['content']}" for i, r in enumerate(results))
    judge_msgs = [*msgs, {"role": "user", "content": JUDGE_PROMPT.format(n=n, attempts=attempts)}]
    t1 = time.monotonic()
    count, timings = 0, {}
    for ev in server.stream(judge_msgs, thinking=False, max_tokens=8192, temperature=0.3):
        if ev["type"] == "timings":
            timings = ev
            continue
        count += 1
        yield ev
    st = _stats(timings, time.monotonic() - t1, count)
    st["tokens"] = st["tokens"] + total_tokens
    st["seconds"] = round(time.monotonic() - t0, 2)
    yield st
