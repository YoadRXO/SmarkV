"""Run one chat turn: pick the effort level, make sure the right model is loaded, stream the answer.

Events (dicts) yielded to the UI:
  decision  {level, auto, reasons}
  status    {text, transient?}  (transient: progress that replaces the previous one)
  model     {id, title}
  thinking  {text}
  content   {text}
  stats     {tokens, seconds, tokens_per_sec, prompt_tokens_per_sec, draft_accept}
  sources   {items: [{n, file, text, similarity}]}  (passages from your files given to the model)
  tool      {name, code, output, ok}  (the model ran Python to compute or check something)
  escalate  {to, text}                (the fast model found the question hard: a bigger one takes over)
  image     {name, url, prompt, seed, seconds, width, height}  (a picture was made)
  video     {name, url, prompt, seed, seconds, frames}          (a clip was made)
  error     {text}
"""

from __future__ import annotations

import json
import queue
import re
import threading
import time
from pathlib import Path
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor, wait

from smarkv.engine import effort, router
from smarkv.engine.governor import Governor, GovernorError
from smarkv.engine.server import ServerError
from smarkv.kb import index as kb_index
from smarkv.kb.store import Hit, KnowledgeBase
from smarkv.media import images, video
from smarkv.tools import claims
from smarkv.tools import files as file_tools
from smarkv.engine import loops
from smarkv.tools import mcp
from smarkv.tools import screens
from smarkv.tools.sandbox import TOOL_SPEC, run_python

SYSTEM_PROMPT = (
    "You are SmarkV, a smart, direct assistant running locally on the user's own computer. "
    "Answer in the same language the user writes in; write Hebrew only in Hebrew letters. "
    "Be clear and helpful, without unnecessary warnings. "
    "If you are not sure of a fact (a name, a date, a number), say that you're not sure instead of guessing."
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


FILES_PROMPT = (
    "\n\nYou CAN read the user's files once they add them to SmarkV: they are searched before every answer "
    "and relevant excerpts are shown to you. Files added so far: {names}."
)
NO_FILES_PROMPT = (
    "\n\nThe user hasn't added any files to SmarkV yet. If they ask about their files or documents, don't say "
    "you can't access files: tell them to open \"Teach\" at the top of SmarkV (or drag files into the window). "
    "SmarkV can read PDF, Word, HTML, text, Markdown and code files, then answer from them, make flashcards "
    "and quizzes, and train a personal model on them."
)


def _abilities_note(gov) -> str:
    """What SmarkV can do on this computer, so the model never denies a feature the user can use
    (measured: asked "can you see screenshots?", it said no although the vision expert was installed)."""
    def has(role: str) -> bool:
        try:
            return gov.installed(role) is not None
        except Exception:
            return False
    can = ["learn the user's files: they add them under \"Teach\" (PDF, Word, web pages, text, notes, code) and SmarkV trains on them and also keeps them to look up exact details",
           "make flashcards, quizzes and summaries of those files on the \"Study\" page"]
    if has("vision"):
        can.append("look at pictures and screenshots: the user adds them with \"Add a file or picture\" or pastes "
                   "them into the question box")
        if screens.folders():
            can.append("look at the user's latest screenshot by itself: when they ask about their screenshot, SmarkV "
                       "opens the newest one from their Screenshots folder and shows it to you")
    if has("image"):
        can.append("draw pictures when the user writes \"draw ...\"")
    if has("video"):
        can.append("make short video clips when the user writes \"make a video of ...\" (takes minutes)")
    if has("stt"):
        can.append("listen: the user clicks \"Speak\"")
    if has("tts"):
        can.append("read answers aloud (\"Read answers aloud\" or \"Read it to me\")")
    return ("\n\nWhat SmarkV (you) can do on this computer: " + "; ".join(can) + ". With your tools you can also look inside the user's folders, find and open their files, and run Python. "
            "You can't see the live screen or browse the internet. "
            "When you write Hebrew, write natural, correct Hebrew.")


def _files_note(kb: KnowledgeBase) -> str:
    try:
        names = [f.name for f in kb.files()]
    except Exception:
        return ""
    if not names:
        return NO_FILES_PROMPT
    shown = ", ".join(names[:30]) + (f" and {len(names) - 30} more" if len(names) > 30 else "")
    return FILES_PROMPT.format(names=shown)


ESCALATE_TOKEN = "[ESCALATE]"
ESCALATE_HINT = (f"\n\nIf answering well needs multi-step reasoning, real math, or writing code, reply with only "
                 f"{ESCALATE_TOKEN} and nothing else: a stronger model will answer instead.")
SOLVE_WORDS = re.compile(r"\b(solve|find|calculate|compute|determine|answer)\b|פתור|תפתור|פתרי|תפתרי|חשב|תחשב|מצא|תמצא"
                         r"|כמה|הוכח|תוכיח|פתרון", re.IGNORECASE)
PICTURE_PROBLEM_HINT = (
    "The user's picture contains a problem to solve. Work like this, and show it:\n"
    "1. Start your answer with a short section \"What I see in the picture\": every element, every value with its "
    "unit, and how they connect (for a circuit: one line per component: name, value, the two nodes it sits between, "
    "and for sources which side is + or where the arrow points). Look once, carefully; don't keep re-checking. If "
    "something is unclear, write your assumption in that list, so the user can correct it.\n"
    "2. Set up the equations from that description (for circuits: KCL/KVL or nodal analysis, signs stated).\n"
    "3. Solve them with run_python (sympy or numpy). Never solve a system by hand.\n"
    "4. Check: substitute the solution back into every equation with run_python, and fix anything that doesn't hold.\n"
    "5. Give the final answer clearly, with units.")
TOOL_MARKUP = "<|tool_call>"  # Gemma's raw tool-call text, if it writes one when no tools are offered
MAX_TOOL_ROUNDS = 6  # room to try another way when the first look finds nothing
MAX_TOOL_ROUNDS_CODE = 30  # fixing code: run, edit, run again... (6 ran out before the first edit; 15 after 3 of 6 bugs)
AGENT_HINT = (
    "Before you tell the user you can't do something, or ask them to do it themselves, check whether one of your "
    "tools can do it, and try. If the first try finds nothing, try another way: other words, another folder, look "
    "inside the folder, compute it with Python. Only after you've really tried, say briefly what you tried and "
    "what the user could do. Don't use tools for questions you can answer well yourself. "
    "Never write what a program prints yourself: to show a program's output, run it with run_python and quote "
    "only what it really printed.")


def _ran_code_before(messages: list[dict]) -> bool:
    """A follow-up in a conversation about code ("fix it", "run it again") stays with the brain, which can run it."""
    earlier = [router.text_of(m["content"]) for m in messages[:-1][-4:]]
    return any("```" in t or router.route([{"role": "user", "content": t}]).domain in ("math", "code") for t in earlier)


def _retrieval_query(messages: list[dict]) -> str:
    users = [router.text_of(m["content"]) for m in messages if m["role"] == "user"]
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
    """One chat turn. If the answer claims to have run Python but nothing was run (a model without the tool, or
    one that didn't call it), the code is run here for real and the real output is shown: never made-up results."""
    from smarkv.engine import chatlog

    log = chatlog.Recorder(messages, level_choice, personal)
    crash: BaseException | None = None
    try:
        for ev in _run_checked(gov, messages, level_choice, kb, personal):
            log.observe(ev)
            yield ev
    except BaseException as e:  # logged, then raised as before (GeneratorExit: the user left)
        crash = e
        raise
    finally:
        log.finish(crash)


def _run_checked(gov: Governor, messages: list[dict], level_choice: str, kb: KnowledgeBase | None,
                 personal: bool) -> Iterator[dict]:
    answer: list[str] = []
    ran_python = False
    held_stats: list[dict] = []
    inner = _run(gov, messages, level_choice, kb, personal)
    try:
        for ev in inner:
            kind = ev["type"]
            if kind == "escalate":
                answer = []
            elif kind == "content":
                answer.append(ev["text"])
            elif kind == "tool" and ev.get("name") == "run_python":
                ran_python = True
            elif kind == "stats":  # the real-run check comes before the closing stats
                held_stats.append(ev)
                continue
            yield ev
    finally:
        inner.close()
    if not ran_python:
        yield from _check_claimed_run("".join(answer))
    yield from held_stats


def _check_claimed_run(answer: str) -> Iterator[dict]:
    claim = claims.find(answer)
    if claim is None:
        return
    yield {"type": "status", "text": "The answer says it ran Python: running it for real..."}
    code = claim.code
    r = run_python(code)
    if not r.ok and claim.all_code != claim.code and "NameError" in r.stderr:
        code = claim.all_code  # the program was split over several blocks
        r = run_python(code)
    yield {"type": "tool", "name": "run_python", "code": code, "output": r.for_model()[:4000], "ok": r.ok,
           "label": "SmarkV ran the answer's code for real",
           "summary": "Ran the code from this answer for real ✓" if r.ok else "Ran the code from this answer: it failed"}
    real = r.for_model()
    if not r.ok:
        yield {"type": "content", "text": "\n\n---\n⚠️ **Running this code for real failed** - the output written above "
                                          f"was not real:\n```\n{real[:1500]}\n```\n"}
        return
    wrong = claims.missing(claim.claimed, r.stdout)
    if wrong:
        yield {"type": "content", "text": "\n\n---\n⚠️ **Running this code for real prints something else** - the "
                                          f"output written above was not real. It actually prints:\n```\n{real[:1500]}\n```\n"
                                          "Not in the real output: " + "; ".join(f"`{w.strip()}`" for w in wrong[:5]) + "\n"}


def _run(gov: Governor, messages: list[dict], level_choice: str, kb: KnowledgeBase | None,
         personal: bool) -> Iterator[dict]:
    user_text = next((router.text_of(m["content"]) for m in reversed(messages) if m["role"] == "user"), "")
    image_prompt = images.wants_image(user_text)
    if image_prompt:
        yield from _draw(gov, image_prompt)
        return
    video_prompt = video.wants_video(user_text)
    if video_prompt:
        yield from _film(gov, video_prompt)
        return
    shot_attached = False
    if screens.wanted([router.text_of(m["content"]) for m in messages if m["role"] == "user"]) \
            and not router.has_image(messages[-1:]):
        shot = screens.latest()
        if shot is not None and gov.installed("vision") is not None:
            try:
                url = screens.data_url(shot)
            except (OSError, ValueError) as e:
                yield {"type": "status", "text": f"Couldn't open your latest screenshot ({e})."}
            else:
                last = messages[-1]
                messages = [*messages[:-1], {**last, "content": [
                    {"type": "text", "text": router.text_of(last["content"])},
                    {"type": "image_url", "image_url": {"url": url}}]}]
                yield {"type": "screenshot", "name": shot.name, "ago": screens.ago(shot), "url": url}
                shot_attached = True
    route = router.route(messages)
    picture_problem = False
    file_q = file_tools.mentions_files(user_text) and not shot_attached  # the screenshot is already there
    pre_hits: list[Hit] | None = None
    if personal and kb is not None:
        # What SmarkV learned (the trained small model) answers questions about the user's files; anything
        # else goes to the brain, whose general knowledge and Hebrew are much better.
        try:
            pre_hits = kb_index.search(kb, gov.embedder, _retrieval_query(messages))
        except Exception:
            pre_hits = []
        if not pre_hits or route.domain == "vision":
            personal = False
    if personal:
        # The personal model is the fast model + your adapter: it answers directly, without thinking.
        level = effort.LEVELS["normal"]
        yield {"type": "decision", "level": level.name, "auto": False, "reasons": ["what SmarkV learned from your files"],
               "domain": "general"}
    elif route.domain == "vision":
        # A problem in a picture (a circuit, an exercise, a graph) is thought through; other pictures are described.
        # Not with thinking mode: on a circuit photo it looped "Wait, let me look again..." for 10+ minutes.
        # Instead a fixed method: write down what the picture shows (the user can correct it), Python does the math.
        picture_problem = bool(router.MATH_WORDS.search(user_text) or SOLVE_WORDS.search(user_text))
        level = effort.LEVELS["normal"]
        yield {"type": "decision", "level": level.name, "auto": level_choice == "auto",
               "reasons": ["a problem in a picture: read it, then solve with Python" if picture_problem
                           else "looking at your picture"], "domain": "vision"}
    elif level_choice == "auto":
        d = effort.detect(user_text, history_len=len(messages))
        if d.level == "instant" and file_q:  # only the brain can find and open the user's files
            d = effort.Decision("normal", d.score, ["about your files: the main brain can open them"])
        elif d.level == "instant" and (route.domain in ("math", "code") or _ran_code_before(messages)):
            # Only the brain can run Python: the fast model wrote "Run output: ..." it made up (measured).
            d = effort.Decision("normal", d.score, ["math or code: the main brain can run Python"])
        level = effort.LEVELS[d.level]
        yield {"type": "decision", "level": d.level, "auto": True, "reasons": d.reasons, "domain": route.domain}
    else:
        level = effort.LEVELS[level_choice]
        yield {"type": "decision", "level": level.name, "auto": False, "reasons": ["chosen by you"],
               "domain": route.domain}

    gov.busy += 1
    try:
        hits: list[Hit] = pre_hits or []
        if kb is not None and pre_hits is None:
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
        elif route.domain == "vision":
            brain = gov.installed("brain")
            model = brain if brain is not None and _sees_images(brain) else gov.installed("vision")
            if model is None:
                raise GovernorError("To understand images, install the vision expert: "
                                    "smarkv models download vision-4b")
            title = model.title
        else:
            model, level = gov.model_for(level)
            title = model.title
        server = yield from _load(gov, model, title, lora)

        if lora is not None:
            # What SmarkV learned answers with exactly the instructions it was trained with: the extra notes
            # (abilities, files) made it answer "please upload a file" instead of using what it learned (measured).
            msgs = _with_system(messages)
        elif model.role == "instant":
            # The small model reads the abilities list as "ask for a file": asked who wrote Hatikvah, it asked
            # for the lyrics (measured). Questions about files and abilities go to the brain, so it doesn't need it.
            msgs = _with_system(messages)
        else:
            msgs = _add_to_system(_with_system(messages), _abilities_note(gov))
            if kb is not None:
                msgs = _add_to_system(msgs, _files_note(kb))
        if hits:
            msgs = _with_sources(msgs, hits)
        tools = None
        if model.role == "brain" and level.attempts == 1:
            # The brain always has its tools (Python, the user's folders and files) and decides when to use them:
            # asked "what's in folder X", it looks instead of answering "I don't have access".
            if route.domain in router.SYSTEM_HINTS:
                msgs = _add_to_system(msgs, router.SYSTEM_HINTS[route.domain])
            picture = router.has_image(messages[-1:]) or shot_attached  # the picture is already here
            if picture_problem:
                msgs = _add_to_system(msgs, PICTURE_PROBLEM_HINT)
            if not picture:
                msgs = _add_to_system(msgs, file_tools.HINT)
            msgs = _add_to_system(msgs, AGENT_HINT)
            tools = [TOOL_SPEC] + ([] if picture else file_tools.SPECS)
            msgs, tools = (yield from _with_mcp(msgs, tools))
        can_escalate = (level_choice == "auto" and not personal and route.domain != "vision"
                        and model.role == "instant" and level.name == "instant")

        if level.attempts > 1:
            yield from _run_max(server, msgs, level)
        elif can_escalate:
            escalated = yield from _stream(server, _add_to_system(msgs, ESCALATE_HINT), level, watch_escalate=True)
            if escalated:
                level = effort.LEVELS["deep"]
                yield {"type": "escalate", "to": "deep", "text": "This needs more thought: the brain takes over."}
                model, level = gov.model_for(level)
                server = yield from _load(gov, model, model.title, None)
                deep_msgs = _add_to_system(_with_system(messages), _abilities_note(gov))
                if kb is not None:
                    deep_msgs = _add_to_system(deep_msgs, _files_note(kb))
                if hits:
                    deep_msgs = _with_sources(deep_msgs, hits)
                if model.role == "brain":  # the brain always has its tools, as in the normal path
                    if route.domain in router.SYSTEM_HINTS:
                        deep_msgs = _add_to_system(deep_msgs, router.SYSTEM_HINTS[route.domain])
                    deep_msgs = _add_to_system(_add_to_system(deep_msgs, file_tools.HINT), AGENT_HINT)
                    deep_msgs, deep_tools = (yield from _with_mcp(deep_msgs, [TOOL_SPEC] + file_tools.SPECS))
                    yield from _stream_tools(server, deep_msgs, level, deep_tools, images_ok=_sees_images(model),
                                             rounds=MAX_TOOL_ROUNDS_CODE if route.domain == "code" else MAX_TOOL_ROUNDS)
                else:
                    yield from _stream(server, deep_msgs, level)
        elif tools:
            yield from _stream_tools(server, msgs, level, tools, images_ok=_sees_images(model),
                                     rounds=MAX_TOOL_ROUNDS_CODE if route.domain == "code" else MAX_TOOL_ROUNDS)
        else:
            yield from _stream(server, msgs, level)
    except (GovernorError, ServerError) as e:
        yield {"type": "error", "text": str(e)}
    except Exception as e:  # network errors to the local server etc.
        yield {"type": "error", "text": f"Engine error: {e}"}
    finally:
        gov.busy -= 1
        gov.touch()


TRANSLATE_PROMPT = ("Rewrite this image request as a short English image description for an image generator: "
                    "subject, style, setting, lighting. Reply with only the description.\n\n{text}")


def _draw(gov: Governor, prompt: str) -> Iterator[dict]:
    yield {"type": "decision", "level": "normal", "auto": True, "reasons": ["asked for a picture"], "domain": "image"}
    gov.busy += 1
    try:
        english = yield from _english(gov, prompt)
        yield {"type": "status", "text": "Drawing (about 10-20 seconds)..."}
        pic = images.generate(gov, english)
        yield {"type": "image", "name": pic.name, "url": f"/images/{pic.name}", "prompt": pic.prompt,
               "seed": pic.seed, "seconds": pic.seconds, "width": pic.width, "height": pic.height}
        yield {"type": "content", "text": f"Here's your picture ({pic.width}×{pic.height}, {pic.seconds:.0f}s)."}
        yield {"type": "stats", "tokens": 0, "seconds": pic.seconds, "tokens_per_sec": 0, "prompt_tokens_per_sec": 0}
    except (images.ImageError, GovernorError, ServerError) as e:
        yield {"type": "error", "text": str(e)}
    except Exception as e:
        yield {"type": "error", "text": f"Image error: {e}"}
    finally:
        gov.busy -= 1
        gov.touch()


def _english(gov: Governor, prompt: str):
    """Image/video models understand English: translate other languages with the brain first (the fast
    model mistranslated "חתול כתום ישן" - an orange cat sleeping - as "a vintage red cat")."""
    if not (re.search(r"[^\x00-\x7F]", prompt) and re.search(r"[^\W\d_a-zA-Z]", prompt)):
        return prompt
    yield {"type": "status", "text": "Translating the description..."}
    writer, _ = gov.model_for(effort.LEVELS["normal"])
    r = gov.ensure(writer).chat([{"role": "user", "content": TRANSLATE_PROMPT.format(text=prompt)}],
                                thinking=False, max_tokens=150, temperature=0.3)
    return r["content"].strip().strip('"') or prompt


def _film(gov: Governor, prompt: str) -> Iterator[dict]:
    yield {"type": "decision", "level": "normal", "auto": True, "reasons": ["asked for a video (experimental)"],
           "domain": "video"}
    gov.busy += 1
    try:
        english = yield from _english(gov, prompt)
        yield {"type": "status", "text": "Making a 2-second clip: this takes a few minutes on a laptop GPU..."}
        events: queue.Queue = queue.Queue()
        box: dict = {}

        def work():
            try:
                box["clip"] = video.generate(gov, english, on_progress=events.put)
            except Exception as e:  # handed to the generator below
                box["error"] = e
            finally:
                events.put(None)
        threading.Thread(target=work, name="smarkv-video", daemon=True).start()
        t0 = time.monotonic()
        while (ev := events.get()) is not None:
            yield {"type": "status", "transient": True,
                   "text": f"Making the video: step {ev['step']}/{ev['steps']} ({time.monotonic() - t0:.0f}s)"}
        if "error" in box:
            raise box["error"]
        c = box["clip"]
        yield {"type": "video", "name": c.name, "url": f"/videos/{c.name}", "prompt": c.prompt, "seed": c.seed,
               "seconds": c.seconds, "frames": c.frames}
        yield {"type": "content", "text": f"Here's your clip ({c.frames} frames at {video.FPS} fps, made in "
                                          f"{c.seconds / 60:.1f} minutes)."}
        yield {"type": "stats", "tokens": 0, "seconds": c.seconds, "tokens_per_sec": 0, "prompt_tokens_per_sec": 0}
    except (video.VideoError, GovernorError, ServerError) as e:
        yield {"type": "error", "text": str(e)}
    except Exception as e:
        yield {"type": "error", "text": f"Video error: {e}"}
    finally:
        gov.busy -= 1
        gov.touch()


def _load(gov: Governor, model, title: str, lora):
    """Make sure the model is loaded (with status events); returns the server."""
    if not (gov.model and gov.model.id == model.id and gov.server and gov.server.running
            and getattr(gov, "lora", None) == lora):
        yield {"type": "status", "text": f"Loading {title}..."}
        t0 = time.monotonic()
        server = gov.ensure(model, lora=lora) if lora else gov.ensure(model)
        yield {"type": "status", "text": f"Loaded in {time.monotonic() - t0:.1f}s"}
    else:
        server = gov.ensure(model, lora=lora) if lora else gov.ensure(model)
    yield {"type": "model", "id": "personal" if lora else model.id, "title": title}
    return server


def _add_to_system(msgs: list[dict], text: str) -> list[dict]:
    return [{**msgs[0], "content": msgs[0]["content"] + "\n\n" + text.strip()}, *msgs[1:]]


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


def _stream(server, msgs, level, watch_escalate: bool = False):
    """Stream an answer. With watch_escalate, the first characters are held back until it's clear the
    model isn't asking to escalate; returns True (and stops generating) if it is."""
    t0 = time.monotonic()
    count, timings = 0, {}
    held: list[dict] = []
    deciding = watch_escalate
    stream = loops.guarded(server, msgs, thinking=level.thinking, max_tokens=level.max_tokens,
                           temperature=level.temperature)
    try:
        for ev in stream:
            if ev["type"] == "timings":
                timings = ev
                continue
            if ev["type"] == "tool_call":
                continue
            if ev["type"] == "loop":
                yield _loop_status(ev)
                continue
            count += 1
            if deciding:
                held.append(ev)
                text = "".join(e.get("text", "") for e in held if e["type"] == "content").lstrip()
                if text.startswith(ESCALATE_TOKEN[: len(text)]) and len(text) < len(ESCALATE_TOKEN):
                    continue  # could still become [ESCALATE]
                if text.startswith(ESCALATE_TOKEN):
                    return True
                deciding = False
                yield from held
                continue
            yield ev
    finally:
        stream.close()
    if deciding:  # ended while still undecided (a tiny answer): show it
        yield from held
    yield _stats(timings, time.monotonic() - t0, count)
    return False


def _sees_images(model) -> bool:
    return any("mmproj" in f["file"] for f in model.extra_files)


def _with_mcp(msgs, tools):
    """Connect to the user's MCP servers (started once, then kept running) and offer their tools too."""
    m = mcp.manager()
    try:
        specs = m.specs()
    except Exception as e:  # MCP trouble must never block the answer
        yield {"type": "status", "text": f"Couldn't connect to the MCP servers ({e})."}
        return msgs, tools
    failed = [s for s in m.servers.values() if s.error and s.transport is None]
    for s in failed:
        if not getattr(s, "_reported", False):
            s._reported = True
            yield {"type": "status", "text": f"The MCP server {s.name} didn't start: {s.error[:150]}"}
    if not specs:
        return msgs, tools
    return _add_to_system(msgs, m.hint()), tools + specs


def _stream_tools(server, msgs, level, tools, images_ok: bool = False,
                  rounds: int = MAX_TOOL_ROUNDS) -> Iterator[dict]:
    """Stream an answer, running the model's tool calls (sandboxed Python, the user's files) between rounds."""
    t0 = time.monotonic()
    msgs = list(msgs)
    count, timings_n = 0, 0
    last_timings: dict = {}
    stuck = False
    actions = loops.ActionGuard()
    edited: set[str] = set()  # Python files changed in this answer: run by SmarkV before it ends
    originals: dict[str, str] = {}  # their text before the first change: are the tests still all there?
    continues = 0
    runs: dict = {}  # file path -> (its text, output) the last time it was run: notices "ran it again, unchanged"
    for rnd in range(rounds + 1):
        content, calls = [], []
        offer = tools if rnd < rounds and not actions.give_up else None  # last round: answer with what you have
        if offer and stuck:
            # It ran the same unchanged file again: this round it can only open and change files (measured: notes
            # alone didn't stop it re-running the file 14 times without editing).
            offer = [t for t in tools if t["function"]["name"] in EDIT_TOOLS] or offer
        stuck = False
        if offer is None and rnd:
            msgs.append({"role": "user", "content": "(No more tool use now: answer with what you found so far, and "
                                                    "say briefly what you tried if you didn't find it. If you were "
                                                    "changing a file, say exactly what you changed and what still "
                                                    "fails.)"})
        msgs = _compact(msgs)
        for ev in loops.guarded(server, msgs, thinking=level.thinking, max_tokens=level.max_tokens,
                                temperature=level.temperature, tools=offer):
            if ev["type"] == "loop":
                yield _loop_status(ev)
                continue
            if ev["type"] == "timings":
                last_timings = ev
                timings_n += ev.get("predicted_n", 0) or 0
            elif ev["type"] == "tool_call":
                calls.append(ev)
            else:
                count += 1
                if ev["type"] == "content":
                    content.append(ev["text"])
                    so_far = "".join(content).lstrip()
                    # A reply that starts like tool-call markup ("<|tool_call>call:...") is held back, never shown
                    if TOOL_MARKUP.startswith(so_far[:len(TOOL_MARKUP)]) or so_far.startswith(TOOL_MARKUP):
                        continue
                    held = "".join(content)[:-len(ev["text"])]
                    if held and TOOL_MARKUP.startswith(held.lstrip()[:len(TOOL_MARKUP)]):
                        yield {"type": "content", "text": held}  # it wasn't markup after all
                yield ev
        if "".join(content).lstrip().startswith(TOOL_MARKUP) and not calls:
            yield {"type": "content", "text": "I couldn't finish checking this. Ask again, or tell me where to look."}
        if not calls:
            # Edited a Python file? SmarkV runs it itself: still failing -> the real error goes back and the brain
            # keeps fixing (measured: it stopped after 4 of 6 fixes and said "the code now passes").
            if edited:
                failing = [(name, err) for name, ok, err in _check_edited(edited, originals) if not ok]
                if failing and rnd < rounds and continues < MAX_FIX_CONTINUES:
                    continues += 1
                    names = ", ".join(n for n, _ in failing)
                    yield {"type": "status", "text": f"SmarkV ran {names} after the changes: it still fails. "
                                                     "Continuing to fix it."}
                    yield {"type": "content", "text": "\n\n"}
                    msgs.append({"role": "assistant", "content": "".join(content)})
                    msgs.append({"role": "user", "content": "(SmarkV ran the file after your changes and it still "
                                 "fails:\n" + "\n".join(f"{n}: {e}" for n, e in failing) + "\nDon't stop yet: find "
                                 "the cause, fix it in the file with edit_file, and run it again.)"})
                    continue
                for name, ok, err in _check_edited(edited, originals):
                    yield {"type": "content", "text": f"\n\n**Checked by SmarkV:** ran {name} after the changes: "
                                                      + (f"it runs without errors ✓ ({err})" if ok and err else
                                                         "it runs without errors ✓" if ok else
                                                         f"still not right: {err.split(chr(10))[0]}")}
            break
        ids = [c["id"] or f"call_{rnd}_{i}" for i, c in enumerate(calls)]
        msgs.append({"role": "assistant", "content": "".join(content), "tool_calls": [
            {"id": i, "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
            for i, c in zip(ids, calls)]})
        pictures = []
        for call_id, c in zip(ids, calls):
            if c["name"] in ("edit_file", "write_file"):
                try:
                    p0 = str(json.loads(c["arguments"] or "{}").get("path", ""))
                except ValueError:
                    p0 = ""
                if p0.lower().endswith(".py") and p0 not in originals:
                    originals[p0] = file_tools.read_python(p0).get("text", "")
            key = loops.ActionGuard.key(c["name"], c["arguments"], _call_state(c))
            earlier = actions.before(key)
            if earlier is not None:
                # The same call with nothing changed gives the same result: don't run it again.
                r = {"output": earlier + "\n\n[Note from SmarkV: you already made exactly this call and nothing has "
                                       "changed, so this is the same result. Do something different, or answer with "
                                       "what you have.]", "code": "", "ok": False,
                     "label": "Same as before: not repeated"}
            else:
                r = _run_tool(c, images_ok)
                note = actions.after(key, r["output"], r.get("ok", False))
                if note:
                    r = {**r, "output": r["output"] + note}
            if c["name"] in ("edit_file", "write_file") and r.get("ok"):
                try:
                    path = str(json.loads(c["arguments"] or "{}").get("path", ""))
                except ValueError:
                    path = ""
                if path.lower().endswith(".py"):
                    edited.add(path)
            nudge = _stuck_note(c, r, runs)
            if nudge:
                stuck = True
                r = {**r, "output": r["output"] + nudge}
            yield {"type": "tool", "name": c["name"], "code": r["code"], "output": r["output"][:4000], "ok": r["ok"],
                   "label": r.get("label", "")}
            msgs.append({"role": "tool", "tool_call_id": call_id, "content": r["output"]})
            if r.get("image"):
                pictures.append(r["image"])
                yield {"type": "opened_image", "name": r["image"]["name"], "url": r["image"]["url"]}
        if pictures:  # tool results carry text only: the pictures follow as a message the model can see
            msgs.append({"role": "user", "content": [
                {"type": "text", "text": "Here " + ("is the picture" if len(pictures) == 1 else "are the pictures")
                 + " you opened: " + ", ".join(p["name"] for p in pictures)},
                *({"type": "image_url", "image_url": {"url": p["url"]}} for p in pictures)]})
    st = _stats({**last_timings, "predicted_n": timings_n or count}, time.monotonic() - t0, count)
    st["tokens_per_sec"] = round(last_timings.get("predicted_per_second", st["tokens_per_sec"]), 1)
    yield st


EDIT_TOOLS = {"open_file", "edit_file", "write_file"}


def _loop_status(ev: dict) -> dict:
    if ev.get("final"):
        return {"type": "status", "text": f"Stopped: {ev['reason']}."}
    return {"type": "status", "text": f"SmarkV stopped it: {ev['reason']}. Asking for its best answer now."}


def _call_state(call: dict) -> str:
    """What a repeated call depends on: the file it reads or runs (changed since? then it's not a repeat)."""
    import os

    try:
        args = json.loads(call["arguments"] or "{}")
    except ValueError:
        return ""
    target = args.get("path") or args.get("folder") or ""
    if not target or call["name"] in ("edit_file", "write_file"):
        return str(time.monotonic()) if call["name"] in ("edit_file", "write_file") else ""
    try:
        st = os.stat(file_tools.from_windows(str(target)))
        return f"{st.st_mtime_ns}:{st.st_size}"
    except OSError:
        return ""
HISTORY_BUDGET = 36000  # characters of conversation (~11k tokens) before old tool results are shortened
KEEP_FULL = 3           # the newest tool results always stay whole


def _compact(msgs: list[dict], budget: int = HISTORY_BUDGET) -> list[dict]:
    """Shorten old tool results when the conversation gets long. Measured: fixing a file took ~25 rounds, each with a
    whole-file read or a test run, and the request outgrew the brain's 16k-token context (HTTP 400)."""
    def size(m):
        c = m.get("content")
        n = len(c) if isinstance(c, str) else sum(len(str(p.get("text", ""))) for p in c or [] if isinstance(p, dict))
        return n + sum(len(t["function"]["arguments"]) for t in m.get("tool_calls") or [])
    total = sum(size(m) for m in msgs)
    if total <= budget:
        return msgs
    tool_idx = [i for i, m in enumerate(msgs) if m["role"] == "tool"]
    out = list(msgs)
    for i in tool_idx[:-KEEP_FULL]:
        c = out[i]["content"]
        if isinstance(c, str) and len(c) > 400:
            total -= len(c) - 300
            out[i] = {**out[i], "content": c[:300] + "\n[... older result shortened to save room: run or open it "
                                                     "again if you need it]"}
        if total <= budget:
            break
    return out
MAX_FIX_CONTINUES = 3  # times SmarkV sends "it still fails" back before letting the answer end


def _code_facts(text: str) -> tuple[int, list[str], str]:
    """(number of assert checks, names defined twice at the top level, the `if __name__ == "__main__"` block)."""
    import ast

    try:
        tree = ast.parse(text)
    except SyntaxError:
        return -1, [], ""
    asserts = sum(isinstance(n, ast.Assert) for n in ast.walk(tree))
    seen, twice = set(), []
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if n.name in seen and n.name not in twice:
                twice.append(n.name)
            seen.add(n.name)
    main = ""
    for n in tree.body:
        if isinstance(n, ast.If) and "__main__" in ast.unparse(n.test):
            main = ast.get_source_segment(text, n) or ""
    return asserts, twice, main


def _check_edited(paths: set[str], originals: dict[str, str]) -> list[tuple[str, bool, str]]:
    """Run each edited Python file in the sandbox and look for broken edits: (name, ok, what's wrong).
    Measured: the brain once pasted a second copy of the whole module into the file and replaced the tests with
    comments and `pass`, so it "ran without errors" with nothing tested."""
    out = []
    for path in sorted(paths):
        f = file_tools.read_python(path)
        if not f["ok"]:
            continue
        asserts, twice, _ = _code_facts(f["text"])
        before, _, main_before = _code_facts(originals.get(path, ""))
        problems = []
        if before > 0 and asserts < before:
            problems.append(f"the tests were changed: {before - asserts} of its {before} assert checks are gone. "
                            "Don't change the tests: put this original test block back exactly, then fix the "
                            f"code instead:\n```python\n{main_before}\n```" if main_before else
                            f"the tests were changed: {before - asserts} of its {before} assert checks are gone")
        if twice:
            problems.append("these are now defined twice (a second copy was pasted in): " + ", ".join(twice)
                            + ". Remove the old copy so each is defined once.")
        r = run_python(f["text"])
        if not r.ok:
            problems.insert(0, ((r.stderr or r.stdout or "").strip().splitlines() or ["it failed"])[-1][:300])
        note = "; ".join(problems) if problems else (f"its {asserts} assert checks pass" if asserts > 0 else "")
        out.append((f["name"], not problems, note))
    return out


def _stuck_note(call: dict, result: dict, runs: dict) -> str:
    """Running a user's file again while it hasn't changed gives the same failure: say so, and say what to do.
    Measured: asked to fix a file, the brain ran it 14 times in a row and never called edit_file."""
    if call["name"] != "run_python" or result.get("ok"):
        return ""
    try:
        path = json.loads(call["arguments"] or "{}").get("path")
    except ValueError:
        return ""
    if not path:
        return ""
    f = file_tools.read_python(str(path))
    key = f.get("text")  # not the output: it names a fresh temporary folder every run
    same = runs.get(path) == key
    runs[path] = key
    if not same:
        return ""
    return ("\n\n[Note from SmarkV: the file has not changed since your last run, so it fails the same way. Running it "
            "again won't help, and code you pass to run_python runs after the file, so it can't fix it. Now fix the "
            "causes you found in the file with edit_file (old text copied exactly from the file; one call per change, "
            "several calls are fine). Running Python comes back after you've changed the file.]")


def _run_tool(call: dict, images_ok: bool = False) -> dict:
    """Run one tool call. Returns {"output", "code", "ok", "label"} and, for a picture, "image"."""
    try:
        args = json.loads(call["arguments"] or "{}")
    except ValueError:
        return {"output": f"The arguments for {call['name']} were not valid JSON.", "code": "", "ok": False}
    if mcp.is_mcp_tool(call["name"]):
        text, ok = mcp.manager().call(call["name"], args if isinstance(args, dict) else {})
        server_tool = call["name"][len(mcp.PREFIX):].replace("__", ": ", 1)
        return {"output": text, "code": json.dumps(args, ensure_ascii=False)[:2000], "ok": ok,
                "label": f"Used {server_tool}" + ("" if ok else " (failed)")}
    if call["name"] == "write_file":
        r = file_tools.write_file(str(args.get("path", "")), str(args.get("content", "")), bool(args.get("overwrite")))
        return {"output": r["text"], "code": str(args.get("content", ""))[:4000], "ok": r["ok"],
                "label": (f"Saved {Path(r['path']).name}" if r["ok"] else "Couldn't save a file")}
    if call["name"] == "edit_file":
        r = file_tools.edit_file(str(args.get("path", "")), str(args.get("old", "")), str(args.get("new", "")))
        return {"output": r["text"], "code": str(args.get("new", ""))[:4000], "ok": r["ok"],
                "label": (f"Changed {Path(r['path']).name}" if r["ok"] else "Couldn't change a file")}
    if call["name"] == "run_python":
        code = str(args.get("code", "") or "")
        if args.get("path"):  # one of the user's files, run as the main program (tests and all)
            f = file_tools.read_python(str(args["path"]))
            if not f["ok"]:
                return {"output": f["text"], "code": code, "ok": False, "label": "Couldn't run that file"}
            r = run_python(f["text"] + ("\n\n" + code if code.strip() else ""))
            return {"output": r.for_model(), "code": code or f"# ran {f['name']}", "ok": r.ok,
                    "label": f"Ran {f['name']}" + ("" if r.ok else ": it failed")}
        if not code.strip():
            return {"output": "No code given.", "code": "", "ok": False}
        r = run_python(code)
        return {"output": r.for_model(), "code": code, "ok": r.ok, "label": "Checked by running Python"}
    if call["name"] == "find_files":
        name, kind, folder = str(args.get("name", "")), str(args.get("kind", "any")), str(args.get("folder", ""))
        found = file_tools.find(name, kind if kind in ("any", "document", "image") else "any", folder)
        what = " ".join(x for x in (name, folder) if x) or (kind if kind != "any" else "the newest files")
        if not found:
            return {"output": "No matching files. Try other words, fewer words, or another folder.", "code": "",
                    "ok": False, "label": f"Searched your files for \"{what}\": nothing found"}
        lines = "\n".join(f"{f['path']}  ({f['modified']}, {f['size_kb']} KB)" for f in found)
        return {"output": f"Found (newest first):\n{lines}", "code": "", "ok": True,
                "label": f"Searched your files for \"{what}\": {len(found)} found"}
    if call["name"] == "list_folder":
        r = file_tools.list_folder(str(args.get("folder", "")))
        if "error" in r:
            return {"output": r["error"], "code": "", "ok": False, "label": "Couldn't find that folder"}
        lines = "\n".join(f"{i['name']}  ({i['modified']}" + (f", {i['size_kb']} KB)" if "size_kb" in i else ")")
                          for i in r["items"])
        more = f"\n... and {r['more']} more (older)" if r["more"] else ""
        others = ("\nOther folders with this name: " + ", ".join(r["others"])) if r["others"] else ""
        name = r["folder"].rstrip("/").split("/")[-1]
        return {"output": f"Folder {r['folder']} ({len(r['items']) + r['more']} items, folders first, newest first):\n"
                          f"{lines or '(empty)'}{more}{others}", "code": "", "ok": True,
                "label": f"Looked inside {name}: {len(r['items']) + r['more']} "
                         f"{'item' if len(r['items']) + r['more'] == 1 else 'items'}"}
    if call["name"] == "open_file":
        r = file_tools.open_path(str(args.get("path", "")))
        if r["kind"] == "error":
            return {"output": r["text"], "code": "", "ok": False, "label": "Couldn't open a file"}
        if r["kind"] == "image":
            if not images_ok:
                return {"output": "This model can't look at pictures.", "code": "", "ok": False,
                        "label": f"Can't look at {r['name']}"}
            return {"output": f"Opened the picture {r['name']}; it is shown to you next.", "code": "", "ok": True,
                    "label": f"Opened {r['name']}", "image": r}
        return {"output": r["text"], "code": "", "ok": True, "label": f"Read {r['name']}"}
    return {"output": f"Unknown tool {call['name']!r}.", "code": "", "ok": False}


def _attempt(server, msgs, level, seed: int, cancel: threading.Event, progress: list, i: int) -> dict:
    """One Max attempt, streamed so it can be stopped between tokens (e.g. the user left)."""
    reasoning, content, timings = [], [], {}
    for ev in loops.guarded(server, msgs, thinking=True, max_tokens=level.max_tokens,
                            temperature=level.temperature, seed=seed):
        if cancel.is_set():
            break  # leaving the loop closes the stream: the engine stops this attempt
        if ev["type"] == "timings":
            timings = ev
        elif ev["type"] in ("thinking", "content"):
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
