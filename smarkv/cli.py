"""SmarkV command line.

  smarkv setup                 first-run wizard
  smarkv start                 open the chat app in your browser
  smarkv ask "question"        quick answer in the terminal
  smarkv bench                 find the fastest settings for this computer
  smarkv engine install        install the llama.cpp engine
  smarkv doctor                what can this computer do?
  smarkv models list           models, installed or not, and whether they fit
  smarkv models download ID    download + verify a model
  smarkv models verify ID      re-check a downloaded model
  smarkv models remove ID      delete a model from disk
  smarkv config show / set     view or change settings
"""

from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
from rich.progress import (BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn,
                           TransferSpeedColumn)
from rich.table import Table

from smarkv import __version__, budget, config, hardware, paths
from smarkv.models import catalog, store

app = typer.Typer(help="SmarkV: teach your AI, let it teach you.", no_args_is_help=True)
models_app = typer.Typer(help="Manage model files.", no_args_is_help=True)
config_app = typer.Typer(help="View or change settings.", no_args_is_help=True)
app.add_typer(models_app, name="models")
engine_app = typer.Typer(help="The AI engine (llama.cpp).", no_args_is_help=True)
app.add_typer(config_app, name="config")
app.add_typer(engine_app, name="engine")
train_app = typer.Typer(help="Train your personal model on your files (QLoRA fine-tuning).", no_args_is_help=True)
app.add_typer(train_app, name="train")
learn_app = typer.Typer(help="Learn your files: flashcards, quizzes, summaries, progress.", no_args_is_help=True)
app.add_typer(learn_app, name="learn")
kb_app = typer.Typer(help="Your files: the knowledge base the AI searches before answering.", no_args_is_help=True)
app.add_typer(kb_app, name="kb")

console = Console()

VERDICT_STYLE = {"fast": "[green]fast[/]", "ok": "[yellow]ok[/]", "slow": "[red]slow[/]",
                 "ssd": "[yellow]from SSD[/]", "no": "[red]won't fit[/]"}


def _hash_progress(model: catalog.ModelEntry) -> Progress:
    return Progress(
        TextColumn("{task.description}"), BarColumn(), DownloadColumn(), TimeRemainingColumn(),
        console=console, transient=True,
    )


@app.command()
def version() -> None:
    """Show the SmarkV version."""
    console.print(f"SmarkV {__version__}")


@app.command()
def doctor() -> None:
    """Check this computer and show what SmarkV can do on it."""
    cfg = config.load()
    hw = hardware.detect(cfg.models_path)
    prof, desc = hardware.profile(hw)

    t = Table(title="Your computer", show_header=False, title_justify="left")
    t.add_column(style="bold")
    t.add_column()
    t.add_row("CPU", f"{hw.cpu_name} ({hw.cpu_physical_cores} cores / {hw.cpu_threads} threads)")
    t.add_row("RAM", f"{hw.ram_total_gb:.1f}GB total, {hw.ram_available_gb:.1f}GB free")
    if hw.gpus:
        for g in hw.gpus:
            cc = f", compute {g.compute_capability}" if g.compute_capability else ""
            t.add_row("GPU", f"{g.name}: {g.vram_total_mb / 1024:.1f}GB VRAM ({g.vram_free_mb / 1024:.1f}GB free){cc}")
    else:
        t.add_row("GPU", "[yellow]no NVIDIA GPU found, CPU-only mode[/]")
    t.add_row("Disk", f"{hw.disk_free_gb:.0f}GB free at {cfg.models_path}")
    if hw.is_wsl:
        t.add_row("System", "Linux on Windows (WSL)")
    console.print(t)

    limit = budget.ram_limit(cfg, hw)
    threads = cfg.cpu_threads or hardware.default_threads(hw)
    console.print(f"\n[bold]Profile:[/] [cyan]{prof}[/]: {desc}")
    console.print(f"[bold]RAM limit:[/] {limit:.1f}GB   [bold]CPU threads for AI:[/] {threads}")

    needed = sum(m.total_bytes for m in catalog.for_profile(prof)) / catalog.GB
    if hw.disk_free_gb < needed * 1.1:
        console.print(f"[red]Warning:[/] starter models need ~{needed:.0f}GB, only {hw.disk_free_gb:.0f}GB free.")
    if hw.is_wsl and hw.ram_total_gb < 15:
        console.print("[yellow]Tip:[/] WSL only gets part of your RAM by default. "
                      "Raise it in %UserProfile%\\.wslconfig (memory=...).")


@models_app.command("list")
def models_list() -> None:
    """List models, whether they're installed, and whether they fit this computer."""
    cfg = config.load()
    hw = hardware.detect(cfg.models_path)
    t = Table(title="Models")
    for col in ("ID", "Role", "Size", "License", "Installed", "Fit", "Why"):
        t.add_column(col)
    for m in catalog.load_catalog():
        fit = budget.plan_fit(m, hw, cfg)
        installed = "[green]yes[/]" if store.is_installed(cfg.models_path, m) else "no"
        t.add_row(m.id, m.role, f"{m.size_gb:.1f}GB", m.license, installed, VERDICT_STYLE[fit.verdict], fit.reason)
    console.print(t)
    used = store.disk_used_bytes(cfg.models_path) / catalog.GB
    console.print(f"Models folder: {cfg.models_path} ({used:.1f}GB used)")


def _download_one(cfg: config.Config, m: catalog.ModelEntry, yes: bool) -> bool:
    if store.is_installed(cfg.models_path, m):
        console.print(f"[green]✓[/] {m.id} is already installed.")
        return True
    console.print(f"\n[bold]{m.title}[/]\n  {m.repo}/{m.file}\n  Size: {m.size_gb:.1f}GB   License: [cyan]{m.license}[/]")
    if not yes and not typer.confirm("Accept the license and download?", default=True):
        console.print("Skipped.")
        return False
    try:
        with Progress(TextColumn(f"{m.id}"), BarColumn(), DownloadColumn(), TransferSpeedColumn(),
                      TimeRemainingColumn(), console=console, transient=True) as p:
            task = p.add_task("", total=m.total_bytes)
            store.download(cfg.models_path, m, progress=lambda n: p.update(task, advance=n))
    except (store.VerifyError, OSError) as e:
        console.print(f"[red]✗ {m.id}: {e}[/]")
        return False
    except Exception as e:  # unexpected network errors
        console.print(f"[red]✗ {m.id}: download failed: {e}[/]")
        return False
    console.print(f"[green]✓[/] {m.id} downloaded and verified.")
    return True


@models_app.command("download")
def models_download(
    model_id: str = typer.Argument(..., help="Model ID (see `smarkv models list`)"),
    yes: bool = typer.Option(False, "--yes", "-y", help="Accept the license without asking"),
) -> None:
    """Download a model and check it is complete and untampered."""
    try:
        m = catalog.get(model_id)
    except KeyError as e:
        console.print(f"[red]{e.args[0]}[/]")
        raise typer.Exit(1)
    if not _download_one(config.load(), m, yes):
        raise typer.Exit(1)


@models_app.command("verify")
def models_verify(model_id: str) -> None:
    """Re-check a downloaded model's size and SHA-256."""
    cfg = config.load()
    try:
        m = catalog.get(model_id)
    except KeyError as e:
        console.print(f"[red]{e.args[0]}[/]")
        raise typer.Exit(1)
    try:
        with _hash_progress(m) as p:
            task = p.add_task("Verifying", total=m.total_bytes)
            store.verify(cfg.models_path, m, progress=lambda n: p.update(task, advance=n))
    except store.VerifyError as e:
        console.print(f"[red]✗ {m.id}: {e}[/]")
        raise typer.Exit(1)
    console.print(f"[green]✓[/] {m.id} is OK.")


@models_app.command("remove")
def models_remove(model_id: str, yes: bool = typer.Option(False, "--yes", "-y")) -> None:
    """Delete a model from disk."""
    cfg = config.load()
    try:
        m = catalog.get(model_id)
    except KeyError as e:
        console.print(f"[red]{e.args[0]}[/]")
        raise typer.Exit(1)
    if not store.model_dir(cfg.models_path, m).exists():
        console.print(f"{m.id} is not on disk.")
        return
    if not yes and not typer.confirm(f"Delete {m.id} ({m.size_gb:.1f}GB)?", default=False):
        return
    store.remove(cfg.models_path, m)
    console.print(f"Removed {m.id}.")


@config_app.command("show")
def config_show() -> None:
    """Show all settings (0 / empty = automatic)."""
    cfg = config.load()
    hw = hardware.detect(cfg.models_path)
    t = Table(show_header=True)
    t.add_column("Setting")
    t.add_column("Value")
    t.add_column("In use")
    t.add_row("ram_limit_gb", str(cfg.ram_limit_gb), f"{budget.ram_limit(cfg, hw):.1f}GB")
    t.add_row("vram_reserve_mb", str(cfg.vram_reserve_mb), f"{cfg.vram_reserve_mb}MB")
    t.add_row("models_dir", cfg.models_dir or "", str(cfg.models_path))
    t.add_row("cpu_threads", str(cfg.cpu_threads), str(cfg.cpu_threads or hardware.default_threads(hw)))
    t.add_row("idle_unload_minutes", str(cfg.idle_unload_minutes),
              f"{cfg.idle_unload_minutes} min" if cfg.idle_unload_minutes else "never")
    t.add_row("port", str(cfg.port), f"http://127.0.0.1:{cfg.port}")
    console.print(t)
    console.print(f"Config file: {paths.config_file()}")


@config_app.command("set")
def config_set(key: str, value: str) -> None:
    """Change a setting, e.g. `smarkv config set ram_limit_gb 12`."""
    try:
        cfg = config.set_value(config.load(), key, value)
    except (KeyError, ValueError) as e:
        console.print(f"[red]{e.args[0]}[/]")
        raise typer.Exit(1)
    path = config.save(cfg)
    console.print(f"[green]✓[/] {key} = {value}  ({path})")


@app.command()
def setup(yes: bool = typer.Option(False, "--yes", "-y", help="Download everything without asking")) -> None:
    """First-run wizard: check the computer and download the right starter models."""
    console.rule("[bold]SmarkV setup")
    doctor()
    cfg = config.load()
    hw = hardware.detect(cfg.models_path)
    prof, _ = hardware.profile(hw)
    picks = [m for m in catalog.for_profile(prof) if budget.plan_fit(m, hw, cfg).verdict != "no"]
    total = sum(m.total_bytes for m in picks if not store.is_installed(cfg.models_path, m)) / catalog.GB

    if not _engine_install(hw, yes):
        raise typer.Exit(1)

    console.print(f"\n[bold]Starter models for '{prof}':[/] " + ", ".join(m.id for m in picks))
    if total == 0:
        console.print("[green]✓ All starter models are installed. You're ready.[/]")
        return
    if not yes and not typer.confirm(f"Download {total:.1f}GB now?", default=True):
        console.print("OK. Run `smarkv setup` again any time.")
        return
    ok = all([_download_one(cfg, m, yes=True) for m in picks])
    console.rule("[green]Done" if ok else "[red]Some downloads failed, run `smarkv setup` again to retry")
    if not ok:
        raise typer.Exit(1)
    console.print("Next: [bold]smarkv bench[/] (finds the fastest settings, ~5 min), then [bold]smarkv start[/]")


# --- engine / chat -------------------------------------------------------------------

def _engine_install(hw: hardware.Hardware, yes: bool) -> bool:
    from smarkv.engine import runtime

    build = "cuda" if hw.best_gpu else "cpu"
    if runtime.find_server(build):
        console.print(f"[green]✓[/] Engine installed (llama.cpp {runtime.LLAMA_CPP_VERSION}, {build}).")
        return True
    size = runtime.total_download_size(build) / catalog.GB
    console.print(f"\n[bold]AI engine:[/] llama.cpp {runtime.LLAMA_CPP_VERSION} ({build} build, {size:.1f}GB, MIT license)")
    if not yes and not typer.confirm("Download it?", default=True):
        return False
    try:
        with Progress(TextColumn("Engine"), BarColumn(), DownloadColumn(), TransferSpeedColumn(), TimeRemainingColumn(),
                      console=console, transient=True) as p:
            task = p.add_task("", total=runtime.total_download_size(build))
            runtime.install(build, progress=lambda n: p.update(task, advance=n))
    except Exception as e:
        console.print(f"[red]✗ Engine install failed: {e}[/]")
        return False
    console.print("[green]✓[/] Engine installed and verified.")
    return True


@engine_app.command("install")
def engine_install(yes: bool = typer.Option(False, "--yes", "-y")) -> None:
    """Download the prebuilt llama.cpp engine (GPU build if you have an NVIDIA GPU)."""
    if not _engine_install(hardware.detect(), yes):
        raise typer.Exit(1)


@app.command()
def bench(model_id: str = typer.Argument(None, help="Model to test (default: the brain)")) -> None:
    """Try different ways to run the model on this computer and keep the fastest (~5 min)."""
    from smarkv.engine import bench as bench_mod

    try:
        bench_mod.run(model_id, log=console.print)
    except (RuntimeError, KeyError) as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1)


@app.command()
def ask(
    question: str,
    level: str = typer.Option("auto", "--level", "-l", help="auto, instant, normal, deep or max"),
    show_thinking: bool = typer.Option(False, "--think", help="Print the model's thinking too"),
    no_files: bool = typer.Option(False, "--no-files", help="Don't search your files"),
    personal: bool = typer.Option(False, "--personal", "-p", help="Answer with your trained personal model"),
    image: list[Path] = typer.Option(None, "--image", "-i", help="An image to ask about (PNG/JPEG/WebP/GIF)"),
) -> None:
    """Ask one question in the terminal."""
    from smarkv.engine import chat as chat_engine
    from smarkv.engine.effort import LEVELS
    from smarkv.engine.governor import Governor
    from smarkv.kb.store import KnowledgeBase

    if level != "auto" and level not in LEVELS:
        console.print(f"[red]Unknown level '{level}'[/]")
        raise typer.Exit(1)
    gov = Governor(idle_unload_s=0)
    kb = None if no_files else KnowledgeBase()
    failed = False
    try:
        content: str | list = question
        if image:
            import base64
            import mimetypes
            content = [{"type": "text", "text": question}]
            for img in image:
                mime = mimetypes.guess_type(img.name)[0] or "image/png"
                content.append({"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64,{base64.b64encode(img.read_bytes()).decode()}"}})
        for ev in chat_engine.run(gov, [{"role": "user", "content": content}], level, kb=kb, personal=personal):
            k = ev["type"]
            if k == "decision":
                dom = f" · {ev['domain']}" if ev.get("domain") not in (None, "general") else ""
                console.print(f"[dim]{LEVELS[ev['level']].icon} {ev['level']}{dom} ({', '.join(ev['reasons'])})[/]")
            elif k == "status" and ev.get("transient"):
                console.print(f"[dim]{ev['text']}[/]", end="\r")  # progress: overwrite in place
            elif k == "status":
                console.print(f"[dim]{ev['text']}[/]")
            elif k == "thinking" and show_thinking:
                console.print(ev["text"], end="", style="dim", markup=False, highlight=False)
            elif k == "content":
                console.print(ev["text"], end="", markup=False, highlight=False)
            elif k == "stats":
                extra = f", speculation hit {ev['draft_accept']:.0%}" if "draft_accept" in ev else ""
                console.print(f"\n[dim]{ev['tokens_per_sec']} tok/s, {ev['tokens']} tokens, {ev['seconds']}s{extra}[/]")
            elif k == "tool":
                console.print(f"[dim]🧪 ran Python ({'ok' if ev['ok'] else 'failed'}):[/]")
                console.print(ev["code"], style="dim cyan", markup=False, highlight=False)
                console.print("[dim]→ " + ev["output"][:600].replace("[", "\\[") + "[/]")
            elif k == "escalate":
                console.print(f"\n[yellow]{ev['text']}[/]")
            elif k == "sources":
                console.print("[dim]From your files: " + ", ".join(
                    f"[{s['n']}] {s['file']}" for s in ev["items"]) + "[/]", highlight=False)
            elif k == "error":
                console.print(f"[red]{ev['text']}[/]")
                failed = True
    finally:
        gov.shutdown()
        if kb:
            kb.close()
    if failed:
        raise typer.Exit(1)


# --- training ------------------------------------------------------------------------

@train_app.command("setup")
def train_setup(yes: bool = typer.Option(False, "--yes", "-y")) -> None:
    """Install the trainer: PyTorch (~4GB with CUDA), a 4-bit base model (2.7GB), the converter."""
    from smarkv.train import env

    st = env.status()
    if st.ready:
        console.print("[green]✓ The trainer is installed.[/]")
        return
    hw = hardware.detect()
    if not hw.best_gpu:
        console.print("[red]Training needs an NVIDIA GPU. This computer doesn't have one SmarkV can use.[/]")
        raise typer.Exit(1)
    if not yes and not typer.confirm(
            f"Download and install the trainer (~{4 + env.download_bytes() / catalog.GB:.0f}GB)?", default=True):
        raise typer.Exit(0)
    try:
        env.setup_venv(log=lambda m: console.print(f"[dim]{m}[/]"))
        console.print("[green]✓[/] Training libraries")
        with _bytes_progress("Base model + converter", env.download_bytes()) as (prog, task):
            env.setup_base(lambda n: prog.advance(task, n))
            env.setup_converter(lambda n: prog.advance(task, n))
    except (env.TrainerError, Exception) as e:
        console.print(f"[red]✗ {e}[/]")
        raise typer.Exit(1) from None
    console.print("[green]✓ The trainer is ready.[/] Next: [bold]smarkv train run[/]")


def _bytes_progress(label: str, total: int):
    from contextlib import contextmanager

    @contextmanager
    def ctx():
        with Progress(TextColumn(label), BarColumn(), DownloadColumn(), TimeRemainingColumn(),
                      console=console) as prog:
            yield prog, prog.add_task(label, total=total)
    return ctx()


def _train_events(events) -> dict:
    """Print training progress; returns the final 'trained' event."""
    last: dict = {}
    for ev in events:
        e = ev.get("event")
        if e == "status":
            console.print(f"[dim]{ev['text']}[/]")
        elif e == "data":
            console.print(f"[dim]Writing examples: passage {ev['done']}/{ev['total']}, "
                          f"{ev['examples']} examples, {ev['seconds']:.0f}s[/]", end="\r")
        elif e == "data_done":
            console.print(f"\n[green]✓[/] {ev['examples']} training examples ({ev['file']})")
        elif e == "loaded":
            console.print(f"[dim]Model loaded on the GPU ({ev['vram_gb']}GB): {ev['train']} examples to learn, "
                          f"{ev['eval']} kept aside to check the result[/]")
        elif e == "eval" and ev["when"] == "before":
            console.print(f"[dim]Before training: error {ev['loss']:.3f} on the held-out examples[/]")
        elif e == "step":
            console.print(f"[dim]Training step {ev['step']}/{ev['steps']}, loss {ev['loss']:.3f}, "
                          f"{ev['seconds']:.0f}s[/]", end="\r")
        elif e == "eval" and ev["when"] == "after":
            console.print(f"\n[dim]After training: error {ev['loss']:.3f}[/]")
        elif e == "trained":
            last = ev
    return last


@train_app.command("data")
def train_data_cmd(
    out: Path = typer.Option(Path("smarkv-training-data.jsonl"), "--out", "-o", help="Where to write the examples"),
    passages: int = typer.Option(40, help="How many passages of your files to use"),
) -> None:
    """Only write the training examples, so you can read/edit them before `train run --data`."""
    from smarkv.engine import effort
    from smarkv.engine.governor import Governor
    from smarkv.kb.store import KnowledgeBase
    from smarkv.train import data as train_data

    gov, kb = Governor(idle_unload_s=0), KnowledgeBase()
    try:
        picked = train_data.pick_passages(kb, None, passages)
        if not picked:
            console.print("[red]No files to learn from. Add some with `smarkv kb add`.[/]")
            raise typer.Exit(1)
        model, _ = gov.model_for(effort.LEVELS["normal"])
        server = gov.ensure(model)
        _train_events(train_data.generate(server, picked, out))
    finally:
        gov.shutdown()
        kb.close()
    console.print(f"Review or edit [bold]{out}[/], then run [bold]smarkv train run --data {out}[/]")


@train_app.command("run")
def train_run(
    data: Path = typer.Option(None, "--data", help="Your own examples (JSONL) instead of generating them"),
    passages: int = typer.Option(40, help="How many passages of your files to use"),
    epochs: float = typer.Option(3.0, help="Passes over the examples"),
) -> None:
    """Train your personal model on your files (the "Train" button)."""
    from smarkv.engine.governor import Governor
    from smarkv.kb.store import KnowledgeBase
    from smarkv.train import env, personal

    if data and not data.is_file():
        console.print(f"[red]{data}: not found[/]")
        raise typer.Exit(1)
    gov, kb = Governor(idle_unload_s=0), KnowledgeBase()
    try:
        a = _train_events(personal.run(gov, kb, data_file=data, max_passages=passages, epochs=epochs))
    except (env.TrainerError, ValueError) as e:
        console.print(f"\n[red]✗ {e}[/]")
        raise typer.Exit(1) from None
    finally:
        gov.shutdown()
        kb.close()
    better = ""
    if a.get("eval_before") and a.get("eval_after"):
        better = f" (error on unseen examples {a['eval_before']:.3f} → {a['eval_after']:.3f})"
    console.print(f"[green]✓ Trained {a['name']}{better}. It's now your active personal model.[/]")
    console.print('Try it: [bold]smarkv ask --personal "..."[/]')


@train_app.command("list")
def train_list() -> None:
    """Your trained personal models."""
    import datetime

    from smarkv.train import personal

    items, act = personal.list_adapters(), personal.active()
    if not items:
        console.print("No personal models yet. Train one with [bold]smarkv train run[/].")
        return
    t = Table(title="Personal models")
    for col in ("Name", "Active", "Examples", "Error before → after", "Created"):
        t.add_column(col)
    for a in items:
        ev = f"{a.eval_before:.3f} → {a.eval_after:.3f}" if a.eval_before and a.eval_after else "-"
        t.add_row(a.name, "✓" if act and act.name == a.name else "", str(a.examples), ev,
                  datetime.datetime.fromtimestamp(a.created).strftime("%Y-%m-%d %H:%M"))
    console.print(t)


@train_app.command("use")
def train_use(name: str = typer.Argument(..., help="A name from `smarkv train list`, or 'off'")) -> None:
    """Choose which personal model answers (or 'off')."""
    from smarkv.train import personal

    try:
        personal.activate(None if name == "off" else name)
    except KeyError:
        console.print(f"[red]No personal model named {name}[/]")
        raise typer.Exit(1) from None
    console.print(f"[green]✓[/] Personal model: {name}")


@train_app.command("remove")
def train_remove(name: str) -> None:
    """Delete a personal model."""
    from smarkv.train import personal

    if not personal.remove(name):
        console.print(f"[red]No personal model named {name}[/]")
        raise typer.Exit(1)
    console.print(f"[green]✓[/] Removed {name}.")


# --- images --------------------------------------------------------------------------

@app.command()
def image(
    prompt: str = typer.Argument(..., help="What to draw (any language)"),
    out: Path = typer.Option(None, "--out", "-o", help="Also save a copy here"),
    width: int = typer.Option(1024, "--width", "-W"),
    height: int = typer.Option(1024, "--height", "-H"),
    seed: int = typer.Option(None, help="Same seed + same prompt = same picture"),
) -> None:
    """Make an image from a description (saved in ~/.smarkv/images)."""
    import shutil as sh

    from smarkv.engine import chat as chat_engine
    from smarkv.engine.governor import Governor
    from smarkv.media import images as img

    gov = Governor(idle_unload_s=0)
    try:
        text = prompt
        if any(ord(c) > 127 for c in prompt):  # translate through the chat flow
            pic_ev = None
            for ev in chat_engine.run(gov, [{"role": "user", "content": f"draw {prompt}"}]):
                if ev["type"] == "status":
                    console.print(f"[dim]{ev['text']}[/]")
                elif ev["type"] == "image":
                    pic_ev = ev
                elif ev["type"] == "error":
                    console.print(f"[red]{ev['text']}[/]")
                    raise typer.Exit(1)
            path, info = img.gallery_dir() / pic_ev["name"], pic_ev
        else:
            console.print("[dim]Drawing...[/]")
            pic = img.generate(gov, text, width=width, height=height, seed=seed)
            path, info = img.gallery_dir() / pic.name, {"seed": pic.seed, "seconds": pic.seconds}
    except img.ImageError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    finally:
        gov.shutdown()
    if out:
        sh.copyfile(path, out)
    console.print(f"[green]✓[/] {out or path}  [dim](seed {info['seed']}, {info['seconds']:.1f}s)[/]")


@app.command("video")
def video_cmd(
    prompt: str = typer.Argument(..., help="What should happen in the clip (English works best)"),
    seconds: float = typer.Option(2.0, help="Clip length, 1-5 seconds"),
    steps: int = typer.Option(20, help="More steps = better and slower"),
    out: Path = typer.Option(None, "--out", "-o", help="Also save a copy here"),
    seed: int = typer.Option(None),
) -> None:
    """Make a short video clip (experimental: a few minutes per clip on a 6GB GPU)."""
    import shutil as sh

    from smarkv.engine.governor import Governor
    from smarkv.media import video as vid

    gov = Governor(idle_unload_s=0)
    try:
        console.print("[dim]Loading the video model and writing the clip (minutes)...[/]")
        clip = vid.generate(gov, prompt, seconds=seconds, steps=steps, seed=seed, on_progress=lambda ev: console.print(
            f"[dim]step {ev['step']}/{ev['steps']}[/]", end="\r"))
    except vid.VideoError as e:
        console.print(f"\n[red]{e}[/]")
        raise typer.Exit(1) from None
    finally:
        gov.shutdown()
    path = vid.videos_dir() / clip.name
    if out:
        sh.copyfile(path, out)
    console.print(f"\n[green]✓[/] {out or path}  [dim]({clip.frames} frames, seed {clip.seed}, "
                  f"{clip.seconds / 60:.1f} min)[/]")


# --- research --------------------------------------------------------------------------

research_app = typer.Typer(help="Research: measure accuracy and speed, hybrid SSD/CPU/GPU, distillation.",
                           no_args_is_help=True)
app.add_typer(research_app, name="research")


@research_app.command("eval")
def research_eval(
    level: str = typer.Option("normal", "--level", "-l", help="instant, normal, deep or auto"),
    personal: bool = typer.Option(False, "--personal", help="Test your personal model"),
    category: str = typer.Option(None, help="Only one category (math, facts, reasoning, hebrew, code)"),
    label: str = typer.Option("", help="A name for this run in the history"),
    runs: int = typer.Option(1, help="Repeat and average (answers vary a little from run to run)"),
) -> None:
    """Score a setup on the built-in benchmark (answers checked by code, not by a model)."""
    from smarkv.engine.governor import Governor
    from smarkv.research import evaluate, evalset

    items = [i for i in evalset.ITEMS if not category or i.category == category]
    if not items:
        console.print(f"[red]No items in category {category!r}. Categories: {', '.join(evalset.CATEGORIES)}[/]")
        raise typer.Exit(1)
    gov = Governor(idle_unload_s=0)
    scores = []
    try:
        for k in range(runs):
            s = evaluate.run(gov, level, personal, items, label + (f" #{k + 1}" if runs > 1 else ""),
                             on_item=lambda r: console.print(
                                 f"{'[green]✓[/]' if r.correct else '[red]✗[/]'} {r.id:4} {r.seconds:5.1f}s",
                                 highlight=False))
            scores.append(s["accuracy"])
            console.print(f"\n[bold]{s['label']}: {s['accuracy']:.1%}[/] of {s['items']} · "
                          + " · ".join(f"{c} {v:.0%}" for c, v in s["by_category"].items())
                          + f" · {s['avg_seconds']}s per question · {s['avg_tokens_per_sec']} words/sec")
    finally:
        gov.shutdown()
    if runs > 1:
        console.print(f"[bold]Average of {runs} runs: {sum(scores) / len(scores):.1%}[/] "
                      f"({', '.join(f'{x:.1%}' for x in scores)})")


@research_app.command("hybrid")
def research_hybrid(model_id: str = typer.Argument("brain-moe")) -> None:
    """How fast is a model with less RAM (streaming from the SSD), less GPU, or no GPU? (~10-20 min)"""
    from smarkv.research import hybrid

    console.print("[dim]Each setup is a real load + answer. RAM caps simulate smaller computers.[/]")
    try:
        hybrid.run(model_id, log=lambda line: console.print(line, highlight=False))
    except RuntimeError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None


@research_app.command("distill")
def research_distill(per_topic: int = typer.Option(6, help="Questions per topic (10 topics)"),
                     epochs: float = typer.Option(2.0)) -> None:
    """The brain teaches the fast model (self-instruct + QLoRA). Then: smarkv train use <name> and
    smarkv research eval --personal to see if it helped."""
    from smarkv.engine.governor import Governor
    from smarkv.kb.store import KnowledgeBase
    from smarkv.research import distill
    from smarkv.train import env

    gov, kb = Governor(idle_unload_s=0), KnowledgeBase()
    try:
        a = _train_events(distill.run(gov, kb, per_topic, epochs))
    except (env.TrainerError, ValueError) as e:
        console.print(f"\n[red]✗ {e}[/]")
        raise typer.Exit(1) from None
    finally:
        gov.shutdown()
        kb.close()
    console.print(f"[green]✓ Student model {a['name']}[/] (not activated). Compare: "
                  f"[bold]smarkv train use {a['name']} && smarkv research eval --personal[/]")


@research_app.command("teach")
def research_teach(
    examples: int = typer.Option(300, help="Stop after this many verified examples"),
    hours: float = typer.Option(None, help="Or stop after this many hours"),
    train: bool = typer.Option(False, "--train", help="Then train the fast model on all verified examples"),
    epochs: float = typer.Option(2.0),
    math: bool = typer.Option(False, "--math", help="Only math questions (each answer checked with Python)"),
    hard: bool = typer.Option(False, "--hard", help="Add harder multi-step problems (each checked with Python)"),
    code: bool = typer.Option(False, "--code", help="Add programming tasks (each answer's code run against tests)"),
    probe: bool = typer.Option(False, "--probe", help="The small model tries first; skip what it already knows"),
    lr: float = typer.Option(2e-4, help="Learning rate for --train"),
) -> None:
    """Make the fast model smarter: the brain writes answers to human-checked Hebrew questions (HeQ) and its own
    topic questions; only answers that pass every check are kept (two answers agree, two strict reviews, Python
    for math, the human-marked answer for HeQ, clean Hebrew). Resumable. Results in ~/.smarkv/train/general/."""
    from smarkv.engine.governor import Governor
    from smarkv.kb.store import KnowledgeBase
    from smarkv.research import teach
    from smarkv.train import env, personal

    gov = Governor(idle_unload_s=0)
    try:
        for ev in teach.build(gov, target=examples, hours=hours, math=math, hard=hard, probe_small=probe, code=code):
            if ev["event"] == "status":
                console.print(f"[dim]{ev['text']}[/]")
            elif ev["event"] == "item":
                mark = "[green]✓[/]" if ev["ok"] else f"[red]✗[/] [dim]{ev['reason'][:90]}[/]"
                console.print(f"{ev['n']:4}/{ev['of']} {ev['source']:6} {ev['seconds']:5.0f}s kept {ev['kept']:4} {mark}",
                              highlight=False)
            elif ev["event"] == "done":
                console.print(f"\n[bold]{ev['kept']} verified examples[/] ({ev['new']} new, {ev['skipped']} skipped: "
                              f"the small model knew them) in {ev['file']}. Rejected: "
                              + ", ".join(f"{k} {v}" for k, v in sorted(ev["reasons"].items(), key=lambda x: -x[1])))
        if train:
            kb = KnowledgeBase()
            try:
                a = _train_events(personal.run(gov, kb, data_file=teach.home() / "verified.jsonl", epochs=epochs,
                                               name_prefix="smarter", activate=False, lr=lr))
            finally:
                kb.close()
            console.print(f"[green]✓ {a['name']}[/] (not active). Compare: "
                          f"[bold]smarkv train use {a['name']} && smarkv research eval --level instant[/]")
    except (env.TrainerError, ValueError) as e:
        console.print(f"\n[red]✗ {e}[/]")
        raise typer.Exit(1) from None
    finally:
        gov.shutdown()


@research_app.command("history")
def research_history() -> None:
    """Past benchmark runs, to compare setups."""
    from smarkv.research import evaluate

    runs = list(evaluate.history())
    if not runs:
        console.print("No runs yet: try [bold]smarkv research eval[/].")
        return
    t = Table(title="Benchmark history")
    for col in ("When", "Setup", "Accuracy", "Math", "Facts", "Reasoning", "Hebrew", "Code", "s/question", "words/s"):
        t.add_column(col)
    for r in runs[-30:]:
        c = r["by_category"]
        pct = lambda k: f"{c[k]:.0%}" if k in c else "-"  # noqa: E731
        t.add_row(r["time"], r["label"], f"{r['accuracy']:.0%}", pct("math"), pct("facts"), pct("reasoning"),
                  pct("hebrew"), pct("code"), str(r["avg_seconds"]), str(r["avg_tokens_per_sec"]))
    console.print(t)


# --- MCP -----------------------------------------------------------------------------

mcp_app = typer.Typer(help="MCP servers: tools SmarkV's brain connects to by itself (GitHub, databases, notes...).",
                      no_args_is_help=True)
app.add_typer(mcp_app, name="mcp")


@mcp_app.command("list")
def mcp_list() -> None:
    """The MCP servers in ~/.smarkv/mcp.json."""
    from smarkv.tools import mcp

    servers = mcp.load_config()
    if not servers:
        console.print(f"No MCP servers yet. Add one: [bold]smarkv mcp add NAME -- COMMAND ARGS...[/] or "
                      f"[bold]smarkv mcp add NAME --url URL[/], or paste a Claude Desktop config into {mcp.config_path()}")
        return
    for name, c in servers.items():
        what = c.get("url") or " ".join([c.get("command", "?"), *map(str, c.get("args", []))])
        off = " [dim](off)[/]" if c.get("enabled", True) is False else ""
        console.print(f"[bold]{name}[/]{off}: {what}", highlight=False)


@mcp_app.command("add", context_settings={"allow_extra_args": True, "ignore_unknown_options": True})
def mcp_add(ctx: typer.Context, name: str,
            url: str = typer.Option("", help="A remote server (Streamable HTTP)"),
            env: list[str] = typer.Option([], "--env", "-e", help="KEY=VALUE for the server program"),
            header: list[str] = typer.Option([], "--header", "-H", help="'Name: value' for a remote server")) -> None:
    """Add a server: `smarkv mcp add github -e GITHUB_TOKEN=... -- npx -y @modelcontextprotocol/server-github`."""
    from smarkv.tools import mcp

    servers = mcp.load_config()
    if url:
        conf = {"url": url, **({"headers": dict(h.split(":", 1) for h in header)} if header else {})}
        conf.get("headers", {}).update({k: v.strip() for k, v in conf.get("headers", {}).items()})
    elif ctx.args:
        conf = {"command": ctx.args[0], "args": ctx.args[1:]}
    else:
        console.print("[red]Give the command after --, or --url.[/]")
        raise typer.Exit(1)
    if env:
        conf["env"] = dict(e.split("=", 1) for e in env)
    servers[name] = conf
    path = mcp.save_config(servers)
    console.print(f"[green]✓[/] {name} saved in {path}. Check it: [bold]smarkv mcp test {name}[/]")


@mcp_app.command("remove")
def mcp_remove(name: str) -> None:
    from smarkv.tools import mcp

    servers = mcp.load_config()
    if servers.pop(name, None) is None:
        console.print(f"[red]No server named {name}.[/]")
        raise typer.Exit(1)
    mcp.save_config(servers)
    console.print(f"[green]✓[/] removed {name}")


@mcp_app.command("test")
def mcp_test(name: str = typer.Argument(None, help="One server (default: all)")) -> None:
    """Start the servers and list the tools the brain will get."""
    from smarkv.tools import mcp

    m = mcp.Manager()
    try:
        m.connect()
        if not m.servers:
            console.print("No MCP servers configured (smarkv mcp add ...).")
        for s in m.servers.values():
            if name and s.name != name:
                continue
            if s.error:
                console.print(f"[red]✗ {s.name}[/]: {s.error}", highlight=False)
                continue
            console.print(f"[green]✓ {s.name}[/]: {len(s.tools)} tools", highlight=False)
            for t in s.tools:
                console.print(f"   {t.full_name}  [dim]{(t.description or '').splitlines()[0][:90] if t.description else ''}[/]",
                              highlight=False)
    finally:
        m.close()


# --- logs ----------------------------------------------------------------------------

@app.command("logs")
def logs_cmd(n: int = typer.Option(10, "-n", help="How many chats"),
             problems: bool = typer.Option(False, "--problems", "-p", help="Only chats where something went wrong"),
             full: bool = typer.Option(False, "--full", help="Show whole answers and tool steps")) -> None:
    """The latest chats from ~/.smarkv/logs (question, steps, problems, answer). Kept on this computer only."""
    from smarkv.engine import chatlog

    recs = chatlog.recent(n, problems)
    if not recs:
        console.print("No chats logged yet." if not problems else "No problems logged. 🎉")
        return
    for r in recs:
        d = r.get("decision") or {}
        probs = r.get("problems") or []
        head = f"[bold]{r['time']}[/] · {d.get('level', r.get('level_choice'))} · {r.get('model') or '-'} · {r.get('seconds')}s"
        console.print(head + (f" · [red]{', '.join(probs)}[/]" if probs else " · [green]ok[/]"), highlight=False)
        console.print(f"  [cyan]Q:[/] {r['question'][:300 if not full else 5000]}", highlight=False)
        for t in r.get("tools", []):
            mark = "[green]✓[/]" if t.get("ok") else "[red]✗[/]" if t.get("ok") is False else "·"
            console.print(f"    {mark} {t.get('name')}: {t.get('label', '')}", highlight=False)
            if full and t.get("output"):
                console.print(f"      [dim]{t['output'][-300:]}[/]", highlight=False)
        for x in r.get("loops", []) + r.get("errors", []):
            console.print(f"    [red]! {x[:300]}[/]", highlight=False)
        ans = r.get("answer", "")
        console.print(f"  [cyan]A:[/] {ans if full else ans[:300] + ('...' if len(ans) > 300 else '')}\n", highlight=False)
    console.print(f"[dim]Files: {chatlog.chats_dir()} and {chatlog.problems_file()}[/]")


# --- voice ---------------------------------------------------------------------------

voice_app = typer.Typer(help="Speech to text and text to speech (Hebrew and English).", no_args_is_help=True)
app.add_typer(voice_app, name="voice")


@voice_app.command("transcribe")
def voice_transcribe(audio: Path, language: str = typer.Option(None, "--lang", help="e.g. he, en (default: detect)")) -> None:
    """Turn a recording into text (WAV; other formats need ffmpeg)."""
    from smarkv.engine.governor import Governor
    from smarkv.media import voice

    if not audio.is_file():
        console.print(f"[red]{audio}: not found[/]")
        raise typer.Exit(1)
    gov = Governor(idle_unload_s=0)
    try:
        r = voice.transcribe(gov, audio, language)
    except voice.VoiceError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    finally:
        gov.shutdown()
    console.print(r["text"], markup=False, highlight=False)
    console.print(f"[dim]{r['audio_seconds']}s of audio in {r['seconds']}s[/]")


@voice_app.command("say")
def voice_say(text: str, out: Path = typer.Option(Path("smarkv-speech.wav"), "--out", "-o"),
              language: str = typer.Option(None, "--lang", help="he or en (default: from the text)")) -> None:
    """Read text aloud into a WAV file."""
    from smarkv.media import voice

    try:
        out.write_bytes(voice.speak(text, language))
    except voice.VoiceError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    console.print(f"[green]✓[/] {out}")


# --- learning ------------------------------------------------------------------------

def _learn_ctx():
    from smarkv.engine.governor import Governor
    from smarkv.kb.store import KnowledgeBase
    from smarkv.learn.store import LearnStore
    return Governor(idle_unload_s=0), KnowledgeBase(), LearnStore()


def _close(*objs) -> None:
    for o in objs:
        (o.shutdown if hasattr(o, "shutdown") else o.close)()


@learn_app.command("cards")
def learn_cards(file_id: int = typer.Argument(..., help="File ID from `smarkv kb list`"),
                passages: int = typer.Option(10, help="How many parts of the file to make cards from")) -> None:
    """Make flashcards from one of your files."""
    from smarkv.learn import service

    gov, kb, store = _learn_ctx()
    try:
        for ev in service.make_cards(gov, kb, store, file_id, passages):
            if ev["event"] == "progress":
                console.print(f"[dim]Writing cards: {ev['done']}/{ev['total']} ({ev['items']} cards)[/]", end="\r")
            elif ev["event"] == "done":
                console.print(f"\n[green]✓[/] {ev['added']} new cards from {ev['file']}. "
                              "Study them with [bold]smarkv learn review[/].")
    except service.LearnError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    finally:
        _close(gov, kb, store)


@learn_app.command("review")
def learn_review(limit: int = typer.Option(30, help="Most cards in this session")) -> None:
    """Review the cards that are due (spaced repetition)."""
    import time

    from smarkv.learn import srs
    from smarkv.learn.store import LearnStore

    store = LearnStore()
    try:
        cards = store.due(limit=limit)
        if not cards:
            st = store.stats()
            console.print("Nothing due right now. 🎉" if st["cards"] else
                          "No cards yet. Make some with [bold]smarkv learn cards <file-id>[/].")
            return
        done = 0
        for c in cards:
            console.rule(f"[dim]{c.file_name} · {done + 1}/{len(cards)}[/]")
            console.print(c.front, style="bold", markup=False, highlight=False)
            if input("  (Enter to show the answer, q to stop) ").strip().lower() == "q":
                break
            console.print(c.back, markup=False, highlight=False)
            labels = srs.preview(c.state, time.time())
            console.print("  " + "   ".join(f"[{r}] {srs.RATINGS[r]} · {labels[r]}" for r in srs.RATINGS),
                          highlight=False, markup=False)
            while (ans := input("  How well did you know it? 1-4 (q to stop): ").strip().lower()) not in \
                    ("1", "2", "3", "4", "q"):
                pass
            if ans == "q":
                break
            store.review(c.id, int(ans))
            done += 1
        st = store.stats()
        console.print(f"\n[green]✓[/] Reviewed {done}. Due now: {st['due']} · new: {st['new']} · "
                      f"streak: {st['streak_days']} day(s)")
    finally:
        store.close()


@learn_app.command("quiz")
def learn_quiz(file_id: int = typer.Argument(..., help="File ID from `smarkv kb list`"),
               n: int = typer.Option(6, "-n", help="Number of questions")) -> None:
    """A multiple-choice quiz on one of your files."""
    from smarkv.learn import service

    gov, kb, store = _learn_ctx()
    try:
        console.print("[dim]Writing questions...[/]")
        quiz = service.make_quiz(gov, kb, store, file_id, n)
        gov.unload()
        answers: list[int | None] = []
        for i, q in enumerate(quiz["questions"], 1):
            console.rule(f"[dim]Question {i}/{len(quiz['questions'])}[/]")
            console.print(q["question"], style="bold", markup=False, highlight=False)
            for j, o in enumerate(q["options"]):
                console.print(f"  {'ABCD'[j]}) {o}", markup=False, highlight=False)
            a = ""
            while a not in ("a", "b", "c", "d", "s"):
                a = input("  Your answer (A-D, s to skip): ").strip().lower()
            answers.append(None if a == "s" else "abcd".index(a))
        res = store.grade_quiz(quiz["id"], answers)
        console.rule("Results")
        for i, (q, r) in enumerate(zip(quiz["questions"], res["results"]), 1):
            mark = "[green]✓[/]" if r["correct"] else "[red]✗[/]"
            console.print(f"{mark} {i}. correct: {'ABCD'[r['answer']]}) {q['options'][r['answer']]}", highlight=False)
            if not r["correct"] and r["explanation"]:
                console.print(f"   [dim]{r['explanation']}[/]", highlight=False)
        console.print(f"\n[bold]Score: {res['score']}/{res['total']}[/]")
    except service.LearnError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    finally:
        _close(gov, kb, store)


@learn_app.command("summary")
def learn_summary(file_id: int = typer.Argument(..., help="File ID from `smarkv kb list`")) -> None:
    """A study summary of one of your files (made once, then saved)."""
    from rich.markdown import Markdown

    from smarkv.learn import service

    gov, kb, store = _learn_ctx()
    try:
        r = service.summary(gov, kb, store, file_id,
                            progress=lambda d, t: console.print(f"[dim]Summarizing: step {d}/{t}[/]", end="\r"))
        console.rule(r["file"])
        console.print(Markdown(r["summary"]))
    except service.LearnError as e:
        console.print(f"[red]{e}[/]")
        raise typer.Exit(1) from None
    finally:
        _close(gov, kb, store)


@learn_app.command("stats")
def learn_stats() -> None:
    """Your progress: due cards, streak, retention, mastery per file."""
    from smarkv.learn.store import LearnStore

    store = LearnStore()
    st = store.stats()
    store.close()
    ret = f"{st['retention_30d']:.0%}" if st["retention_30d"] is not None else "-"
    quiz = f"{st['quiz_avg']:.0%} over {st['quizzes_done']}" if st["quiz_avg"] is not None else "-"
    console.print(f"Cards: {st['cards']} (new {st['new']}, due now {st['due']}, mastered {st['mastered']})\n"
                  f"Reviewed today: {st['reviewed_today']} · streak: {st['streak_days']} day(s) · "
                  f"remembered (30 days): {ret} · quizzes: {quiz}\n"
                  f"Due in the next 7 days: {' '.join(map(str, st['forecast_7d']))}")
    if st["files"]:
        t = Table()
        for col in ("File", "Cards", "Learning", "Mastered"):
            t.add_column(col)
        for f in st["files"]:
            t.add_row(f["file"], str(f["cards"]), str(f["learning"] or 0), str(f["mastered"] or 0))
        console.print(t)


# --- knowledge base ------------------------------------------------------------------

@kb_app.command("add")
def kb_add(paths_: list[Path] = typer.Argument(..., metavar="PATHS...", help="Files or folders")) -> None:
    """Add files (PDF, Word, HTML, text, Markdown, code) so the AI can use them."""
    from smarkv.engine.governor import Governor
    from smarkv.kb import extract, index
    from smarkv.kb.store import KnowledgeBase

    files = index.expand(paths_)
    missing = [p for p in files if not p.is_file()]
    for p in missing:
        console.print(f"[red]✗ {p}: not found[/]")
    files = [p for p in files if p.is_file()]
    if not files:
        raise typer.Exit(1)
    gov, kb = Governor(idle_unload_s=0), KnowledgeBase()
    added = failed = 0
    try:
        if not gov.embedder.available:
            console.print("[red]The embedding model isn't installed. Run `smarkv models download embed-0.6b`.[/]")
            raise typer.Exit(1)
        with gov.indexing() as gpu:
            for p in files:
                try:
                    r = index.add_file(kb, gov.embedder, p, gpu=gpu)
                except extract.ExtractError as e:
                    console.print(f"[yellow]✗ {e}[/]")
                    failed += 1
                    continue
                if r.skipped:
                    console.print(f"[dim]= {p.name}: already added[/]")
                else:
                    added += 1
                    console.print(f"[green]✓[/] {p.name}: {r.file.chunks} passages in {r.seconds:.1f}s")
    finally:
        gov.shutdown()
        kb.close()
    console.print(f"Added {added} file(s)" + (f", {failed} could not be read" if failed else "") + ".")
    if failed or missing:
        raise typer.Exit(1)


@kb_app.command("list")
def kb_list() -> None:
    """Show the files the AI knows."""
    import datetime

    from smarkv.kb.store import KnowledgeBase

    kb = KnowledgeBase()
    files = kb.files()
    kb.close()
    if not files:
        console.print("No files yet. Add some with [bold]smarkv kb add <file or folder>[/].")
        return
    t = Table(title="Your files")
    for col in ("ID", "Name", "Passages", "Size", "Added"):
        t.add_column(col)
    for f in files:
        size = (f"{f.size} B" if f.size < 1024 else f"{f.size / 1024:.0f} KB" if f.size < 1024**2
                else f"{f.size / 1024**2:.1f} MB")
        t.add_row(str(f.id), f.name, str(f.chunks), size,
                  datetime.datetime.fromtimestamp(f.added).strftime("%Y-%m-%d %H:%M"))
    console.print(t)


@kb_app.command("remove")
def kb_remove(file_id: int) -> None:
    """Forget a file (use the ID from `smarkv kb list`)."""
    from smarkv.kb.store import KnowledgeBase

    kb = KnowledgeBase()
    ok = kb.remove(file_id)
    kb.close()
    if not ok:
        console.print(f"[red]No file with ID {file_id}[/]")
        raise typer.Exit(1)
    console.print(f"[green]✓[/] Removed file {file_id}.")


@kb_app.command("search")
def kb_search(query: str, k: int = typer.Option(5, "-k", help="How many passages")) -> None:
    """See which passages the AI would read for a question."""
    from smarkv.engine.governor import Governor
    from smarkv.kb import index
    from smarkv.kb.store import KnowledgeBase

    gov, kb = Governor(idle_unload_s=0), KnowledgeBase()
    try:
        hits = index.search(kb, gov.embedder, query, k=k)
    finally:
        gov.shutdown()
        kb.close()
    if not hits:
        console.print("Nothing relevant found in your files.")
    for i, h in enumerate(hits, 1):
        console.rule(f"[{i}] {h.file_name} · passage {h.idx + 1} · match {h.similarity:.2f}", align="left")
        console.print(h.text, markup=False, highlight=False)


@app.command()
def start(
    port: int = typer.Option(0, help="Port (default from config: 8800)"),
    no_browser: bool = typer.Option(False, "--no-browser", help="Don't open the browser"),
) -> None:
    """Start the SmarkV chat app and open it in your browser."""
    import threading
    import webbrowser

    import uvicorn

    port = port or config.load().port
    url = f"http://127.0.0.1:{port}"
    console.print(f"[bold]SmarkV[/] running at [link={url}]{url}[/]  (Ctrl+C to stop)")
    if not no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run("smarkv.web.app:app", host="127.0.0.1", port=port, log_level="warning")
