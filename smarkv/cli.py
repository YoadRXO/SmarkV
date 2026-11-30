"""SmarkV command line.

  smarkv setup                 first-run wizard
  smarkv doctor                what can this computer do?
  smarkv models list           models, installed or not, and whether they fit
  smarkv models download ID    download + verify a model
  smarkv models verify ID      re-check a downloaded model
  smarkv models remove ID      delete a model from disk
  smarkv config show / set     view or change settings
"""

from __future__ import annotations

import typer
from rich.console import Console
from rich.progress import BarColumn, DownloadColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from smarkv import __version__, budget, config, hardware, paths
from smarkv.models import catalog, store

app = typer.Typer(help="SmarkV: teach your AI, let it teach you.", no_args_is_help=True)
models_app = typer.Typer(help="Manage model files.", no_args_is_help=True)
config_app = typer.Typer(help="View or change settings.", no_args_is_help=True)
app.add_typer(models_app, name="models")
app.add_typer(config_app, name="config")

console = Console()

VERDICT_STYLE = {"fast": "[green]fast[/]", "ok": "[yellow]ok[/]", "slow": "[red]slow[/]", "no": "[red]won't fit[/]"}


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

    needed = sum(m.size_bytes for m in catalog.for_profile(prof)) / catalog.GB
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
        with _hash_progress(m) as p:
            task = p.add_task("Verifying", total=m.size_bytes, visible=False)

            def on_hash(n: int) -> None:
                p.update(task, advance=n, visible=True)

            console.print("Downloading (resumes if interrupted)...")
            store.download(cfg.models_path, m, progress=on_hash)
    except (store.VerifyError, OSError) as e:
        console.print(f"[red]✗ {m.id}: {e}[/]")
        return False
    except Exception as e:  # network / hub errors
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
            task = p.add_task("Verifying", total=m.size_bytes)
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
    total = sum(m.size_bytes for m in picks if not store.is_installed(cfg.models_path, m)) / catalog.GB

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
