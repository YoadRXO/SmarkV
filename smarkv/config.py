"""User settings, stored as a small JSON file.

Only values the user changed are written; everything else uses defaults,
so new defaults in future versions apply automatically.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path

from smarkv import paths


@dataclass
class Config:
    # Hard ceiling for SmarkV's RAM use. 0 = automatic (see hardware.default_ram_limit_gb).
    ram_limit_gb: float = 0
    # VRAM kept free for the desktop / other apps.
    vram_reserve_mb: int = 512
    # Where model files are stored. Empty = <SMARKV_HOME>/models.
    models_dir: str = ""
    # CPU threads for AI work. 0 = automatic.
    cpu_threads: int = 0
    # Unload the model after this many idle minutes (0 = keep it loaded).
    idle_unload_minutes: int = 10
    # Port for the web app.
    port: int = 8800
    # Keep a log of every chat (and of the ones with problems) in ~/.smarkv/logs. Never sent anywhere.
    chat_logs: bool = True

    @property
    def models_path(self) -> Path:
        return Path(self.models_dir).expanduser() if self.models_dir else paths.default_models_dir()


FIELD_TYPES = {f.name: f.type for f in fields(Config)}
def _bool(v: str) -> bool:
    if str(v).strip().lower() in ("1", "true", "yes", "on"):
        return True
    if str(v).strip().lower() in ("0", "false", "no", "off"):
        return False
    raise ValueError(v)


_bool.__name__ = "true/false"
_CASTS = {"float": float, "int": int, "str": str, "bool": _bool}


def load() -> Config:
    path = paths.config_file()
    if not path.exists():
        return Config()
    raw = json.loads(path.read_text(encoding="utf-8"))
    known = {k: v for k, v in raw.items() if k in FIELD_TYPES}
    return Config(**known)


def save(cfg: Config) -> Path:
    path = paths.config_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    defaults = asdict(Config())
    changed = {k: v for k, v in asdict(cfg).items() if v != defaults[k]}
    path.write_text(json.dumps(changed, indent=2) + "\n", encoding="utf-8")
    return path


def set_value(cfg: Config, key: str, value: str) -> Config:
    if key not in FIELD_TYPES:
        raise KeyError(f"Unknown setting '{key}'. Known: {', '.join(FIELD_TYPES)}")
    cast = _CASTS[str(FIELD_TYPES[key])]
    try:
        typed = cast(value)
    except ValueError as e:
        raise ValueError(f"'{key}' needs a {cast.__name__}, got '{value}'") from e
    if isinstance(typed, (int, float)) and typed < 0:
        raise ValueError(f"'{key}' can't be negative")
    setattr(cfg, key, typed)
    return cfg
