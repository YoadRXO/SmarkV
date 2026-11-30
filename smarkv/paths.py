"""Where SmarkV keeps its files.

Everything lives under one folder (default: ~/.smarkv), so it's easy to find,
back up or delete. Override it with the SMARKV_HOME environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path


def home() -> Path:
    env = os.environ.get("SMARKV_HOME")
    return Path(env).expanduser() if env else Path.home() / ".smarkv"


def config_file() -> Path:
    return home() / "config.json"


def default_models_dir() -> Path:
    return home() / "models"


def data_dir() -> Path:
    return home() / "data"
