#!/usr/bin/env bash
# SmarkV installer: creates a private Python environment and installs SmarkV into it.
# Usage: ./install.sh
set -euo pipefail

cd "$(dirname "$0")"

PY="${PYTHON:-python3}"
if ! command -v "$PY" >/dev/null; then
  echo "Python 3.10+ is required. Install it first (Ubuntu: sudo apt install python3 python3-venv)." >&2
  exit 1
fi
if ! "$PY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python 3.10+ is required, found $("$PY" --version)." >&2
  exit 1
fi

if [ ! -d .venv ]; then
  echo "Creating environment in .venv ..."
  "$PY" -m venv .venv || { echo "Could not create a venv. On Ubuntu: sudo apt install python3-venv" >&2; exit 1; }
fi

.venv/bin/pip install --quiet --upgrade pip
.venv/bin/pip install --quiet -e ".[dev]"

echo
echo "✓ SmarkV installed."
echo
echo "Next:"
echo "  source .venv/bin/activate"
echo "  smarkv setup        # checks your computer and downloads the right models"
