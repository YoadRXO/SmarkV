"""Run model-written Python to check math and code: "don't guess, compute".

Layers (defense in depth for code a model wrote, not a jail for hostile code):
- no network: a fresh network namespace (`unshare -rn`) when the system allows it
- limits: CPU seconds, memory, output file size, wall-clock timeout, output length
- a Python audit hook: no writing/deleting outside the run's own temp folder, no new processes,
  no native-library loading
- an empty temporary working folder, deleted afterwards

Python's audit hooks are documented as not being a security boundary on their own; together with
the namespace and limits they stop the accidents and mistakes a model's code can make.
"""

from __future__ import annotations

import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

TIMEOUT_S = 15
MAX_OUTPUT = 8000

_RUNNER = r'''
import os, sys, resource
os.environ.clear()  # nothing from the app's environment (paths, tokens)
_tmp = os.path.realpath(os.getcwd())
resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu}))
resource.setrlimit(resource.RLIMIT_AS, ({mem}, {mem}))
resource.setrlimit(resource.RLIMIT_FSIZE, (10_000_000, 10_000_000))
import math, cmath, fractions, decimal, statistics, itertools, functools, collections, random, re, json, datetime  # noqa
try:
    import numpy, sympy  # noqa: preload heavy, trusted libraries before the hook goes up
except Exception:
    pass

_BLOCK = ("subprocess.Popen", "os.system", "os.exec", "os.posix_spawn", "os.spawn", "os.fork", "os.forkpty",
          "os.kill", "os.killpg", "ctypes.dlopen", "ctypes.cdata", "socket.connect", "socket.bind", "pty.spawn",
          "sys.addaudithook", "os.putenv", "os.unsetenv", "shutil.rmtree")
_PATHS = ("os.remove", "os.rename", "os.rmdir", "os.mkdir", "os.chmod", "os.chown", "os.link", "os.symlink",
          "os.truncate", "os.utime", "shutil.copyfile", "shutil.move")

def _inside(p):
    try:
        return os.path.realpath(os.fsdecode(p)).startswith(_tmp + os.sep)
    except Exception:
        return False

def _hook(event, args):
    if event.startswith(_BLOCK):
        raise PermissionError(f"blocked in the SmarkV sandbox: {{event}}")
    if event in _PATHS and not all(_inside(a) for a in args[:2] if isinstance(a, (str, bytes, os.PathLike))):
        raise PermissionError(f"blocked in the SmarkV sandbox: {{event}} outside the work folder")
    if event == "open":
        path, mode = args[0], args[1] or "r"
        if isinstance(path, int):
            return
        writing = any(c in str(mode) for c in "wax+") or (isinstance(args[2], int) and args[2] & (os.O_WRONLY | os.O_RDWR))
        if writing and not _inside(path):
            raise PermissionError("blocked in the SmarkV sandbox: writing outside the work folder")

sys.addaudithook(_hook)
del resource
import ast
_code = open("snippet.py", encoding="utf-8").read()
_tree = ast.parse(_code, "snippet.py")
# Like the Python prompt: a final bare expression (e.g. `isprime(2**61 - 1)`) has its value printed.
# Models often end with one and forget print(); silence then invites a made-up answer.
_last = _tree.body.pop() if _tree.body and isinstance(_tree.body[-1], ast.Expr) else None
_g = {{"__name__": "__main__"}}
exec(compile(_tree, "snippet.py", "exec"), _g)
if _last is not None:
    _v = eval(compile(ast.Expression(_last.value), "snippet.py", "eval"), _g)
    if _v is not None:
        print(repr(_v))
'''


@dataclass
class RunResult:
    ok: bool
    stdout: str
    stderr: str
    timed_out: bool = False
    isolated_network: bool = False
    timeout: float = TIMEOUT_S

    def for_model(self) -> str:
        """What the model reads back."""
        parts = []
        if self.timed_out:
            parts.append(f"[stopped: took longer than {self.timeout:g}s]")
        if self.stdout.strip():
            parts.append(self.stdout.strip())
        if self.stderr.strip():
            parts.append("[error]\n" + self.stderr.strip()[-2000:])
        if not parts:
            parts.append("[no output - use print() to show results]")
        return "\n".join(parts)[:MAX_OUTPUT]


def _netns_prefix() -> list[str]:
    exe = shutil.which("unshare")
    if not exe:
        return []
    try:
        ok = subprocess.run([exe, "-rn", "true"], capture_output=True, timeout=5).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        ok = False
    return [exe, "-rn"] if ok else []


_PREFIX: list[str] | None = None


def run_python(code: str, timeout: float = TIMEOUT_S, mem_mb: int = 1024) -> RunResult:
    global _PREFIX
    if _PREFIX is None:
        _PREFIX = _netns_prefix()
    work = Path(tempfile.mkdtemp(prefix="smarkv-run-"))
    try:
        (work / "snippet.py").write_text(code, encoding="utf-8")
        (work / "runner.py").write_text(_RUNNER.format(cpu=int(timeout) + 1, mem=mem_mb * 1024 * 1024),
                                        encoding="utf-8")
        cmd = [*_PREFIX, sys.executable, "-I", "-B", "runner.py"]
        try:
            p = subprocess.run(cmd, cwd=work, capture_output=True, text=True, timeout=timeout,
                               env={"PATH": "/usr/bin:/bin", "LANG": "C.UTF-8", "PYTHONIOENCODING": "utf-8"},
                               start_new_session=True)
        except subprocess.TimeoutExpired as e:
            out = (e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")
            return RunResult(False, out[:MAX_OUTPUT], "", timed_out=True, isolated_network=bool(_PREFIX), timeout=timeout)
        # Killed by the CPU-time limit (SIGXCPU) or memory/kill limits: the same "took too long" for the model.
        cpu_limited = p.returncode in (-signal.SIGXCPU, -signal.SIGKILL)
        return RunResult(p.returncode == 0, p.stdout[:MAX_OUTPUT], p.stderr[-4000:], timed_out=cpu_limited,
                         isolated_network=bool(_PREFIX), timeout=timeout)
    finally:
        shutil.rmtree(work, ignore_errors=True)


TOOL_SPEC = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": ("Run a short Python 3 program and get what it prints. Use it to compute or check "
                        "math (numpy and sympy are available) and to test code. Only the standard library, numpy and "
                        "sympy: no torch, pandas or other packages. To run a file of the user's (its tests under "
                        "`if __name__ == \"__main__\"`), give its path; other files of their project can't be "
                        "imported. No internet, no files outside a temporary folder, 15 second limit. "
                        "Always print() the results you need. Reasoning goes in your answer, not in code comments."),
        "parameters": {"type": "object", "properties": {
            "code": {"type": "string", "description": "Python source. With path: extra code run AFTER the whole file "
                                                      "(usually leave it empty; it can't fix the file: change the file "
                                                      "with edit_file)"},
            "path": {"type": "string", "description": "optional: run a Python file of the user's (full path) as the "
                                                      "main program, in the same sandbox, e.g. to run its tests after "
                                                      "you edited it. The file's current text is used."}},
                       "required": ["code"]},
    },
}
