"""MCP: SmarkV connects to MCP servers by itself and gives their tools to the brain.

The user lists servers once in ~/.smarkv/mcp.json, in the same shape Claude Desktop and other apps use, so a config
can be pasted as is:

    {"mcpServers": {
        "github": {"command": "npx", "args": ["-y", "@modelcontextprotocol/server-github"], "env": {"GITHUB_TOKEN": "..."}},
        "notes":  {"url": "http://localhost:3000/mcp", "headers": {"Authorization": "Bearer ..."}}}}

When the brain answers, every enabled server is started (once, then kept running), its tools are listed, and they are
offered to the brain next to Python and the user's files, as `mcp__<server>__<tool>`. A server that fails to start
is skipped (and tried again after a while), so a broken server never blocks an answer.

Two transports: stdio (a local program, newline-delimited JSON-RPC) and Streamable HTTP (POST, JSON or SSE replies).
No extra packages: the protocol is small. Tools from MCP servers can act outside SmarkV (send, change, delete), so
only servers the user added are used, and "enabled": false turns one off without deleting it.
"""

from __future__ import annotations

import json
import os
import queue
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from smarkv import paths

PROTOCOL = "2025-06-18"
START_TIMEOUT_S = 30.0       # npx may download the server the first time
CALL_TIMEOUT_S = 120.0
RETRY_AFTER_S = 300.0        # a server that failed is tried again after this long
MAX_OUTPUT = 12000           # characters of a tool result given to the model
MAX_DESCRIPTION = 400        # long tool descriptions eat the small context of a local model
PREFIX = "mcp__"


class MCPError(RuntimeError):
    pass


def config_path() -> Path:
    return paths.home() / "mcp.json"


def load_config() -> dict[str, dict]:
    try:
        raw = json.loads(config_path().read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except ValueError as e:
        raise MCPError(f"{config_path()} is not valid JSON: {e}") from None
    servers = raw.get("mcpServers", raw.get("servers", {}))
    return {str(k): v for k, v in servers.items() if isinstance(v, dict)}


def save_config(servers: dict[str, dict]) -> Path:
    path = config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"mcpServers": servers}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)
    try:
        path.chmod(0o600)  # configs often hold tokens
    except OSError:
        pass
    return path


def safe_name(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]", "_", s)


# --- transports ---------------------------------------------------------------------------------------------------

class StdioTransport:
    """A local MCP server program: JSON-RPC messages, one per line, on its stdin/stdout."""

    def __init__(self, command: str, args: list[str], env: dict[str, str] | None, cwd: str | None):
        self.proc = subprocess.Popen(
            [command, *args], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env={**os.environ, **(env or {})}, cwd=cwd or None, text=True, encoding="utf-8", bufsize=1,
            start_new_session=True)
        self.inbox: queue.Queue = queue.Queue()
        self.stderr_tail: list[str] = []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=self._read_err, daemon=True).start()

    def _read(self) -> None:
        for line in self.proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                self.inbox.put(json.loads(line))
            except ValueError:
                continue  # a server that prints logs to stdout: ignore those lines
        self.inbox.put(None)  # closed

    def _read_err(self) -> None:
        for line in self.proc.stderr:
            self.stderr_tail = (self.stderr_tail + [line.rstrip()])[-20:]

    def send(self, msg: dict) -> None:
        if self.proc.poll() is not None:
            raise MCPError(f"the server stopped ({self._why()})")
        try:
            self.proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise MCPError(f"the server stopped ({self._why() or e})") from None

    def receive(self, timeout: float) -> dict:
        try:
            msg = self.inbox.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None
        if msg is None:
            raise MCPError(f"the server stopped ({self._why()})")
        return msg

    def _why(self) -> str:
        return (self.stderr_tail[-1] if self.stderr_tail else f"exit code {self.proc.poll()}")[:200]

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.proc.kill()


class HttpTransport:
    """A remote MCP server (Streamable HTTP): each message is a POST; the reply is JSON or a short SSE stream."""

    def __init__(self, url: str, headers: dict[str, str] | None):
        self.url, self.headers, self.session_id = url, dict(headers or {}), None
        self.pending: list[dict] = []

    def send(self, msg: dict) -> None:
        import httpx

        h = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream",
             "MCP-Protocol-Version": PROTOCOL, **self.headers}
        if self.session_id:
            h["Mcp-Session-Id"] = self.session_id
        try:
            r = httpx.post(self.url, json=msg, headers=h, timeout=CALL_TIMEOUT_S)
        except httpx.HTTPError as e:
            raise MCPError(f"couldn't reach {self.url} ({e})") from None
        if r.status_code >= 400:
            raise MCPError(f"{self.url} answered HTTP {r.status_code}: {r.text[:200]}")
        self.session_id = r.headers.get("mcp-session-id", self.session_id)
        if "text/event-stream" in r.headers.get("content-type", ""):
            for line in r.text.splitlines():
                if line.startswith("data:"):
                    try:
                        self.pending.append(json.loads(line[5:].strip()))
                    except ValueError:
                        continue
        elif r.content.strip():
            d = r.json()
            self.pending += d if isinstance(d, list) else [d]

    def receive(self, timeout: float) -> dict:
        if not self.pending:
            raise TimeoutError
        return self.pending.pop(0)

    def close(self) -> None:
        pass


# --- one server ---------------------------------------------------------------------------------------------------

@dataclass
class Tool:
    server: str
    name: str
    description: str
    schema: dict

    @property
    def full_name(self) -> str:
        return (PREFIX + safe_name(self.server) + "__" + safe_name(self.name))[:64]

    def spec(self) -> dict:
        schema = self.schema if isinstance(self.schema, dict) and self.schema.get("type") == "object" \
            else {"type": "object", "properties": {}}
        desc = (self.description or self.name).strip()
        return {"type": "function", "function": {
            "name": self.full_name,
            "description": f"[{self.server}] " + (desc[:MAX_DESCRIPTION] + ("..." if len(desc) > MAX_DESCRIPTION else "")),
            "parameters": schema}}


@dataclass
class Server:
    name: str
    conf: dict
    transport: StdioTransport | HttpTransport | None = None
    tools: list[Tool] = field(default_factory=list)
    instructions: str = ""
    error: str = ""
    failed_at: float = 0.0
    _next_id: int = 0
    lock: threading.Lock = field(default_factory=threading.Lock)

    def start(self) -> None:
        c = self.conf
        if c.get("url"):
            self.transport = HttpTransport(c["url"], c.get("headers"))
        elif c.get("command"):
            try:
                self.transport = StdioTransport(c["command"], [str(a) for a in c.get("args", [])],
                                                {k: str(v) for k, v in (c.get("env") or {}).items()}, c.get("cwd"))
            except OSError as e:
                raise MCPError(f"couldn't start `{c['command']}` ({e})") from None
        else:
            raise MCPError("needs a \"command\" (a local program) or a \"url\"")
        init = self.request("initialize", {"protocolVersion": PROTOCOL, "capabilities": {},
                                           "clientInfo": {"name": "SmarkV", "version": "1"}}, START_TIMEOUT_S)
        self.instructions = str(init.get("instructions") or "")[:1000]
        self.notify("notifications/initialized")
        tools, cursor = [], None
        while True:
            r = self.request("tools/list", {"cursor": cursor} if cursor else {}, START_TIMEOUT_S)
            tools += r.get("tools", [])
            cursor = r.get("nextCursor")
            if not cursor:
                break
        self.tools = [Tool(self.name, t["name"], t.get("description", ""), t.get("inputSchema") or {})
                      for t in tools if t.get("name")]

    def notify(self, method: str, params: dict | None = None) -> None:
        self.transport.send({"jsonrpc": "2.0", "method": method, **({"params": params} if params else {})})

    def request(self, method: str, params: dict, timeout: float = CALL_TIMEOUT_S) -> dict:
        with self.lock:
            self._next_id += 1
            rid = self._next_id
            self.transport.send({"jsonrpc": "2.0", "id": rid, "method": method, "params": params})
            deadline = time.monotonic() + timeout
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    raise MCPError(f"{method} got no answer in {timeout:.0f} s")
                try:
                    msg = self.transport.receive(min(left, 1.0))
                except TimeoutError:
                    if isinstance(self.transport, HttpTransport):
                        raise MCPError(f"{method} got no answer") from None
                    continue
                if "method" in msg and "id" in msg:  # the server asks us something (roots, sampling...)
                    reply = {"roots": []} if msg["method"] == "roots/list" else None
                    self.transport.send({"jsonrpc": "2.0", "id": msg["id"], **(
                        {"result": reply} if reply is not None
                        else {"error": {"code": -32601, "message": "not supported by SmarkV"}})})
                    continue
                if msg.get("id") != rid:
                    continue  # a notification (progress, logs) or an old reply
                if "error" in msg:
                    e = msg["error"]
                    raise MCPError(f"{method}: {e.get('message', e)}")
                return msg.get("result") or {}

    def call(self, tool: str, args: dict) -> tuple[str, bool]:
        r = self.request("tools/call", {"name": tool, "arguments": args})
        parts = []
        for c in r.get("content", []):
            if c.get("type") == "text":
                parts.append(c.get("text", ""))
            elif c.get("type") == "resource":
                res = c.get("resource", {})
                parts.append(res.get("text") or f"(a resource: {res.get('uri', '')})")
            elif c.get("type") in ("image", "audio"):
                parts.append(f"({c['type']} returned, {c.get('mimeType', '')}: not shown)")
            elif c.get("type") == "resource_link":
                parts.append(f"(link: {c.get('uri', '')})")
        if not parts and r.get("structuredContent") is not None:
            parts.append(json.dumps(r["structuredContent"], ensure_ascii=False))
        text = "\n".join(parts).strip() or "(no output)"
        if len(text) > MAX_OUTPUT:
            text = text[:MAX_OUTPUT] + f"\n[... {len(text) - MAX_OUTPUT} more characters not shown]"
        return text, not r.get("isError", False)

    def close(self) -> None:
        if self.transport:
            self.transport.close()
        self.transport = None


# --- all servers --------------------------------------------------------------------------------------------------

class Manager:
    """Starts the configured servers on first use and keeps them running; maps tool names back to servers."""

    def __init__(self):
        self.servers: dict[str, Server] = {}
        self.lock = threading.Lock()
        self._conf_mtime = None

    def _sync(self) -> None:
        try:
            mtime = config_path().stat().st_mtime
        except OSError:
            mtime = None
        if mtime == self._conf_mtime:
            return
        self._conf_mtime = mtime
        try:
            conf = load_config()
        except MCPError:
            conf = {}
        for name in list(self.servers):
            if name not in conf or conf[name] != self.servers[name].conf:
                self.servers.pop(name).close()
        for name, c in conf.items():
            if name not in self.servers and c.get("enabled", True) is not False:
                self.servers[name] = Server(name, c)

    def connect(self) -> list[Server]:
        """Every enabled server, started (servers that fail are skipped and retried later)."""
        with self.lock:
            self._sync()
            out = []
            for s in self.servers.values():
                if s.transport is None:
                    if s.failed_at and time.monotonic() - s.failed_at < RETRY_AFTER_S:
                        continue
                    try:
                        s.start()
                        s.error, s.failed_at = "", 0.0
                    except (MCPError, OSError) as e:
                        s.close()
                        s.error, s.failed_at = str(e), time.monotonic()
                        continue
                out.append(s)
            return out

    def specs(self) -> list[dict]:
        return [t.spec() for s in self.connect() for t in s.tools]

    def hint(self) -> str:
        live = [s for s in self.servers.values() if s.transport is not None and s.tools]
        if not live:
            return ""
        parts = []
        for s in live:
            note = f" ({s.instructions[:300]})" if s.instructions else ""
            parts.append(f"{s.name}: {len(s.tools)} tools{note}")
        return ("You are connected to these MCP servers, whose tools (named mcp__<server>__<tool>) you can call: "
                + "; ".join(parts) + ". Use them when they fit the request. Tools that send, change or delete "
                "something outside this computer: only when the user asked for exactly that.")

    def find(self, full_name: str) -> tuple[Server, Tool] | None:
        for s in self.servers.values():
            for t in s.tools:
                if t.full_name == full_name:
                    return s, t
        return None

    def call(self, full_name: str, args: dict) -> tuple[str, bool]:
        hit = self.find(full_name)
        if hit is None:
            return f"No MCP tool named {full_name}.", False
        s, t = hit
        try:
            return s.call(t.name, args)
        except MCPError as e:
            if s.transport is not None and isinstance(s.transport, StdioTransport) and s.transport.proc.poll() is not None:
                s.close()  # it died: started again on the next answer
            return f"The MCP tool {t.name} failed: {e}", False

    def close(self) -> None:
        with self.lock:
            for s in self.servers.values():
                s.close()


_MANAGER: Manager | None = None


def manager() -> Manager:
    global _MANAGER
    if _MANAGER is None:
        import atexit

        _MANAGER = Manager()
        atexit.register(_MANAGER.close)  # server programs stop with SmarkV
    return _MANAGER


def is_mcp_tool(name: str) -> bool:
    return name.startswith(PREFIX)
