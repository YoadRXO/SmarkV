"""SmarkV's MCP client against a real (tiny) stdio MCP server program."""

import json
import sys
import textwrap

from smarkv.tools import mcp

SERVER = textwrap.dedent('''
    import json, sys
    TOOLS = [{"name": "add", "description": "Add two numbers", "inputSchema": {"type": "object",
              "properties": {"a": {"type": "number"}, "b": {"type": "number"}}, "required": ["a", "b"]}},
             {"name": "fail", "description": "Always fails", "inputSchema": {"type": "object", "properties": {}}}]
    print("a log line on stdout that is not JSON", flush=True)
    for line in sys.stdin:
        m = json.loads(line)
        if "id" not in m:
            continue
        meth, rid = m["method"], m["id"]
        if meth == "initialize":
            r = {"protocolVersion": m["params"]["protocolVersion"], "capabilities": {"tools": {}},
                 "serverInfo": {"name": "calc", "version": "1"}, "instructions": "A calculator."}
        elif meth == "tools/list":
            if "cursor" not in m.get("params", {}):
                r = {"tools": TOOLS[:1], "nextCursor": "p2"}
            else:
                r = {"tools": TOOLS[1:]}
        elif meth == "tools/call":
            p = m["params"]
            if p["name"] == "add":
                print(json.dumps({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}), flush=True)
                r = {"content": [{"type": "text", "text": str(p["arguments"]["a"] + p["arguments"]["b"])}]}
            else:
                r = {"content": [{"type": "text", "text": "it broke"}], "isError": True}
        else:
            print(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "no"}}), flush=True)
            continue
        print(json.dumps({"jsonrpc": "2.0", "id": rid, "result": r}), flush=True)
''')


def _setup(tmp_path, monkeypatch, servers):
    monkeypatch.setenv("SMARKV_HOME", str(tmp_path))
    script = tmp_path / "calc_server.py"
    script.write_text(SERVER)
    conf = {k: ({"command": sys.executable, "args": [str(script)]} if v is None else v) for k, v in servers.items()}
    mcp.save_config(conf)
    return mcp.Manager()


def test_connects_lists_and_calls_tools(tmp_path, monkeypatch):
    m = _setup(tmp_path, monkeypatch, {"calc": None})
    try:
        specs = m.specs()
        names = [s["function"]["name"] for s in specs]
        assert names == ["mcp__calc__add", "mcp__calc__fail"], "both pages of tools/list"
        assert specs[0]["function"]["description"].startswith("[calc] Add")
        assert "calc: 2 tools (A calculator.)" in m.hint()
        assert m.call("mcp__calc__add", {"a": 2, "b": 40}) == ("42", True)
        text, ok = m.call("mcp__calc__fail", {})
        assert not ok and text == "it broke"
        assert m.call("mcp__calc__nope", {})[1] is False
        assert m.specs() == specs, "kept running, not started again"
    finally:
        m.close()


def test_a_broken_server_is_skipped(tmp_path, monkeypatch):
    m = _setup(tmp_path, monkeypatch, {"calc": None, "broken": {"command": "/no/such/program"},
                                        "off": {"command": "x", "enabled": False}, "empty": {}})
    try:
        names = [s["function"]["name"] for s in m.specs()]
        assert names == ["mcp__calc__add", "mcp__calc__fail"]
        assert "couldn't start" in m.servers["broken"].error
        assert "off" not in m.servers
    finally:
        m.close()


def test_config_changes_are_picked_up(tmp_path, monkeypatch):
    m = _setup(tmp_path, monkeypatch, {"calc": None})
    try:
        assert len(m.specs()) == 2
        import os, time
        mcp.save_config({})
        os.utime(mcp.config_path(), (time.time() + 5, time.time() + 5))
        assert m.specs() == []
    finally:
        m.close()


def test_tool_names_are_safe():
    t = mcp.Tool("my server", "get.issue/v2", "", {})
    assert t.full_name == "mcp__my_server__get_issue_v2"
    assert t.spec()["function"]["parameters"] == {"type": "object", "properties": {}}
    assert len(mcp.Tool("s" * 50, "t" * 50, "", {}).full_name) <= 64


def test_write_and_edit_files_keep_backups(tmp_path, monkeypatch):
    from smarkv.tools import files

    monkeypatch.setenv("SMARKV_HOME", str(tmp_path / "smarkv-home"))
    monkeypatch.setattr(files, "roots", lambda: [tmp_path])
    f = tmp_path / "proj" / "main.py"
    assert files.write_file(str(f), "def f():\n    return 1\n")["ok"]
    assert not files.write_file(str(f), "x")["ok"], "no silent overwrite"
    r = files.edit_file(str(f), "return 1", "return 2")
    assert r["ok"] and f.read_text() == "def f():\n    return 2\n"
    assert any(b.read_text() == "def f():\n    return 1\n" for b in files.backups_dir().iterdir())
    assert not files.edit_file(str(f), "not there", "x")["ok"]
    assert not files.write_file("/etc/passwd-smarkv-test", "x")["ok"], "only the user's own folders"
    assert not files.write_file(str(tmp_path / "smarkv-home" / "x.py"), "x")["ok"], "never SmarkV's own data"


def test_code_files_keep_their_indentation(tmp_path):
    from smarkv.kb import extract

    f = tmp_path / "x.py"
    f.write_text("\n\ndef f(x):\n    if x:\n        return  1\r\n    return 0\n\n")
    assert extract.extract(f) == "def f(x):\n    if x:\n        return  1\n    return 0"
    h = tmp_path / "x.html"
    h.write_text("<p>a    b</p>")
    assert extract.extract(h) == "a b", "web pages are still tidied"


def test_the_brain_can_run_a_users_python_file(tmp_path, monkeypatch):
    import json as _json

    from smarkv.engine import chat
    from smarkv.tools import files

    monkeypatch.setattr(files, "roots", lambda: [tmp_path])
    f = tmp_path / "t.py"
    f.write_text("def add(a, b):\n    return a - b\n\nif __name__ == '__main__':\n    assert add(2, 3) == 5, 'add is wrong'\n")
    r = chat._run_tool({"name": "run_python", "arguments": _json.dumps({"code": "", "path": str(f)})})
    assert not r["ok"] and "add is wrong" in r["output"] and r["label"] == "Ran t.py: it failed"
    f.write_text(f.read_text().replace("a - b", "a + b"))
    r = chat._run_tool({"name": "run_python", "arguments": _json.dumps({"code": "print(add(1, 1))", "path": str(f)})})
    assert r["ok"] and "2" in r["output"]
    r = chat._run_tool({"name": "run_python", "arguments": _json.dumps({"code": "", "path": "/etc/hostname.py"})})
    assert not r["ok"]


def test_running_an_unchanged_failing_file_again_gets_a_nudge(tmp_path, monkeypatch):
    import json as _json

    from smarkv.engine import chat
    from smarkv.tools import files

    monkeypatch.setattr(files, "roots", lambda: [tmp_path])
    f = tmp_path / "t.py"
    f.write_text("assert 1 == 2, 'wrong'\n")
    call = {"name": "run_python", "arguments": _json.dumps({"code": "", "path": str(f)})}
    runs = {}
    r = chat._run_tool(call)
    assert chat._stuck_note(call, r, runs) == "", "the first run is fine"
    assert "edit_file" in chat._stuck_note(call, chat._run_tool(call), runs), "same file, same failure: nudge"
    f.write_text("assert 1 == 2, 'still wrong'\n")
    assert chat._stuck_note(call, chat._run_tool(call), runs) == "", "it changed the file: no nudge"


def test_smarkv_catches_removed_tests_and_pasted_copies(tmp_path, monkeypatch):
    from smarkv.engine import chat
    from smarkv.tools import files

    monkeypatch.setattr(files, "roots", lambda: [tmp_path])
    f = tmp_path / "m.py"
    original = ("def add(a, b):\n    return a - b\n\nif __name__ == '__main__':\n"
                "    assert add(2, 3) == 5\n    assert add(0, 0) == 0\n    print('ok')\n")
    f.write_text(original.replace("a - b", "a + b"))
    assert chat._check_edited({str(f)}, {str(f): original}) == [("m.py", True, "its 2 assert checks pass")]
    f.write_text("def add(a, b):\n    return a - b\n\nif __name__ == '__main__':\n    pass  # fixed the test\n")
    (name, ok, why), = chat._check_edited({str(f)}, {str(f): original})
    assert not ok and "2 of its 2 assert checks are gone" in why and "assert add(2, 3) == 5" in why
    f.write_text(original.replace("a - b", "a + b").replace("if __name__", "def add(a, b):\n    return 0\n\nif __name__"))
    (name, ok, why), = chat._check_edited({str(f)}, {str(f): original})
    assert not ok and "defined twice" in why and "add" in why


def test_long_tool_conversations_are_shortened_oldest_first():
    from smarkv.engine import chat

    msgs = [{"role": "system", "content": "s"}, {"role": "user", "content": "fix it"}]
    for k in range(10):
        msgs += [{"role": "assistant", "content": "", "tool_calls": [
                     {"id": str(k), "type": "function", "function": {"name": "open_file", "arguments": "{}"}}]},
                 {"role": "tool", "tool_call_id": str(k), "content": f"file copy {k} " + "x" * 6000}]
    out = chat._compact(msgs, budget=30000)
    tools = [m["content"] for m in out if m["role"] == "tool"]
    assert all(len(t) > 6000 for t in tools[-chat.KEEP_FULL:]), "the newest results stay whole"
    assert "shortened" in tools[0] and len(tools[0]) < 500, "the oldest are shortened first"
    assert sum(len(m["content"]) for m in out) <= 30000
    assert chat._compact(msgs[:4]) == msgs[:4], "short conversations are untouched"
