"""Chat logs: every turn is written; problems go to their own file; turning them off works."""

import json

import pytest

from smarkv import config
from smarkv.engine import chatlog


def _events():
    return [{"type": "decision", "level": "deep", "auto": True, "reasons": ["hard"], "domain": "code"},
            {"type": "model", "id": "brain-gemma4"},
            {"type": "tool", "name": "run_python", "label": "Ran x.py: it failed", "ok": False, "code": "", "output": "boom"},
            {"type": "status", "text": "SmarkV stopped it: it kept second-guessing and starting over. Asking..."},
            {"type": "content", "text": "The answer "}, {"type": "content", "text": "is 42."},
            {"type": "stats", "tokens_per_sec": 15.5}]


def test_every_turn_is_logged_and_problems_listed(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARKV_HOME", str(tmp_path))
    r = chatlog.Recorder([{"role": "user", "content": "fix x.py"}], "auto", False)
    for ev in _events():
        r.observe(ev)
    r.finish()
    (rec,) = chatlog.recent()
    assert rec["question"] == "fix x.py" and rec["answer"] == "The answer is 42." and rec["model"] == "brain-gemma4"
    assert rec["decision"]["level"] == "deep" and rec["tokens_per_sec"] == 15.5
    assert rec["problems"] == ["loop stopped", "a tool step failed"]
    assert chatlog.recent(problems_only=True)[0]["question"] == "fix x.py"
    ok = chatlog.Recorder([{"role": "user", "content": "hi"}], "auto", False)
    ok.observe({"type": "content", "text": "Hello!"})
    ok.finish()
    assert len(chatlog.recent()) == 2 and len(chatlog.recent(problems_only=True)) == 1, "fine turns aren't problems"


def test_a_crash_is_logged(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARKV_HOME", str(tmp_path))
    r = chatlog.Recorder([{"role": "user", "content": [{"type": "text", "text": "what's this?"},
                                                       {"type": "image_url", "image_url": {"url": "data:..."}}]}],
                         "auto", False)
    r.finish(RuntimeError("engine died"))
    (rec,) = chatlog.recent(problems_only=True)
    assert rec["question"] == "what's this? [picture]" and "crash: RuntimeError: engine died" in rec["errors"]


def test_logs_can_be_turned_off(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARKV_HOME", str(tmp_path))
    config.save(config.set_value(config.load(), "chat_logs", "false"))
    r = chatlog.Recorder([{"role": "user", "content": "secret"}], "auto", False)
    r.finish()
    assert chatlog.recent() == []
    with pytest.raises(ValueError):
        config.set_value(config.load(), "chat_logs", "maybe")


def test_chat_run_writes_the_log(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARKV_HOME", str(tmp_path))
    from smarkv.engine import chat

    monkeypatch.setattr(chat, "_run", lambda *a: (e for e in [{"type": "content", "text": "hello"}]))
    assert [e["text"] for e in chat.run(None, [{"role": "user", "content": "hi"}])] == ["hello"]
    assert chatlog.recent()[0]["answer"] == "hello"
