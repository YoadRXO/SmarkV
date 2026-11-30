"""Chat orchestration with a fake engine (no real model needed)."""

import json

from fastapi.testclient import TestClient

from smarkv.engine import chat
from smarkv.engine.governor import GovernorError
from smarkv.models import catalog


class FakeServer:
    running = True

    def __init__(self):
        self.calls = []

    def stream(self, msgs, *, thinking, max_tokens, temperature, top_p=0.95):
        self.calls.append(("stream", thinking, msgs[-1]["content"][:40]))
        if thinking:
            yield {"type": "thinking", "text": "hmm..."}
        yield {"type": "content", "text": "Hello"}
        yield {"type": "content", "text": " world"}
        yield {"type": "timings", "predicted_n": 2, "predicted_per_second": 50.0,
               "draft_n": 10, "draft_n_accepted": 7}

    def chat(self, msgs, *, thinking, max_tokens, temperature, top_p=0.95, seed=None):
        self.calls.append(("chat", thinking, seed))
        return {"content": f"answer {seed}", "reasoning": "thought", "timings": {"predicted_n": 100}}


class FakeGov:
    def __init__(self, fail=False):
        self.server = FakeServer()
        self.model = None
        self.busy = 0
        self.fail = fail
        self.touched = False

    def model_for(self, level):
        if self.fail:
            raise GovernorError("No model installed. Run `smarkv setup` first.")
        return catalog.get("brain-moe"), level

    def ensure(self, model):
        self.model = model
        return self.server

    def touch(self):
        self.touched = True


def events(gov, text, level="auto"):
    return list(chat.run(gov, [{"role": "user", "content": text}], level))


def test_normal_flow():
    gov = FakeGov()
    evs = events(gov, "Write a short poem about the sea and the moon tonight")
    kinds = [e["type"] for e in evs]
    assert kinds[0] == "decision" and evs[0]["level"] == "normal"
    assert "".join(e["text"] for e in evs if e["type"] == "content") == "Hello world"
    stats = evs[-1]
    assert stats["type"] == "stats" and stats["tokens_per_sec"] == 50.0 and stats["draft_accept"] == 0.7
    assert gov.busy == 0 and gov.touched


def test_system_prompt_added_once():
    gov = FakeGov()
    list(chat.run(gov, [{"role": "user", "content": "hi"}], "normal"))
    msgs = chat._with_system([{"role": "user", "content": "x"}])
    assert msgs[0]["role"] == "system"
    assert chat._with_system(msgs) == msgs


def test_deep_thinks():
    gov = FakeGov()
    evs = events(gov, "anything", level="deep")
    assert any(e["type"] == "thinking" for e in evs)
    assert gov.server.calls[0] == ("stream", True, "anything")


def test_max_runs_parallel_attempts_then_judges():
    gov = FakeGov()
    evs = events(gov, "anything", level="max")
    chats = [c for c in gov.server.calls if c[0] == "chat"]
    assert sorted(c[2] for c in chats) == [1000, 1001], "two attempts with different seeds"
    assert gov.server.calls[-1][0] == "stream" and gov.server.calls[-1][1] is False, "judge streams without thinking"
    thinking = "".join(e["text"] for e in evs if e["type"] == "thinking")
    assert "Attempt 1" in thinking and "Attempt 2" in thinking
    assert evs[-1]["tokens"] == 2 + 200


def test_error_is_reported_not_raised():
    gov = FakeGov(fail=True)
    evs = events(gov, "hi")
    assert evs[-1]["type"] == "error" and "smarkv setup" in evs[-1]["text"]
    assert gov.busy == 0


def test_web_chat_endpoint(monkeypatch):
    from smarkv.web import app as web

    fake = FakeGov()
    fake.stats = lambda: None
    with TestClient(web.app) as client:
        monkeypatch.setattr(web, "gov", fake)
        r = client.post("/api/chat", json={"messages": [{"role": "user", "content": "hi"}], "level": "normal"})
        assert r.status_code == 200
        evs = [json.loads(l[6:]) for l in r.text.split("\n\n") if l.startswith("data: ")]
        assert evs[-1]["type"] == "done"
        assert "".join(e.get("text", "") for e in evs if e["type"] == "content") == "Hello world"
        assert client.get("/").status_code == 200
        bad = client.post("/api/chat", json={"messages": [], "level": "normal"})
        assert bad.status_code == 422


def test_web_chat_disconnect_releases_lock(monkeypatch):
    """A browser that leaves mid-answer must not block the next question forever."""
    import threading
    import time

    from smarkv.web import app as web

    class EndlessServer(FakeServer):
        closed = threading.Event()

        def stream(self, msgs, **kw):
            try:
                while True:
                    time.sleep(0.01)
                    yield {"type": "content", "text": "x"}
            finally:
                EndlessServer.closed.set()  # the stream to the engine was shut

    fake = FakeGov()
    fake.server = EndlessServer()
    fake.stats = lambda: None
    with TestClient(web.app) as client:
        monkeypatch.setattr(web, "gov", fake)
        body = {"messages": [{"role": "user", "content": "long story"}], "level": "normal"}
        with client.stream("POST", "/api/chat", json=body) as r:
            for line in r.iter_lines():
                if '"content"' in line:
                    break  # leave mid-answer
        assert EndlessServer.closed.wait(5), "engine stream kept running after disconnect"
        assert web.chat_lock.acquire(timeout=5), "chat lock still held after disconnect"
        web.chat_lock.release()
