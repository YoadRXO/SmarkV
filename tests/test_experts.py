"""Phase 4: router, sandboxed Python, tool loop, escalation, vision routing."""

import json
import os

import pytest
from fastapi.testclient import TestClient
from test_chat_flow import FakeGov, FakeServer

from smarkv.engine import chat, router
from smarkv.models import catalog
from smarkv.tools import sandbox

IMG = "data:image/png;base64,iVBORw0KGgo="

# --- router -----------------------------------------------------------------------------------


@pytest.mark.parametrize("text,domain", [
    ("what is 17*23?", "math"),
    ("solve x^2 - 5x + 6 = 0", "math"),
    ("מה ההסתברות לקבל 6 פעמיים?", "math"),
    ("write a python function that reverses a list", "code"),
    ("```js\nconst a = 1;\n```\nwhy does this fail?", "code"),
    ("תכתוב פונקציה שממיינת רשימה", "code"),
    ("tell me about the history of Rome", "general"),
    ("hi", "general"),
])
def test_route_domains(text, domain):
    assert router.route([{"role": "user", "content": text}]).domain == domain


def test_images_go_to_vision_and_text_of_parts():
    msgs = [{"role": "user", "content": [{"type": "text", "text": "what is this?"},
                                         {"type": "image_url", "image_url": {"url": IMG}}]}]
    assert router.route(msgs).domain == "vision"
    assert router.text_of(msgs[0]["content"]) == "what is this?"


# --- sandbox ----------------------------------------------------------------------------------


def test_sandbox_computes_and_blocks(tmp_path):
    r = sandbox.run_python("import sympy\nprint(sympy.isprime(97), sum(range(10)))")
    assert r.ok and r.stdout.strip() == "True 45"
    target = tmp_path / "x.txt"
    r = sandbox.run_python(f"open({str(target)!r}, 'w').write('x')")
    assert not r.ok and "blocked" in r.stderr and not target.exists()
    r = sandbox.run_python("import subprocess; subprocess.run(['true'])")
    assert not r.ok and "blocked" in r.stderr
    r = sandbox.run_python("import os; print(sorted(os.environ))")
    assert r.stdout.strip() == "[]", "no secrets from the app's environment"
    r = sandbox.run_python("while True: pass", timeout=2)
    assert r.timed_out and "2s" in r.for_model()
    assert sandbox.run_python("x = 1").for_model() == "[no output - use print() to show results]"
    assert sandbox.run_python("from sympy import isprime\nisprime(2**61 - 1)").stdout.strip() == "True"
    assert sandbox.run_python("print('a')\nNone").stdout == "a\n", "a final None isn't printed"


# --- tool loop --------------------------------------------------------------------------------


class ToolServer(FakeServer):
    """Calls run_python once, then answers with what it got back."""

    def __init__(self, code="print(6*7)"):
        super().__init__()
        self.code, self.rounds = code, []

    def stream(self, msgs, *, thinking, max_tokens, temperature, top_p=0.95, seed=None, tools=None):
        self.rounds.append({"tools": bool(tools), "last": msgs[-1]})
        if msgs[-1]["role"] != "tool" and tools:
            yield {"type": "content", "text": "Let me compute. "}
            yield {"type": "tool_call", "id": "c1", "name": "run_python", "arguments": json.dumps({"code": self.code})}
        else:
            yield {"type": "content", "text": f"The answer is {msgs[-1]['content'].strip()}."}
        yield {"type": "timings", "predicted_n": 5, "predicted_per_second": 20.0}


def test_math_question_runs_python_and_answers_with_result():
    gov = FakeGov()
    gov.server = ToolServer()
    evs = list(chat.run(gov, [{"role": "user", "content": "what is 6*7?"}], "normal"))
    assert evs[0]["domain"] == "math"
    tool = next(e for e in evs if e["type"] == "tool")
    assert tool["ok"] and tool["output"] == "42" and tool["code"] == "print(6*7)"
    answer = "".join(e["text"] for e in evs if e["type"] == "content")
    assert answer == "Let me compute. The answer is 42."
    assert gov.server.rounds[1]["last"] == {"role": "tool", "tool_call_id": "c1", "content": "42"}
    assert gov.server.rounds[0]["tools"] and gov.server.rounds[1]["tools"], "tools offered while rounds remain"


def test_tool_rounds_are_capped():
    class Loop(ToolServer):
        def stream(self, msgs, *, tools=None, **kw):
            self.rounds.append(bool(tools))
            if tools:  # a different program every round: not a repeat, so only the round cap stops it
                n = len(self.rounds)
                yield {"type": "tool_call", "id": "", "name": "run_python", "arguments": f'{{"code": "print({n})"}}'}
            else:
                yield {"type": "content", "text": "done"}
    gov = FakeGov()
    gov.server = Loop()
    evs = list(chat.run(gov, [{"role": "user", "content": "compute 2+2"}], "normal"))
    assert gov.server.rounds == [True] * chat.MAX_TOOL_ROUNDS + [False]
    assert evs[-1]["type"] == "stats"


def test_the_same_call_again_and_again_is_stopped():
    class Same(ToolServer):
        def stream(self, msgs, *, tools=None, **kw):
            self.rounds.append(bool(tools))
            if tools:
                yield {"type": "tool_call", "id": "", "name": "run_python", "arguments": '{"code": "print(1)"}'}
            else:
                yield {"type": "content", "text": "done"}
    gov = FakeGov()
    gov.server = Same()
    evs = list(chat.run(gov, [{"role": "user", "content": "compute 2+2"}], "normal"))
    assert gov.server.rounds == [True] * 4 + [False], "run once, 3 repeats answered from memory, then it must answer"
    labels = [e.get("label") for e in evs if e["type"] == "tool"]
    assert labels.count("Same as before: not repeated") == 3


def test_bad_tool_calls_are_answered_not_crashed():
    assert chat._run_tool({"name": "rm_rf", "arguments": "{}"})["output"].startswith("Unknown tool")
    assert "not valid JSON" in chat._run_tool({"name": "run_python", "arguments": "{oops"})["output"]


# --- escalation -------------------------------------------------------------------------------


class EscalatingGov(FakeGov):
    def __init__(self, first_reply):
        super().__init__()
        self.first_reply = first_reply
        self.loaded = []
        outer = self

        class S(FakeServer):
            def stream(self, msgs, *, thinking, **kw):
                outer.loaded.append(("stream", outer.model.id, thinking))
                if outer.model.id == "fast-4b":
                    for piece in outer.first_reply:
                        yield {"type": "content", "text": piece}
                else:
                    yield {"type": "thinking", "text": "hmm"}
                    yield {"type": "content", "text": "careful answer"}
                yield {"type": "timings", "predicted_n": 3}
        self.server = S()

    def model_for(self, level):
        return catalog.get("fast-4b" if level.role == "instant" else "brain-moe"), level

    def ensure(self, model, **kw):
        self.model = model
        return self.server


def test_fast_model_can_hand_over_to_the_brain():
    gov = EscalatingGov(["[ESC", "ALATE", "]"])
    evs = list(chat.run(gov, [{"role": "user", "content": "hey there"}]))
    assert any(e["type"] == "escalate" for e in evs)
    assert "".join(e["text"] for e in evs if e["type"] == "content") == "careful answer", "nothing of [ESCALATE] shown"
    assert gov.loaded[-1] == ("stream", "brain-moe", True)


def test_normal_fast_answer_is_not_held_back():
    gov = EscalatingGov(["[1] Hello", " there"])
    evs = list(chat.run(gov, [{"role": "user", "content": "hey there"}]))
    assert not any(e["type"] == "escalate" for e in evs)
    assert "".join(e["text"] for e in evs if e["type"] == "content") == "[1] Hello there"


def test_chosen_instant_never_escalates():
    gov = EscalatingGov(["[ESCALATE]"])
    evs = list(chat.run(gov, [{"role": "user", "content": "hey there"}], "instant"))
    assert not any(e["type"] == "escalate" for e in evs)


# --- vision -----------------------------------------------------------------------------------


def test_image_without_vision_model_explains_how_to_get_it():
    gov = FakeGov()
    gov.installed = lambda role: None
    evs = list(chat.run(gov, [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMG}}]}]))
    assert evs[0]["domain"] == "vision" and "vision-4b" in evs[-1]["text"]


def test_vision_model_answers_images():
    gov = FakeGov()
    gov.installed = lambda role: catalog.get("vision-4b") if role == "vision" else None
    seen = []
    gov.ensure = lambda model, **kw: seen.append(model.id) or gov.server
    msgs = [{"role": "user", "content": [{"type": "text", "text": "what?"}, {"type": "image_url", "image_url": {"url": IMG}}]}]
    evs = list(chat.run(gov, msgs, "max"))
    assert seen == ["vision-4b"] and evs[-1]["type"] == "stats"
    assert gov.server.calls[-1][1] is False, "vision answers without thinking"


def test_vision_launch_adds_projector():
    from conftest import make_hw

    from smarkv import config
    from smarkv.engine import launch
    a = launch.plan_for(catalog.get("vision-4b"), make_hw(), config.Config()).args(1)
    assert a[a.index("--mmproj") + 1].endswith("mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf")
    assert catalog.get("vision-4b").total_bytes > catalog.get("vision-4b").size_bytes


def test_web_accepts_inline_images_only(monkeypatch):
    from smarkv.web import app as web
    fake = FakeGov()
    fake.stats = lambda: None
    fake.installed = lambda role: catalog.get("vision-4b") if role == "vision" else None
    with TestClient(web.app) as client:
        monkeypatch.setattr(web, "gov", fake)
        ok = client.post("/api/chat", json={"messages": [{"role": "user", "content": [
            {"type": "text", "text": "what is it"}, {"type": "image_url", "image_url": {"url": IMG}}]}]})
        assert ok.status_code == 200 and '"vision"' in ok.text
        bad = client.post("/api/chat", json={"messages": [{"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "http://example.com/x.png"}}]}]})
        assert bad.status_code == 422, "the engine must never be told to fetch a URL"
        many = [{"type": "image_url", "image_url": {"url": IMG}}] * 9
        assert client.post("/api/chat", json={"messages": [{"role": "user", "content": many}]}).status_code == 413


def test_store_handles_multi_file_models(tmp_path):
    from smarkv.models import store
    m = catalog.get("vision-4b")
    d = tmp_path / m.id
    d.mkdir()
    (d / m.file).write_bytes(b"x")
    (d / ".verified").write_text(json.dumps({"sha256": m.sha256}))
    assert not store.is_installed(tmp_path, m), "projector missing -> not installed"
    (d / m.extra_files[0]["file"]).write_bytes(b"x")
    assert store.is_installed(tmp_path, m)
    assert os.path.basename(store._all_files(m)[1][0]) == m.extra_files[0]["file"]
    assert m.revision in store._all_files(m)[1][0], "projector pinned to the same revision"


def test_problem_in_a_picture_is_read_first_then_solved_with_python():
    gov = FakeGov()
    gov.installed = lambda role: catalog.get("brain-gemma4") if role == "brain" else None
    sent = {}

    def stream(msgs, *, thinking, tools=None, **kw):
        sent.update(thinking=thinking, tools=[t["function"]["name"] for t in tools or []], system=msgs[0]["content"])
        yield {"type": "content", "text": "Vx = 12.35 V"}
    gov.server.stream = stream
    msgs = [{"role": "user", "content": [{"type": "text", "text": "פתור את המעגל"},
                                         {"type": "image_url", "image_url": {"url": IMG}}]}]
    evs = list(chat.run(gov, msgs))
    assert evs[0]["level"] == "normal" and sent["thinking"] is False, "no thinking loop: a fixed method instead"
    assert sent["tools"] == ["run_python"], "Python, and no file searching: the picture is already here"
    assert "What I see in the picture" in sent["system"] and "Never solve a system by hand" in sent["system"]
