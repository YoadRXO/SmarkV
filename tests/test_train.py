"""Training: example making, answer masking, adapter registry, personal-model wiring (no torch needed)."""

import json
from pathlib import Path

import pytest

from smarkv.engine import chat, launch
from smarkv.engine.server import LaunchPlan
from smarkv.kb.store import KnowledgeBase
from smarkv.train import data as train_data
from smarkv.train import env
from smarkv.train import personal
from smarkv.train import trainer_script

# --- examples ---------------------------------------------------------------------------


def test_parse_pairs_tolerates_chatter_and_fences():
    reply = 'Sure!\n```json\n[{"q": "What is X?", "a": "X is a tool."}, {"q": "", "a": "dropped"}, 5]\n```'
    assert train_data.parse_pairs(reply) == [("What is X?", "X is a tool.")]
    assert train_data.parse_pairs("no json here") == []
    assert train_data.parse_pairs("[not valid json]") == []


def test_pick_passages_spreads_over_files(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    long = "word " * 60
    kb.add("a.md", "h1", 1, "t", [f"A{i} {long}" for i in range(10)], [[1.0]] * 10, "emb")
    kb.add("b.md", "h2", 1, "t", [f"B{i} {long}" for i in range(2)] + ["too short"], [[1.0]] * 3, "emb")
    picked = train_data.pick_passages(kb, None, 4)
    assert len(picked) == 4 and sum(n == "b.md" for n, _ in picked) == 2, "small file not drowned out"
    assert all(len(t) >= train_data.MIN_PASSAGE_CHARS for _, t in picked)
    only_a = train_data.pick_passages(kb, [kb.files()[-1].id], 50)
    assert {n for n, _ in only_a} == {"a.md"} and len(only_a) == 10


def test_generate_writes_unique_examples(tmp_path):
    class Writer:
        def chat(self, msgs, **kw):
            return {"content": '[{"q": "Who leads it?", "a": "Dana leads it."}, '
                               '{"q": "who leads it?", "a": "duplicate"}]'}
    out = tmp_path / "d.jsonl"
    evs = list(train_data.generate(Writer(), [("f", "x" * 300)] * 3, out))
    assert evs[-1] == {"event": "data_done", "examples": 1, "file": str(out), "seconds": evs[-1]["seconds"]}
    ex = json.loads(out.read_text().splitlines()[0])["messages"]
    assert [m["role"] for m in ex] == ["system", "user", "assistant"]
    assert ex[0]["content"].startswith(chat.SYSTEM_PROMPT)
    assert train_data.count_examples(out) == 1


def test_count_examples_rejects_broken_files(tmp_path):
    p = tmp_path / "x.jsonl"
    p.write_text('{"messages": [{"role": "user", "content": "hi"}]}\n')
    with pytest.raises(ValueError):
        train_data.count_examples(p)


# --- answer masking (the part that decides what the model learns) -----------------------------


class QwenLikeTokenizer:
    """Character-level stand-in for the Qwen tokenizer + chat template, including its quirk of
    rendering the LAST assistant turn with an empty <think></think> block."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        out = ""
        for i, m in enumerate(msgs):
            body = m["content"]
            if m["role"] == "assistant" and i == len(msgs) - 1:
                body = "<think>\n\n</think>\n\n" + body
            out += f"<|im_start|>{m['role']}\n{body}<|im_end|>\n"
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids):
        return "".join(chr(i) for i in ids)


def test_only_answers_are_learned_in_the_inference_format():
    tok = QwenLikeTokenizer()
    msgs = [{"role": "system", "content": "S"}, {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"}, {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"}]
    ids, labels = trainer_script.tokenize(tok, msgs, 10_000)
    assert len(ids) == len(labels)
    learned = tok.decode([t for t in labels if t != -100])
    assert learned == "A1<|im_end|>\nA2<|im_end|>\n", "no <think> block, no headers, no questions"
    assert tok.decode(ids).endswith("<|im_start|>user\nQ2<|im_end|>\n<|im_start|>assistant\nA2<|im_end|>\n")


class GemmaLikeTokenizer(QwenLikeTokenizer):
    """Gemma 4's format: <|turn>role ... <turn|>, and the model's turn is called "model"."""

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=False):
        out = "<bos>"
        for m in msgs:
            role = "model" if m["role"] == "assistant" else m["role"]
            out += f"<|turn>{role}\n{m['content']}<turn|>\n"
        return out + ("<|turn>model\n" if add_generation_prompt else "")


def test_end_of_turn_comes_from_each_models_template():
    assert trainer_script.end_of_turn(QwenLikeTokenizer()) == "<|im_end|>\n"
    assert trainer_script.end_of_turn(GemmaLikeTokenizer()) == "<turn|>\n"
    tok = GemmaLikeTokenizer()
    ids, labels = trainer_script.tokenize(tok, [{"role": "user", "content": "Q"},
                                                {"role": "assistant", "content": "A"}], 1000)
    assert tok.decode([t for t in labels if t != -100]) == "A<turn|>\n"


def test_examples_without_answers_are_skipped():
    assert trainer_script.tokenize(QwenLikeTokenizer(), [{"role": "user", "content": "Q"}], 100) is None


# --- registry -----------------------------------------------------------------------------


def _fake_adapter(name: str) -> personal.Adapter:
    f = personal.adapters_dir() / f"{name}.gguf"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_bytes(b"GGUF")
    return personal.Adapter(name=name, file=str(f), created=1.0, examples=10, eval_before=2.0, eval_after=0.5)


def test_registry_activate_remove():
    assert personal.active() is None
    personal.register(_fake_adapter("p1"))
    personal.register(_fake_adapter("p2"))
    assert personal.active().name == "p2"
    personal.activate("p1")
    assert personal.active().name == "p1"
    with pytest.raises(KeyError):
        personal.activate("nope")
    assert personal.remove("p1") and personal.active() is None
    assert not Path(personal.adapters_dir() / "p1.gguf").exists()
    assert [a.name for a in personal.list_adapters()] == ["p2"]
    personal.activate(None)
    assert personal.active() is None


def test_missing_adapter_file_is_not_active():
    a = _fake_adapter("gone")
    personal.register(a)
    Path(a.file).unlink()
    assert personal.active() is None


# --- personal model in chat -------------------------------------------------------------------


def test_lora_flag_in_launch_plan():
    from conftest import make_hw

    from smarkv import config
    from smarkv.models import catalog
    plan = launch.plan_for(catalog.get(env.BASE_MODEL_ID), make_hw(), config.Config(), lora=Path("/a.gguf"))
    a = plan.args(1)
    assert a[a.index("--lora") + 1] == "/a.gguf"
    assert "--lora" not in LaunchPlan(model_path=Path("/m")).args(1)


def test_chat_personal_needs_a_trained_model():
    from test_chat_flow import FakeGov
    evs = list(chat.run(FakeGov(), [{"role": "user", "content": "hi"}], personal=True))
    assert evs[-1]["type"] == "error" and "personal model" in evs[-1]["text"]


def test_chat_personal_loads_fast_model_with_adapter():
    from test_chat_flow import FakeGov

    from smarkv.models import catalog
    personal.register(_fake_adapter("p1"))
    gov = FakeGov()
    gov.installed = lambda role: catalog.get(env.BASE_MODEL_ID)
    seen = {}

    def ensure(model, lora=None):
        seen.update(model=model.id, lora=lora)
        return gov.server
    gov.ensure = ensure
    evs = list(chat.run(gov, [{"role": "user", "content": "hi"}], level_choice="max", personal=True))
    assert seen == {"model": env.BASE_MODEL_ID, "lora": Path(personal.active().file)}
    assert evs[0]["reasons"] == ["what SmarkV learned from your files"] and evs[0]["level"] == "normal", "no Max"
    assert any(e["type"] == "model" and e["id"] == "personal" for e in evs)


def test_learned_model_answers_only_questions_about_the_files(monkeypatch):
    """The trained small model is used when the question matches the user's files; the brain answers the rest."""
    from test_chat_flow import FakeGov

    from smarkv.kb import index as kb_index
    from smarkv.kb.store import Hit
    from smarkv.models import catalog
    personal.register(_fake_adapter("p1"))
    gov = FakeGov()
    gov.installed = lambda role: catalog.get(env.BASE_MODEL_ID)
    seen = []
    gov.ensure = lambda model, lora=None: (seen.append(lora), gov.server)[1]
    gov.embedder = None  # the search itself is faked below
    hits = []
    monkeypatch.setattr(kb_index, "search", lambda kb, emb, q: list(hits))
    kb = object()
    list(chat.run(gov, [{"role": "user", "content": "tell me a joke"}], personal=True, kb=kb))
    assert seen[-1] is None, "not about the files: no adapter"
    hits.append(Hit(chunk_id=1, file_id=1, file_name="bio.md", idx=0, text="Mitosis makes two cells.", similarity=0.8, score=1.0))
    evs = list(chat.run(gov, [{"role": "user", "content": "what does mitosis make?"}], personal=True, kb=kb))
    assert Path(personal.active().file) in seen[1:], f"about the files: the learned model {seen}"
    assert any(e["type"] == "sources" for e in evs), "and the passage is shown"


# --- the pipeline with a fake trainer ------------------------------------------------------------


def test_pipeline_with_own_data_trains_converts_and_activates(monkeypatch, tmp_path):
    from test_chat_flow import FakeGov

    from smarkv.train import env

    monkeypatch.setattr(env, "status", lambda: env.Status(True, True, True))
    trained = {}

    def fake_train(data, out, **kw):
        trained["examples"] = train_data.count_examples(data)
        yield {"event": "step", "step": 1, "steps": 1, "loss": 1.0}
        yield {"event": "done", "eval_before": 2.5, "eval_after": 0.7}
    monkeypatch.setattr(env, "train", fake_train)
    monkeypatch.setattr(env, "convert", lambda adapter, out: out.write_bytes(b"GGUF") or out)

    data = tmp_path / "mine.jsonl"
    data.write_text("".join(json.dumps(train_data.example(f"q{i}", f"a{i}")) + "\n" for i in range(10)))
    gov = FakeGov()
    gov.unload = lambda: None
    gov.lock = __import__("threading").RLock()

    class Emb:
        def stop(self):
            pass
    gov.embedder = Emb()
    gov.media = Emb()
    gov.stop_voice = lambda: None
    evs = list(personal.run(gov, KnowledgeBase(tmp_path / "kb.db"), data_file=data))
    assert trained["examples"] == 10
    done = evs[-1]
    assert done["event"] == "trained" and done["eval_after"] == 0.7
    assert personal.active().name == done["name"]


def test_pipeline_refuses_too_few_examples(monkeypatch, tmp_path):
    from test_chat_flow import FakeGov

    from smarkv.train import env
    monkeypatch.setattr(env, "status", lambda: env.Status(True, True, True))
    data = tmp_path / "few.jsonl"
    data.write_text(json.dumps(train_data.example("q", "a")) + "\n")
    with pytest.raises(ValueError, match="Only 1"):
        list(personal.run(FakeGov(), KnowledgeBase(tmp_path / "kb.db"), data_file=data))


def test_web_train_job(monkeypatch, tmp_path):
    import time

    from fastapi.testclient import TestClient
    from test_chat_flow import FakeGov

    from smarkv.train import env
    from smarkv.web import app as web

    fake = FakeGov()
    fake.stats = lambda: None
    with TestClient(web.app) as client:
        monkeypatch.setattr(web, "gov", fake)
        monkeypatch.setattr(env, "status", lambda: env.Status(False, False, False))
        assert client.post("/api/train", json={}).status_code == 409  # not installed

        monkeypatch.setattr(env, "status", lambda: env.Status(True, True, True))
        assert "Add some files" in client.post("/api/train", json={}).json()["detail"]
        web.kb.add("f.md", "h", 1, "t", ["x"], [[1.0]], "emb")

        def fake_run(gov, kb, **kw):
            yield {"event": "data", "done": 1, "total": 2, "examples": 3}
            yield {"event": "step", "step": 1, "steps": 2, "loss": 1.5}
            a = _fake_adapter("p-web")
            personal.register(a)
            yield {"event": "trained", "name": a.name, "eval_before": 2.0, "eval_after": 0.5}
        monkeypatch.setattr(personal, "run", fake_run)
        assert client.post("/api/train", json={}).json() == {"ok": True}
        for _ in range(100):
            st = client.get("/api/train").json()
            if not st["job"]["running"]:
                break
            time.sleep(0.02)
        assert st["job"]["phase"] == "done" and st["active"] == "p-web"
        assert client.post("/api/train/use", json={"name": None}).json() == {"ok": True}
        assert client.get("/api/train").json()["active"] is None
        assert client.post("/api/train/use", json={"name": "nope"}).status_code == 404


def test_grounded_examples_look_like_file_search():
    plain = train_data.example("Q?", "A.")
    grounded = train_data.example("Q?", "A.", source=("notes.md", "The passage."))
    assert plain["messages"][0]["content"] == chat.SYSTEM_PROMPT and plain["messages"][2]["content"] == "A."
    assert "[1] (from notes.md)\nThe passage." in grounded["messages"][0]["content"]
    assert grounded["messages"][2]["content"] == "A. [1]"
    # identical framing to what chat sends at answer time
    from smarkv.kb.store import Hit
    live = chat._with_sources([{"role": "system", "content": chat.SYSTEM_PROMPT}],
                              [Hit(1, 1, "notes.md", 0, "The passage.", 0.9, 0.1)])
    assert live[0]["content"] == grounded["messages"][0]["content"]


def test_pairs_survive_hebrew_quotes():
    """Hebrew uses " inside words (ק"מ) and around names; an unescaped one must not throw away the whole reply."""
    from smarkv.train.data import parse_pairs
    reply = '```json\n[{"q": "מה המרחק לשמש?", "a": "בערך 150 מיליון ק"מ."},\n {"q": "למה מאדים נקרא "הכוכב האדום"?", "a": "בגלל תחמוצת הברזל שעל פניו."}]\n```'
    assert parse_pairs(reply) == [("מה המרחק לשמש?", 'בערך 150 מיליון ק"מ.'),
                                  ('למה מאדים נקרא "הכוכב האדום"?', "בגלל תחמוצת הברזל שעל פניו.")]
    assert parse_pairs('[{"q": "What is 2+2?", "a": "It is 4."}]') == [("What is 2+2?", "It is 4.")]
