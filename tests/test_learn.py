"""Phase 3: spaced repetition, the study store, generators and endpoints (fake model)."""

import json
import time

import pytest
from fastapi.testclient import TestClient

from smarkv.kb.store import KnowledgeBase
from smarkv.learn import make, service, srs
from smarkv.learn.store import LearnStore

NOW = 1_800_000_000.0
DAY = srs.DAY

# --- scheduling -------------------------------------------------------------------------------


def test_new_card_good_then_grows_by_ease():
    s = srs.schedule(srs.CardState(), srs.GOOD, NOW)
    assert s.interval == 1 and s.reps == 1 and s.due == NOW + DAY
    s = srs.schedule(s, srs.GOOD, s.due)
    assert s.interval == 6
    s = srs.schedule(s, srs.GOOD, s.due)
    assert s.interval == 15  # 6 * 2.5


def test_forgetting_relearns_soon_and_lowers_ease():
    s = srs.CardState(interval=15, ease=2.5, reps=3, due=NOW)
    f = srs.schedule(s, srs.AGAIN, NOW)
    assert f.due == NOW + srs.RELEARN_SECONDS and f.reps == 0 and f.lapses == 1 and f.ease == 2.3
    assert srs.schedule(srs.CardState(), srs.AGAIN, NOW).lapses == 0, "a new card can't lapse"


def test_easy_beats_good_beats_hard_and_ease_floor():
    s = srs.CardState(interval=10, ease=1.3, reps=4)
    hard, good, easy = (srs.schedule(s, r, NOW).interval for r in (srs.HARD, srs.GOOD, srs.EASY))
    assert hard < good < easy
    assert srs.schedule(s, srs.HARD, NOW).ease == srs.MIN_EASE
    with pytest.raises(ValueError):
        srs.schedule(s, 5, NOW)


def test_preview_labels():
    p = srs.preview(srs.CardState(), NOW)
    assert p == {1: "10m", 2: "1d", 3: "1d", 4: "4d"}
    assert srs.human_gap(400 * DAY) == "1.1y"


# --- store ------------------------------------------------------------------------------------


def test_due_review_and_stats(tmp_path):
    st = LearnStore(tmp_path / "l.db")
    assert st.add_cards(1, "bio.md", [("What is ATP?", "Energy carrier", "src"), ("Q2", "A2", "")], now=NOW) == 2
    assert st.add_cards(1, "bio.md", [("What is ATP?", "dup", "")], now=NOW) == 0, "same front skipped"
    due = st.due(NOW)
    assert [c.front for c in due] == ["What is ATP?", "Q2"]  # new cards, oldest first
    c = st.review(due[0].id, srs.GOOD, now=NOW)
    assert c.interval == 1
    st.review(due[1].id, srs.AGAIN, now=NOW)
    assert [x.front for x in st.due(NOW + 700)] == ["Q2"], "forgotten card back after 10 minutes"
    s = st.stats(NOW + 700)
    assert s["cards"] == 2 and s["new"] == 0 and s["due"] == 1 and s["reviewed_today"] == 2
    assert s["streak_days"] == 1 and s["forecast_7d"][0] == 1 and s["forecast_7d"][1] == 1
    assert s["files"][0]["cards"] == 2


def test_retention_counts_only_learned_cards(tmp_path):
    st = LearnStore(tmp_path / "l.db")
    st.add_cards(1, "f", [("a", "b", "")], now=NOW)
    cid = st.due(NOW)[0].id
    st.review(cid, srs.GOOD, now=NOW)            # first time: not a retention test
    st.review(cid, srs.AGAIN, now=NOW + DAY)     # learned, then forgotten
    st.review(cid, srs.GOOD, now=NOW + DAY + 700)  # relearning (reps was 0): not counted
    assert st.stats(NOW + DAY + 800)["retention_30d"] == 0.0


def test_streak_spans_days(tmp_path):
    st = LearnStore(tmp_path / "l.db")
    st.add_cards(1, "f", [(f"q{i}", "a", "") for i in range(3)], now=NOW - 3 * DAY)
    ids = [c.id for c in st.due(NOW)]
    for d, cid in zip((3, 2, 1), ids):
        st.review(cid, srs.GOOD, now=NOW - d * DAY)
    assert st.stats(NOW)["streak_days"] == 3, "today not studied yet doesn't break the streak"


def test_quiz_grading(tmp_path):
    st = LearnStore(tmp_path / "l.db")
    qid = st.save_quiz(1, "f", [{"question": "q", "options": ["a", "b", "c", "d"], "answer": 2, "explanation": "e"},
                                {"question": "q2", "options": ["a", "b", "c", "d"], "answer": 0}])
    r = st.grade_quiz(qid, [2])  # second unanswered
    assert r["score"] == 1 and r["results"][1]["chosen"] is None and not r["results"][1]["correct"]
    assert st.stats()["quiz_avg"] == 0.5


# --- generators -------------------------------------------------------------------------------


class Writer:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def chat(self, msgs, **kw):
        self.prompts.append(msgs[-1]["content"])
        return {"content": self.reply(msgs[-1]["content"]) if callable(self.reply) else self.reply}


def test_quiz_questions_validated_and_shuffled():
    good = {"question": "Capital?", "options": ["Paris", "Rome", "Oslo", "Bern"], "answer": 0, "explanation": "x"}
    bad = [{"question": "dup opts", "options": ["a", "a", "b", "c"], "answer": 0},
           {"question": "3 opts", "options": ["a", "b", "c"], "answer": 0},
           {"question": "bad idx", "options": ["a", "b", "c", "d"], "answer": 7}]
    w = Writer(json.dumps([good] * 6 + bad))
    qs = make.make_quiz(w, "f", ["text"], n=6, seed=1)
    assert len(qs) == 6
    assert all(q["options"][q["answer"]] == "Paris" for q in qs)
    assert len({q["answer"] for q in qs}) > 1, "correct option isn't always in the same place"
    assert make.valid_question({**good, "answer": "2"})["answer"] == 2


def test_cards_and_summary_generation():
    w = Writer('Here: [{"front": "Term X", "back": "Means Y"}, {"front": "", "back": "skip"}]')
    evs = list(make.make_cards(w, "f", ["passage one", "passage two"]))
    assert evs[-1]["cards"][0][:2] == ("Term X", "Means Y") and len(evs[-1]["cards"]) == 2
    w = Writer(lambda p: "FINAL" if "notes on the parts" in p else "- note")
    assert make.make_summary(w, "f", "x" * (make.PART_CHARS * 2 + 10)) == "FINAL"
    assert len(w.prompts) == 4  # 3 parts + 1 final


# --- service + web ----------------------------------------------------------------------------


class Gov:
    def __init__(self, server):
        self.server = server

    def model_for(self, level):
        from smarkv.models import catalog
        return catalog.get("brain-moe"), level

    def ensure(self, model, **kw):
        return self.server

    def touch(self):
        pass

    def unload(self):
        pass


def _kb_with_file(tmp_path):
    kb = KnowledgeBase(tmp_path / "kb.db")
    f = kb.add("bio.md", "sha1", 10, "Mitochondria make ATP. " * 20, ["Mitochondria make ATP for the cell. " * 6],
               [[1.0]], "emb")
    return kb, f


def test_summary_is_cached_per_file_version(tmp_path):
    kb, f = _kb_with_file(tmp_path)
    w = Writer(lambda p: "SUM" if "notes on the parts" in p else "- n")
    st = LearnStore(tmp_path / "l.db")
    assert service.summary(Gov(w), kb, st, f.id)["cached"] is False
    calls = len(w.prompts)
    assert service.summary(Gov(w), kb, st, f.id) == {"file": "bio.md", "summary": "SUM", "cached": True}
    assert len(w.prompts) == calls
    with pytest.raises(service.LearnError):
        service.summary(Gov(w), kb, st, 999)


def test_web_learn_flow(monkeypatch, tmp_path):
    from smarkv.web import app as web

    def reply(p):
        if "flashcards" in p:
            return '[{"front": "What do mitochondria make?", "back": "ATP"}]'
        return json.dumps([{"question": "What do mitochondria make?", "options": ["ATP", "DNA", "Fat", "Salt"],
                            "answer": 0, "explanation": "They make ATP."}] * 3)
    with TestClient(web.app) as client:
        kb, f = _kb_with_file(tmp_path)
        monkeypatch.setattr(web, "kb", kb)
        monkeypatch.setattr(web, "gov", Gov(Writer(reply)))
        r = client.post("/api/learn/cards", json={"file_id": f.id, "n": 2}).json()
        assert r["added"] == 1
        due = client.get("/api/learn/due").json()["cards"]
        assert due[0]["front"] == "What do mitochondria make?" and due[0]["buttons"]["3"] == "1d"
        assert client.post("/api/learn/review", json={"card_id": due[0]["id"], "rating": 3}).json()["next_in"] == "1d"
        assert client.post("/api/learn/review", json={"card_id": 999, "rating": 3}).status_code == 404
        assert client.post("/api/learn/review", json={"card_id": 1, "rating": 9}).status_code == 422
        quiz = client.post("/api/learn/quiz", json={"file_id": f.id, "n": 3}).json()
        assert "answer" not in quiz["questions"][0], "answers are not sent before grading"
        correct = [q["options"].index("ATP") for q in quiz["questions"]]
        g = client.post(f"/api/learn/quiz/{quiz['id']}/grade", json={"answers": correct}).json()
        assert g["score"] == 3
        assert client.post("/api/learn/quiz", json={"file_id": 999}).status_code == 400
        st = client.get("/api/learn/stats").json()
        assert st["cards"] == 1 and st["reviewed_today"] == 1 and st["quiz_avg"] == 1.0
