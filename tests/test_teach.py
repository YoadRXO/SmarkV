"""The checks that decide what the small model learns: bad examples must never get through."""

from smarkv.research import teach


def test_clean_answers_only():
    ok = "השמש היא כוכב, והאור שלה מגיע אלינו בתוך כשמונה דקות."
    assert teach.clean_reason("q", ok, "Hebrew", False) == ""
    assert teach.clean_reason("q", ok, "Hebrew", True) == "cut off"
    assert teach.clean_reason("q", "הנהר הארוך באפריקה הוא النيل.", "Hebrew", False) == "foreign alphabet"
    assert teach.clean_reason("q", "The capital of Egypt is Cairo, a big city.", "Hebrew", False) == "not in Hebrew"
    assert teach.clean_reason("q", "כדי לענות, אנא העלה קובץ עם המידע.", "Hebrew", False).startswith("asks for a file")
    code = "הנה הפונקציה:\n```python\ndef add(a, b):\n    return a + b\n```\nהיא מחברת שני מספרים."
    assert teach.clean_reason("q", code, "Hebrew", False) == "", "code inside a Hebrew answer is fine"
    assert teach.clean_reason("q", "Paris is the capital of France.", "English", False) == ""


def test_marked_answer_must_be_there():
    gold = ["ביטס-אוף-גולד"]
    assert teach.has_gold("יובל רואש עומד בראש חברת ביטס אוף גולד.", gold), "hyphens and quotes don't matter"
    assert not teach.has_gold("יובל רואש עומד בראש חברת אינטל.", gold)
    assert teach.has_gold("המצלמה יכולה לספק את התמונה הטובה והמיטבית ביותר לרגע המדויק.",
                          ["לספק את התמונה המיטבית ביותר לרגע המדויק"]), "a long span may be rephrased a little"


def test_benchmark_questions_never_become_training():
    assert teach.near_benchmark("מהי בירת איטליה?")
    assert teach.near_benchmark("מה בירת איטליה?"), "a close variant counts too"
    assert not teach.near_benchmark("מהו ההבדל בין תא צמחי לתא בעלי חיים?")


def test_final_number():
    assert teach.final_number("3x = 15, ולכן x = 5") == 5
    assert teach.final_number("סך הכול 10,800 שניות.") == 10800
    assert teach.final_number("אין מספר") is None
    assert teach._same(0.1 + 0.2, 0.3) and not teach._same(5, 6) and not teach._same(None, 5)


def test_spelling_is_checked_against_real_text(monkeypatch):
    monkeypatch.setattr(teach, "_VOCAB", {"דוד", "גוריון", "הכריז", "על", "עצמאות", "מדינת", "ישראל", "בן", "פריז",
                                          "בירת", "צרפת", "היא", "שם", "הוא"})
    assert teach.unknown_words("דוד בן-גוריון הכריז על עצמאות מדינת ישראל.") == []
    assert teach.unknown_words("דוד בן-גריון הכריז על עצמאות מדינת ישראל.") == ["גריון"]
    assert teach.unknown_words("בירת צרפת היא פאריז.") == ["פאריז"]
    assert teach.unknown_words("ובירת צרפת היא פריז.") == [], "prefix letters (ו+...) are fine"
    assert teach.unknown_words("השם הוא קופרמן.", "מה שמו של קופרמן?") == [], "words from the question are fine"


def test_math_mode_asks_in_batches_and_marks_items_for_python():
    class S:
        calls = 0

        def chat(self, msgs, **kw):
            S.calls += 1
            return {"content": '["כמה זה %d ועוד 1?", "כמה זה 2 ועוד 2?"]' % S.calls}
    items = teach.topic_items(S(), 30, seed=1, math=True)
    assert S.calls == 3 * len(teach.MATH_TOPICS), "30 per topic = 3 lists of up to 12"
    assert all(i.math and i.source == "math" and i.id.startswith("math-") for i in items)
    assert len({i.question for i in items}) == len(items), "no repeats"
    assert not teach._thinks(items[0]), "math is answered without thinking mode: Python checks the number"


def test_hard_problems_are_math_checked_and_labelled():
    class S:
        def chat(self, msgs, **kw):
            assert "challenging" in msgs[0]["content"]
            return {"content": '["רכבת יוצאת ב-8:00 במהירות 60 קמ\\"ש. כמה ק\\"מ עברה עד 10:30?"]'}
    items = teach.topic_items(S(), 6, seed=1, hard=True)
    assert items and all(i.math and i.source == "hard" for i in items)


def test_what_the_small_model_already_knows_is_skipped():
    it = teach.Item("heq-1", "heq", "מי ייסד את החברה?", gold=["יובל רואש"], context="...")
    assert not teach.small_knows(it), "not tried yet"
    it.probe = "את החברה ייסד יובל רואש."
    assert teach.small_knows(it)
    m = teach.Item("math-1", "math", "כמה זה 6 כפול 7?", math=True, probe="6 כפול 7 הם 42.")
    assert teach.small_knows(m, 42.0) and not teach.small_knows(m, 41.0)


class FakeBrain:
    """Answers from a script; counts calls, so tests can see how much brain time an item cost."""

    def __init__(self, answers, judge='{"agree": true, "correct": true, "complete": true, "language_ok": true}',
                 code="print(42)"):
        self.answers, self.judge, self.code, self.calls = list(answers), judge, code, []

    def chat(self, msgs, **kw):
        text = msgs[-1]["content"]
        kind = "judge" if "Answer A" in text else "python" if "Python program" in text else "answer"
        self.calls.append(kind)
        content = {"judge": self.judge, "python": "```python\n" + self.code + "\n```"}.get(kind)
        return {"content": content if content is not None else self.answers.pop(0)}


def test_a_bad_first_answer_costs_one_answer(monkeypatch):
    monkeypatch.setattr(teach, "_VOCAB", set())  # no word list: spelling not checked here
    b = FakeBrain(["הנהר הארוך באפריקה הוא النيل."])
    v = teach.check_item(b, teach.Item("t-1", "topics", "איזה נהר זורם דרך סודן?"))
    assert not v.ok and v.reason == "foreign alphabet" and b.calls == ["answer"]


def test_math_item_full_path(monkeypatch):
    monkeypatch.setattr(teach, "_VOCAB", set())
    monkeypatch.setattr(teach, "run_python", lambda code: type("R", (), {"ok": True, "stdout": "42\n"})())
    q = "לדני יש 6 שקיות ובכל אחת 7 תפוחים. כמה תפוחים יש לו בסך הכול?"
    b = FakeBrain(["6 × 7 = 42, ולכן יש לו 42 תפוחים.", "בסך הכול: 6 · 7 = 42 תפוחים."])
    v = teach.check_item(b, teach.Item("m-1", "math", q, math=True))
    assert v.ok, v.reason
    assert b.calls == ["answer", "python", "answer", "judge"], "math: one review, Python checked the number"
    b = FakeBrain(["6 × 7 = 42, ולכן יש לו 42 תפוחים."])
    v = teach.check_item(b, teach.Item("m-2", "math", q, math=True, probe="יש לו 42 תפוחים."))
    assert not v.ok and v.reason.startswith("skip:") and b.calls == ["answer", "python"]
    b = FakeBrain(["6 × 7 = 43, ולכן יש לו 43 תפוחים."])
    v = teach.check_item(b, teach.Item("m-3", "math", q, math=True))
    assert not v.ok and "Python got 42" in v.reason


def test_code_answers_must_pass_tests_run_for_real():
    tests = "assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0"
    good = "הנה הפונקציה:\n```python\ndef add(a, b):\n    return a + b\n```\nהיא מחזירה את הסכום."
    bad = "```python\ndef add(a, b):\n    return a - b\n```"
    assert teach.passes_tests(good, tests) == (True, "")
    ok, why = teach.passes_tests(bad, tests)
    assert not ok and why.startswith("fails the tests")
    assert teach.passes_tests("פשוט תחבר את המספרים.", tests) == (False, "no Python code in the answer")


def test_code_item_path(monkeypatch):
    monkeypatch.setattr(teach, "_VOCAB", set())
    q = "כתוב פונקציה `def add(a, b):` שמחזירה את סכום שני המספרים."
    good = "```python\ndef add(a, b):\n    return a + b\n```\nהפונקציה מחזירה את הסכום."
    b = FakeBrain([good], code="assert add(2, 3) == 5\nassert add(-1, 1) == 0\nassert add(0, 0) == 0")
    b.chat_orig = b.chat

    def chat(msgs, **kw):  # the tests prompt is its own kind of call
        if "assert statements" in msgs[-1]["content"]:
            b.calls.append("tests")
            return {"content": "```python\n" + b.code + "\n```"}
        return b.chat_orig(msgs, **kw)
    b.chat = chat
    v = teach.check_item(b, teach.Item("c-1", "code", q, code=True))
    assert v.ok, v.reason
    assert b.calls == ["answer", "tests", "judge"]
    b.answers = [good]
    v = teach.check_item(b, teach.Item("c-2", "code", q, code=True, probe=good))
    assert v.reason.startswith("skip:"), "the small model's code already passes"


def test_final_number_is_the_marked_answer():
    assert teach.final_number("**תשובה:** ייקח לשתי המכונות יחד **12 שעות** לייצר 500 חלקים.") == 12
    assert teach.final_number("X = 6.25\n\nייקח לקבוצה **6.25 שעות** לבנות גדר באורך 40 מטר.") == 6.25
    assert teach.final_number("**1. נתונים:** 5 ו-7\n**2. חישוב:** 5+7=12\nהתשובה היא 12 תפוחים, מתוך 30.") == 12
    assert teach.final_number("The answer is 42 apples out of 50.") == 42
    assert teach.final_number("2 + 3 = 5") == 5
    assert teach.final_number("הוא שילם ב-30 שקלים.") == 30, "Hebrew 'ב-30' is 30, not -30"
    assert teach.final_number("הטמפרטורה ירדה ל -5 מעלות") == -5 and teach.final_number("50-20 = 30") == 30


def test_an_undecided_review_fails_fast():
    class S:
        def chat(self, msgs, **kw):
            return {"content": "", "cut_off": True}
    for fast in (True, False):
        ok, why = teach._judge(S(), teach.Item("t", "topics", "q"), "a", "b", 11, fast=fast)
        assert not ok and "undecided" in why


def test_fast_review_reads_the_verdict_after_its_checks():
    class S:
        def __init__(self, text):
            self.text = text

        def chat(self, msgs, **kw):
            assert kw["thinking"] is False and "CHECK:" in msgs[0]["content"]
            return {"content": self.text}
    ok_json = '{"agree": true, "correct": true, "complete": true, "language_ok": true, "problems": ""}'
    it = teach.Item("t", "topics", "q")
    assert teach._judge(S("CHECK: capital of France is Paris - right {x}\n" + ok_json), it, "a", "b", 11) == (True, "")
    bad = ok_json.replace('"correct": true', '"correct": false').replace('""', '"wrong year"')
    ok, why = teach._judge(S("CHECK: the year is wrong\n" + bad), it, "a", "b", 11)
    assert not ok and why == "review 11: correct (wrong year)"


def test_a_stopped_run_continues_its_saved_queue(tmp_path, monkeypatch):
    monkeypatch.setenv("SMARKV_HOME", str(tmp_path))
    monkeypatch.setattr(teach, "subtitle_words_file", lambda download=False: None)
    monkeypatch.setattr(teach, "check_item", lambda server, it: teach.Verdict(False, "skip: test"))

    class Gov:
        def model_for(self, level):
            return type("M", (), {"id": "brain"})(), level

        def ensure(self, m):
            return None
    d = teach.home()
    d.mkdir(parents=True)
    items = [teach.Item(f"math-{n}", "math", f"שאלה {n}", math=True, probe="5") for n in range(3)]
    (d / "queue.jsonl").write_text("".join(__import__("json").dumps(__import__("dataclasses").asdict(i)) + "\n"
                                           for i in items))
    (d / "done.txt").write_text("math-0\n")
    events = list(teach.build(Gov(), target=10, probe_small=True))
    assert "Continuing the saved queue: 2 questions left." in [e.get("text") for e in events]
    assert [e["n"] for e in events if e["event"] == "item"] == [1, 2]
    assert not (d / "queue.jsonl").exists(), "all done: the next run writes new questions"
