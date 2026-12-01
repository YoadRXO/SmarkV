"""The checks that decide what the small model learns: bad examples must never get through."""

from smarkv.research import teach


def test_clean_answers_only():
    ok = "השמש היא כוכב, והאור שלה מגיע אלינו בתוך כשמונה דקות."
    assert teach.clean_reason("q", ok, "Hebrew", False) == ""
    assert teach.clean_reason("q", ok, "Hebrew", True) == "cut off"
    assert teach.clean_reason("q", "בירת מצרים היא القاهرة.", "Hebrew", False) == "foreign alphabet"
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
    assert teach._thinks(items[0])
