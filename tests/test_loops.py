"""The loop guard: going in circles is stopped, and normal long reasoning is not."""

from smarkv.engine import loops


def feed_all(text, kind="thinking", step=40):
    g = loops.LoopGuard()
    for i in range(0, len(text), step):
        if g.feed(kind, text[i:i + step]):
            break
    return g.tripped


def test_normal_long_reasoning_is_not_stopped():
    steps = "".join(f"Step {i}: the train covers {i * 7} km in {i} hours, so its speed stays 7 km per hour here. "
                    f"Next we compare it with car number {i} which drives at {i + 50} km per hour on road {i}.\n"
                    for i in range(1, 120))
    assert feed_all(steps) == ""
    a_few_waits = ("Let me compute the area first. Wait, the side is 5, not 4. So the area is 25. "
                   "Actually the question asks for the perimeter, which is 20. ") * 1 + steps[:3000]
    assert feed_all(a_few_waits) == ""


def test_the_same_sentence_again_and_again_is_a_loop():
    loop = "Let me look at the resistor values again carefully. The first one is 10 ohm. " * 4
    assert feed_all("Some reasoning first about the circuit. " + loop) == "it was repeating the same sentence"


def test_second_guessing_forever_is_a_loop():
    text = "".join(f"Wait, maybe the value is {i}. Hmm, let me re-read question part {i}. Oops, I misread {i} as {i + 1}. "
                   f"Actually the number in row {i} could be different from what I thought before about it. "
                   for i in range(60))
    assert feed_all(text) == "it kept second-guessing and starting over"


def test_hebrew_second_guessing_counts_too():
    text = "".join(f"רגע, אולי הערך הוא {i}. אופס, טעיתי בקריאה של השורה {i}. בעצם צריך לבדוק את זה שוב מההתחלה {i}. "
                   f"המספר בשורה {i} שונה ממה שחשבתי קודם, ולכן התוצאה משתנה בהתאם לכך. " for i in range(80))
    assert feed_all(text) == "it kept second-guessing and starting over"


def test_degenerate_repetition_is_a_loop():
    assert feed_all("ok " + "abcdefghij-0123456789 " * 60, kind="content") != ""


def test_thinking_far_too_long_is_stopped():
    text = "".join(f"Fact {i}: value {i * 3} relates to item {i} in table {i % 7}. " for i in range(2000))
    assert feed_all(text, step=500) == "it was thinking for far too long"


class FakeServer:
    """First stream loops forever in its thinking; the recovery stream answers."""

    def __init__(self):
        self.calls = []

    def stream(self, msgs, *, thinking, **kw):
        self.calls.append((thinking, msgs[-1]["content"]))
        if thinking:
            while True:
                yield {"type": "thinking", "text": "Wait, let me re-read the question once more carefully. "}
        yield {"type": "content", "text": "The answer is 42 (I'm not sure about the units)."}


def test_a_loop_is_stopped_and_the_user_still_gets_an_answer():
    s = FakeServer()
    evs = list(loops.guarded(s, [{"role": "user", "content": "q"}], thinking=True, max_tokens=1000, temperature=0.6))
    kinds = [e["type"] for e in evs]
    assert "loop" in kinds and kinds[-1] == "content"
    assert evs[-1]["text"].startswith("The answer is 42")
    assert s.calls[1][0] is False and "best final answer" in s.calls[1][1], "recovery: thinking off, answer now"


def test_repeated_actions_and_errors():
    g = loops.ActionGuard()
    k = g.key("find_files", '{"name": "cv"}')
    assert g.before(k) is None
    g.after(k, "nothing found", False)
    assert g.before(g.key("find_files", '{ "name":"cv" }')) == "nothing found", "same call, spacing aside"
    assert g.before(g.key("find_files", '{"name": "cv"}', state="changed")) is None, "the file changed: run it"
    g2 = loops.ActionGuard()
    notes = [g2.after(g2.key("run_python", f'{{"code": "x{i}"}}'), "Traceback...\nNameError: y", False) for i in range(3)]
    assert notes[:2] == ["", ""] and "same error 3 times" in notes[2]


def test_if_even_the_recovery_loops_the_answer_ends_with_a_clear_note():
    class Stuck:
        def stream(self, msgs, *, thinking, **kw):
            while True:
                yield {"type": "thinking" if thinking else "content",
                       "text": "Let me try Dee in seat two and Ben in seat three again now. "}
    evs = list(loops.guarded(Stuck(), [{"role": "user", "content": "q"}], thinking=True, max_tokens=100,
                             temperature=0.6))
    assert [e for e in evs if e["type"] == "loop"][-1].get("final")
    assert "may contradict itself" in evs[-1]["text"]
