"""A small built-in benchmark with answers a program can check (no judge model, no internet).

Each item: a question and a checker. Categories cover what SmarkV is used for: arithmetic and word
problems, facts, logic, Hebrew, and code (checked by running the model's function in the sandbox).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Item:
    id: str
    category: str
    question: str
    answer: str = ""                     # expected number/word (checked loosely, see check())
    accept: tuple[str, ...] = ()         # other acceptable spellings
    kind: str = "contains"               # contains | number | code
    test: str = ""                       # code items: assertions run against the model's function
    tags: tuple[str, ...] = field(default=())


ITEMS: list[Item] = [
    # arithmetic & word problems (exact numbers)
    Item("ar1", "math", "What is 347 * 29? Reply with the number.", "10063", kind="number"),
    Item("ar2", "math", "What is 15% of 840?", "126", kind="number"),
    Item("ar3", "math", "A train leaves at 09:40 and the trip takes 2 hours 35 minutes. At what time does it "
         "arrive? Answer as HH:MM.", "12:15"),
    Item("ar4", "math", "I buy 3 notebooks at 12.50 each and pay with a 50 bill. How much change do I get?",
         "12.5", kind="number"),
    Item("ar5", "math", "How many prime numbers are there between 1 and 50?", "15", kind="number"),
    Item("ar6", "math", "Solve for x: 3x + 7 = 31.", "8", kind="number"),
    Item("ar7", "math", "What is the sum of the integers from 1 to 200?", "20100", kind="number"),
    Item("ar8", "math", "A rectangle is 7 cm by 12 cm. What is its diagonal, to one decimal place, in cm?",
         "13.9", kind="number"),
    # facts
    Item("fa1", "facts", "What is the chemical symbol for gold?", "Au"),
    Item("fa2", "facts", "Which planet is the largest in the Solar System?", "Jupiter"),
    Item("fa3", "facts", "In what year did the Berlin Wall fall?", "1989", kind="number"),
    Item("fa4", "facts", "What is the capital of Australia?", "Canberra"),
    Item("fa5", "facts", "How many bones are in the adult human body?", "206", kind="number"),
    Item("fa6", "facts", "Who wrote 'Pride and Prejudice'?", "Austen"),
    # logic / reasoning
    Item("lo1", "reasoning", "Which is bigger: 9.11 or 9.9? Reply with the number.", "9.9", kind="number"),
    Item("lo2", "reasoning", "How many times does the letter 'r' appear in the word 'strawberry'?", "3",
         kind="number"),
    Item("lo3", "reasoning", "If all bloops are razzies and all razzies are lazzies, are all bloops "
         "definitely lazzies? Answer yes or no.", "yes"),
    Item("lo4", "reasoning", "Tom is taller than Ann. Ann is taller than Ben. Who is the shortest?", "Ben"),
    Item("lo5", "reasoning", "A bat and a ball cost 1.10 in total. The bat costs 1.00 more than the ball. "
         "How much does the ball cost?", "0.05", accept=("5 cents",), kind="number"),
    Item("lo6", "reasoning", "What day of the week comes three days after Friday?", "Monday"),
    # Hebrew
    Item("he1", "hebrew", "מה בירת צרפת? ענה במילה אחת.", "פריז", accept=("פאריז", "פריס")),
    Item("he2", "hebrew", "כמה זה 12 כפול 13?", "156", kind="number"),
    Item("he3", "hebrew", "איזה יום בא אחרי יום שלישי?", "רביעי"),
    Item("he4", "hebrew", "מהו הצבע שמתקבל מערבוב כחול וצהוב?", "ירוק"),
    # code (run in the sandbox against tests)
    Item("co1", "code", "Write a Python function is_palindrome(s) that returns True if the string s reads "
         "the same backwards, ignoring case and spaces. Reply with only the code.", kind="code",
         test="assert is_palindrome('Never odd or even')\nassert not is_palindrome('hello')\n"
              "assert is_palindrome('')"),
    Item("co2", "code", "Write a Python function fib(n) returning the n-th Fibonacci number with fib(0)=0 "
         "and fib(1)=1. Reply with only the code.", kind="code",
         test="assert fib(0) == 0 and fib(1) == 1 and fib(10) == 55 and fib(30) == 832040"),
    Item("co3", "code", "Write a Python function word_count(text) that returns a dict mapping each "
         "lower-cased word to how many times it appears (words are separated by whitespace). "
         "Reply with only the code.", kind="code",
         test="assert word_count('a A b') == {'a': 2, 'b': 1}\nassert word_count('') == {}"),
]

CATEGORIES = sorted({i.category for i in ITEMS})


def _numbers(text: str) -> list[float]:
    out = []
    # A minus sign only when it isn't glued to a word: Hebrew writes "ל-156" (to 156), not -156.
    for m in re.findall(r"(?:(?<=\s)|(?<=^)|(?<=[(=:]))-?\d[\d,]*(?:\.\d+)?|\d[\d,]*(?:\.\d+)?",
                        text.replace("−", "-")):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def _final_part(text: str) -> str:
    """Models often think out loud: judge the last ~2 sentences, where the answer usually is."""
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    bold = re.findall(r"\*\*([^*]+)\*\*", text)
    return " ".join(bold[-2:]) + " " + text[-300:] if bold else text[-300:]


def code_block(text: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.S)
    return max(m, key=len) if m else text


def check(item: Item, answer: str, run_python=None) -> bool:
    if item.kind == "code":
        if run_python is None:
            raise ValueError("code items need run_python")
        r = run_python(code_block(answer) + "\n\n" + item.test + "\nprint('PASS')")
        return r.ok and "PASS" in r.stdout
    tail = _final_part(answer)
    if item.kind == "number":
        want = float(item.answer)
        same = lambda n: abs(n - want) < 1e-6 * max(1, abs(want))  # noqa: E731
        clean = re.sub(r"<think>.*?</think>", "", answer, flags=re.S).strip()
        first_sentence = re.split(r"(?<=[.!?:])\s|\n", clean, maxsplit=1)[0]
        bold = " ".join(re.findall(r"\*\*([^*]+)\*\*", clean))
        # Where answers get stated: the last numbers, bold text, or the opening sentence
        # ("There are 15 primes: 2, 3, 5, ..." states 15 first, then lists).
        if any(same(n) for n in (_numbers(tail)[-3:] + _numbers(bold) + _numbers(first_sentence))):
            return True
        return any(a.lower() in answer.lower() for a in item.accept)
    targets = (item.answer, *item.accept)
    return any(t.lower() in tail.lower() for t in targets) or any(t.lower() in answer.lower()[-600:] for t in targets)
