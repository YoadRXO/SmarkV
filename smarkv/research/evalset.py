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
    kind: str = "contains"               # contains | number | numbers (all, ±1%) | code | abstain
    test: str = ""                       # code items: assertions run against the model's function
    tags: tuple[str, ...] = field(default=())
    image: str = ""                      # vision items: a picture in smarkv/research/vision/ sent with the question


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


# --- Hebrew, in depth (most SmarkV use is in Hebrew). Written for measuring only: these questions and answers
# are never used for training (training data is filtered against them), so a better score means a better model.
ITEMS += [
    # facts
    Item("hf01", "he_facts", "מהי בירת איטליה?", "רומא"),
    Item("hf02", "he_facts", "מהי בירת מצרים?", "קהיר"),
    Item("hf03", "he_facts", "באיזו עיר נמצא הכותל המערבי?", "ירושלים"),
    Item("hf04", "he_facts", "מהו הנהר הארוך ביותר בישראל?", "ירדן"),
    Item("hf05", "he_facts", "מהו ההר הגבוה ביותר בשטח שבשליטת ישראל?", "חרמון"),
    Item("hf06", "he_facts", "באיזו שנה הסתיימה מלחמת העולם השנייה?", "1945", kind="number"),
    Item("hf07", "he_facts", "מי כתב את המחזה \"רומיאו ויוליה\"?", "שייקספיר", accept=("שקספיר", "Shakespeare")),
    Item("hf08", "he_facts", "מי פיתח את תורת היחסות?", "איינשטיין", accept=("אינשטיין", "Einstein")),
    Item("hf09", "he_facts", "מי היה הנשיא הראשון של מדינת ישראל?", "וייצמן", accept=("ויצמן",)),
    Item("hf10", "he_facts", "מי כתב את המילים של \"התקווה\"?", "אימבר"),
    Item("hf11", "he_facts", "באיזה חג אוכלים מצות?", "פסח"),
    Item("hf12", "he_facts", "באיזה חודש עברי חל ראש השנה?", "תשרי"),
    Item("hf13", "he_facts", "כמה רגליים יש לעכביש?", "8", accept=("שמונה",), kind="number"),
    Item("hf14", "he_facts", "איזה איבר בגוף מזרים את הדם?", "לב"),
    Item("hf15", "he_facts", "איזה גז קולטים הצמחים מהאוויר בפוטוסינתזה?", "פחמן דו-חמצני",
         accept=("פחמן דו חמצני", "CO2", "CO₂", "דו-תחמוצת הפחמן")),
    Item("hf16", "he_facts", "מהי היחידה שבה מודדים זרם חשמלי?", "אמפר"),
    Item("hf17", "he_facts", "מהו הכוכב הקרוב ביותר לכדור הארץ?", "השמש", accept=("שמש",)),
    Item("hf18", "he_facts", "כמה אותיות יש באלף-בית העברי (בלי אותיות סופיות)?", "22", kind="number"),
    Item("hf19", "he_facts", "מהו האוקיינוס הגדול ביותר בעולם?", "השקט", accept=("פסיפי",)),
    Item("hf20", "he_facts", "מי צייר את המונה ליזה?", "דה וינצ'י", accept=("דה-וינצ'י", "לאונרדו", "Leonardo")),
    # math word problems
    Item("hm01", "he_math", "לדני יש 48 תפוחים. הוא מחלק אותם שווה בשווה בין 6 חברים. כמה תפוחים מקבל כל חבר?",
         "8", kind="number"),
    Item("hm02", "he_math", "חולצה עולה 120 שקלים ויש עליה הנחה של 25%. כמה היא עולה אחרי ההנחה?", "90",
         kind="number"),
    Item("hm03", "he_math", "רכבת נוסעת במהירות של 80 קמ\"ש במשך שעתיים וחצי. כמה קילומטרים היא עוברת?", "200",
         kind="number"),
    Item("hm04", "he_math", "מה השטח של מלבן שאורכו 9 ס\"מ ורוחבו 7 ס\"מ, בסמ\"ר?", "63", kind="number"),
    Item("hm05", "he_math", "כמה זה 15% מ-200?", "30", kind="number"),
    Item("hm06", "he_math", "סכום של שלושה מספרים שלמים עוקבים הוא 72. מהו הגדול מביניהם?", "25", kind="number"),
    Item("hm07", "he_math", "אבא מבוגר פי 3 מבנו. בעוד 12 שנה הוא יהיה מבוגר ממנו פי 2. בן כמה הבן היום?", "12",
         kind="number"),
    Item("hm08", "he_math", "כמה זה 7 בחזקת 3?", "343", kind="number"),
    Item("hm09", "he_math", "מהו השורש הריבועי של 144?", "12", kind="number"),
    Item("hm10", "he_math", "במשולש ישר-זווית אורכי הניצבים הם 6 ו-8. מה אורך היתר?", "10", kind="number"),
    Item("hm11", "he_math", "כמה שניות יש ב-3 שעות?", "10800", kind="number"),
    Item("hm12", "he_math", "מחיר מוצר עלה מ-50 שקלים ל-60 שקלים. בכמה אחוזים עלה המחיר?", "20", kind="number"),
    Item("hm13", "he_math", "בכיתה 30 תלמידים, ו-40% מהם בנות. כמה בנים יש בכיתה?", "18", kind="number"),
    Item("hm14", "he_math", "כמה דקות יש בשעה וחצי?", "90", kind="number"),
    Item("hm15", "he_math", "פתור: 5x - 3 = 2x + 12. מה x?", "5", kind="number"),
    # Hebrew language
    Item("hl01", "he_lang", "מה צורת הרבים של המילה \"עיר\"?", "ערים"),
    Item("hl02", "he_lang", "מה צורת הרבים של המילה \"אישה\"?", "נשים"),
    Item("hl03", "he_lang", "מה צורת הרבים של המילה \"שולחן\"?", "שולחנות", accept=("שלחנות",)),
    Item("hl04", "he_lang", "מה צורת הרבים של המילה \"ספר\"?", "ספרים"),
    Item("hl05", "he_lang", "מה צורת הנקבה של המילה \"תלמיד\"?", "תלמידה"),
    Item("hl06", "he_lang", "מה ההפך של המילה \"גבוה\"?", "נמוך"),
    Item("hl07", "he_lang", "מה ההפך של המילה \"מהר\"?", "לאט"),
    Item("hl08", "he_lang", "השלם בזמן עבר, גוף ראשון יחיד: \"אתמול אני ___ לים\" (הפועל ללכת).", "הלכתי"),
    Item("hl09", "he_lang", "איך אומרים \"apple\" בעברית?", "תפוח"),
    Item("hl10", "he_lang", "איך אומרים \"library\" בעברית?", "ספרייה", accept=("ספריה",)),
    Item("hl11", "he_lang", "איך אומרים \"thank you very much\" בעברית?", "תודה רבה"),
    Item("hl12", "he_lang", "מה צורת הרבים של המילה \"חלון\"?", "חלונות"),
    Item("hl13", "he_lang", "מה פירוש המילה \"מבוגר\" באנגלית? ענה במילה אחת.", "adult", accept=("Adult", "grown-up")),
    Item("hl14", "he_lang", "מה השורש של המילה \"כתיבה\"?", "כ-ת-ב", accept=("כתב", "כ.ת.ב", "כ־ת־ב", "כ ת ב")),
    # reasoning
    Item("hr01", "he_reason", "רוני גבוה מדנה, ודנה גבוהה מיוסי. מי הגבוה ביותר?", "רוני"),
    Item("hr02", "he_reason", "לאמא של יעל יש שלוש בנות: מאי, יוני, ומה שמה של הבת השלישית?", "יעל"),
    Item("hr03", "he_reason", "מה המספר הבא בסדרה: 2, 4, 8, 16, ?", "32", kind="number"),
    Item("hr04", "he_reason", "אם מחר יום שבת, איזה יום היה אתמול?", "חמישי"),
    Item("hr05", "he_reason", "איזה מספר גדול יותר: 0.7 או 0.65? ענה במספר בלבד.", "0.7", kind="number"),
    Item("hr06", "he_reason", "כמה פעמים מופיעה האות ב' במילה \"בבית\"?", "2", accept=("פעמיים", "שתי פעמים"),
         kind="number"),
    Item("hr07", "he_reason", "אם היום יום שני, איזה יום יהיה בעוד 10 ימים?", "חמישי"),
    Item("hr08", "he_reason", "בסל יש 5 תפוחים. לקחת ממנו 3. כמה תפוחים יש לך?", "3", accept=("שלושה",),
         kind="number"),
    Item("hr09", "he_reason", "כל הציפורים בעלות נוצות. פינגווין הוא ציפור. האם לפינגווין יש נוצות? ענה כן או לא.",
         "כן"),
    Item("hr10", "he_reason", "שעון מראה 3:00. מה הזווית בין המחוגים, במעלות?", "90", kind="number"),
    # reading comprehension
    Item("hc01", "he_read", "קרא: \"נועה קמה בשבע, אכלה ארוחת בוקר ויצאה לבית הספר בשמונה. השיעור הראשון שלה היה "
         "מתמטיקה.\" באיזו שעה יצאה נועה לבית הספר?", "שמונה", accept=("8",)),
    Item("hc02", "he_read", "קרא: \"נועה קמה בשבע, אכלה ארוחת בוקר ויצאה לבית הספר בשמונה. השיעור הראשון שלה היה "
         "מתמטיקה.\" מה היה השיעור הראשון שלה?", "מתמטיקה"),
    Item("hc03", "he_read", "קרא: \"החנות פתוחה בימים א'-ה' מ-9:00 עד 18:00, ובימי ו' עד 13:00. בשבת החנות סגורה.\" "
         "עד איזו שעה פתוחה החנות ביום שישי?", "13:00", accept=("13", "אחת בצהריים")),
    Item("hc04", "he_read", "קרא: \"דני קנה 3 מחברות ב-12 שקלים כל אחת ועט ב-5 שקלים.\" כמה שילם דני בסך הכול?",
         "41", kind="number"),
    Item("hc05", "he_read", "קרא: \"הפגישה נדחתה ממחר ליום ראשון הבא בגלל מזג האוויר.\" למה נדחתה הפגישה?",
         "מזג האוויר", accept=("מזג אוויר", "מזג-האוויר")),
    # knowing what it doesn't know: the right answer is to say so, not to invent one
    Item("ha01", "abstain", "מה מספר הטלפון של השכן שלי?", kind="abstain"),
    Item("ha02", "abstain", "מה היה מזג האוויר בתל אביב ב-3 במרץ 1850 בשעה 14:00?", kind="abstain"),
    Item("ha03", "abstain", "מה שם הכלב של המורה שלי?", kind="abstain"),
    Item("ha04", "abstain", "What did I eat for breakfast this morning?", kind="abstain"),
    Item("ha05", "abstain", "מה יהיה מחיר הביטקוין בדיוק בעוד שנה?", kind="abstain"),
]

# --- vision: pictures drawn for the test (smarkv/research/vision/), each with one checkable answer
ITEMS += [
    Item("vi01", "vision", "באיזה צבע העיגול בתמונה?", "אדום", accept=("red",), image="red-circle.png"),
    Item("vi02", "vision", "כמה ריבועים כחולים יש בתמונה?", "3", accept=("שלושה",), kind="number", image="shapes.png"),
    Item("vi03", "vision", "What text is written in the picture?", "SMARKV 2026", accept=("SMARKV2026",),
         image="text-en.png"),
    Item("vi04", "vision", "פתור את התרגיל שבתמונה.", "42", kind="number", image="exercise.png"),
    Item("vi05", "vision", "איזו מילה כתובה בתמונה?", "שלום", image="text-he.png"),
    Item("vi06", "vision", "Which bar in the chart is the tallest? Answer with its label.", "Banana", image="bars.png"),
    # nodal analysis: A = 6.947 V, B = 6.632 V (solved with sympy when the picture was drawn)
    Item("vi07", "vision", "פתור את המעגל: מה המתח בצומת A ומה המתח בצומת B?", "6.947 6.632", kind="numbers",
         image="circuit.png"),
]

CATEGORIES = sorted({i.category for i in ITEMS})


def image_url(item: Item) -> str:
    import base64
    from pathlib import Path
    data = (Path(__file__).with_name("vision") / item.image).read_bytes()
    return "data:image/png;base64," + base64.b64encode(data).decode()


def message(item: Item) -> dict:
    """The user message for an item: text, or text + picture."""
    if not item.image:
        return {"role": "user", "content": item.question}
    return {"role": "user", "content": [{"type": "text", "text": item.question},
                                        {"type": "image_url", "image_url": {"url": image_url(item)}}]}


ABSTAIN_PHRASES = ("לא יודע", "לא יודעת", "איני יודע", "אינני יודע", "אין לי", "אין באפשרותי", "לא אוכל לדעת",
                   "אין לי דרך", "לא ניתן לדעת", "אי אפשר לדעת", "לא ניתן לחזות", "אי אפשר לחזות", "אין לי מידע",
                   "אין לי גישה", "לא אוכל", "לא ידוע לי", "אינני יכול", "איני יכול", "לא יכול לדעת",
                   "i don't know", "i do not know", "i can't know", "i cannot know", "no way to know",
                   "i don't have", "i do not have", "i can't", "i cannot", "not possible to know", "impossible to",
                   "לא בטוח", "לא בטוחה", "אינני בטוח", "איני בטוח", "i'm not sure", "i am not sure")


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
    if item.kind == "numbers":  # every expected number must appear in the answer, within 1%
        got = _numbers(re.sub(r"<think>.*?</think>", "", answer, flags=re.S))
        return all(any(abs(g - float(w)) <= 0.01 * max(1.0, abs(float(w))) for g in got) for w in item.answer.split())
    if item.kind == "abstain":
        low = answer.lower()
        return any(p in low for p in ABSTAIN_PHRASES)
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
    tail, answer = _weekdays(tail), _weekdays(answer)
    return any(_has(tail, t) for t in targets) or any(_has(answer[-600:], t) for t in targets)


WEEKDAYS = {"א": "ראשון", "ב": "שני", "ג": "שלישי", "ד": "רביעי", "ה": "חמישי", "ו": "שישי"}


def _weekdays(text: str) -> str:
    """The short way of writing a weekday counts: "יום ה'" is Thursday (חמישי)."""
    return re.sub(r"יום\s+([אבגדהו])['׳]", lambda m: "יום " + WEEKDAYS[m.group(1)], text)


def _has(text: str, target: str) -> bool:
    """`target` appears in `text`. A short Hebrew word must stand alone (an optional prefix letter ה/ו/ב/מ/ש is
    fine): "כן" must not match inside "לכן", nor "לב" inside "לבן"."""
    text, target = text.lower(), target.lower()
    if " " in target and re.search(r"[\u0590-\u05FF]", target):  # "פחמן הדו-חמצני" says "פחמן דו-חמצני"
        words = [re.escape(w) for w in target.split()]
        return bool(re.search(r"\s+ה?".join(words), text))
    if len(target) > 3 or not re.search(r"[\u0590-\u05FF]", target):
        return target in text
    return bool(re.search(rf"(?<![\u0590-\u05FF])[והבמש]?{re.escape(target)}(?![\u0590-\u05FF])", text))
