"""Make the small model smarter with clean, verified examples written on this computer.

Where the examples come from (never from a cloud AI):
- HeQ: 30k Hebrew reading-comprehension questions written by people about Hebrew Wikipedia/Geektime passages,
  each with the human-marked answer (CC BY 4.0, https://github.com/NNLP-IL/Hebrew-Question-Answering-Dataset). Only the
  questions people checked are used. These teach answering from a passage, which is what SmarkV does with files.
- Questions the brain writes on many topics, mostly in Hebrew.

Every answer is written by the brain (Gemma 4 26B) and has to pass every check, or it is thrown away:
  1. clean: in the question's language (Hebrew in Hebrew letters only), not cut off, no "upload a file", sane length
  2. HeQ: contains the answer the person marked in the passage
  3. two independent answers to the same question agree (facts, numbers, conclusions)
  4. math: a Python program written for the question prints the same final number
  5. spelling: every Hebrew word must appear in real Hebrew text written by people (HeQ's passages, and
     Hebrew movie/TV subtitles: words seen at least 3 times in OpenSubtitles 2018)
  6. two independent reviews both say: correct, complete, good language (one review for math: Python already
     checked the number)
  7. not the same as (or close to) any benchmark question, so the score stays honest
With `probe`, the small model answers each HeQ and math question first; questions it already gets right are
skipped (saved in skipped.jsonl), so the brain's time goes to what the small model can't do yet.
The cheap checks run right after the first answer: a bad answer costs one answer, not two answers and two reviews.
Kept examples go to verified.jsonl, rejected ones to rejected.jsonl with the reason. Resumable: run it again and
it continues where it stopped.
"""

from __future__ import annotations

import ast
import hashlib
import json
import random
import re
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path

from smarkv import paths
from smarkv.engine import effort, router
from smarkv.engine.chat import SYSTEM_PROMPT
from smarkv.learn.make import json_array
from smarkv.research.evalset import ITEMS as EVAL_ITEMS
from smarkv.tools.sandbox import run_python
from smarkv.train import data as train_data

HEQ_FILE = ("https://raw.githubusercontent.com/NNLP-IL/Hebrew-Question-Answering-Dataset/"
            "f46d2ff1b796a95e897530f167ae0d5bed123fe1/data/data%20v1.1/train%20v1.1.json",
            14245767, "b0e38250e7428ae44e4738473ef6ad7862d6151c2c7cdea49419ade8664404e4")
HEQ_GOOD = {"verified", "good", "checked", "gold"}  # rows a person reviewed
SUBTITLE_WORDS = ("https://raw.githubusercontent.com/hermitdave/FrequencyWords/"
                  "525f9b560de45753a5ea01069454e72e9aa541c6/content/2018/he/he_full.txt",
                  19215890, "a69a3f390eb53183bf191c4eac18282592992aef9ff184c5dcf8919f5ea0f773")  # MIT / CC BY-SA 4.0
SUBTITLE_MIN_COUNT = 3  # seen this often in real subtitles: a word, not a one-off typo

TOPICS = [  # (topic, language): about 70% Hebrew, like real use
    ("ההיסטוריה של ארץ ישראל ומדינת ישראל", "Hebrew"), ("גאוגרפיה של ישראל והעולם", "Hebrew"),
    ("מדע לכל: פיזיקה, כימיה, ביולוגיה", "Hebrew"), ("גוף האדם ובריאות בסיסית", "Hebrew"),
    ("שאלות חשבון ובעיות מילוליות, עם דרך הפתרון", "Hebrew"), ("אחוזים, כסף וחשבון יומיומי", "Hebrew"),
    ("דקדוק עברי: רבים ויחיד, זכר ונקבה, זמנים, שורשים", "Hebrew"), ("משמעות של מילים וביטויים בעברית", "Hebrew"),
    ("חגים ומסורת יהודית", "Hebrew"), ("ספרות, שירה ותרבות ישראלית", "Hebrew"),
    ("טכנולוגיה ומחשבים לשימוש יומיומי", "Hebrew"), ("כתיבה: מכתבים, מיילים, סיכומים וניסוח מחדש", "Hebrew"),
    ("חשיבה לוגית וחידות קצרות", "Hebrew"), ("טבע, בעלי חיים ואיכות הסביבה", "Hebrew"),
    ("תרגום משפטים בין אנגלית לעברית", "Hebrew"), ("לימודים: הסברים פשוטים לתלמידים", "Hebrew"),
    ("everyday science (physics, chemistry, biology)", "English"), ("world history and geography", "English"),
    ("mental math and word problems, with the working shown", "English"),
    ("Python programming: small functions and explanations", "English"),
    ("logic puzzles and careful reasoning", "English"), ("writing help: emails, summaries, rewriting", "English"),
    ("כלכלה אישית: תקציב, משכורת, מסים והלוואות", "Hebrew"), ("מדעי כדור הארץ, מזג אוויר וחלל", "Hebrew"),
    ("מושגים בחשבון ובגאומטריה, מוסברים בפשטות", "Hebrew"), ("מחשבים ותכנות: מושגים בסיסיים", "Hebrew"),
    ("השוואות והבדלים בין מושגים דומים במדע ובחברה", "Hebrew"), ("ניסוח: הפוך משפט לרשמי, לקצר, לפשט", "Hebrew"),
]
MATH_TOPICS = [  # for `--math`: every answer is one number, so Python can check each one
    ("בעיות מילוליות בחשבון: קניות, עודף, חלוקה בין אנשים", "Hebrew"),
    ("אחוזים: הנחות, מע\"מ, עלייה וירידה במחיר, ריבית פשוטה", "Hebrew"),
    ("שברים ומספרים עשרוניים בחיי היומיום", "Hebrew"),
    ("זמן ויחידות: דקות, שעות, ימים, קילומטרים, ליטרים, המרות", "Hebrew"),
    ("מהירות, דרך וזמן", "Hebrew"),
    ("משוואות פשוטות וגילאים: מספרים עוקבים, סכומים, \"פי כמה\"", "Hebrew"),
    ("גאומטריה: היקף ושטח של מלבן, משולש ועיגול, נפח של קובייה", "Hebrew"),
    ("הסתברות וספירה בסיסית: קוביות, מטבעות, צירופים", "Hebrew"),
    ("סדרות של מספרים, חזקות ושורשים", "Hebrew"),
    ("ממוצע, יחס ופרופורציה", "Hebrew"),
    ("word problems: money, time, rates and percentages", "English"),
]
HARD_TOPICS = [  # for `--hard`: harder multi-step problems, still one number each so Python checks every answer
    ("בעיות מילוליות קשות בכמה שלבים: קניות עם הנחות, מע\"מ ועודף", "Hebrew"),
    ("בעיות הספק ועבודה משותפת: ברזים, פועלים, מכונות", "Hebrew"),
    ("בעיות תנועה: שני רכבים, נפגשים, עוקפים, הלוך וחזור", "Hebrew"),
    ("חידות היגיון שהתשובה להן היא מספר: ספירה, סדר, מי יושב איפה", "Hebrew"),
    ("קומבינטוריקה והסתברות: בחירות, סידורים, קוביות וקלפים", "Hebrew"),
    ("לוח שנה ושעון: כמה ימים בין תאריכים, איזו שעה תהיה, אזורי זמן", "Hebrew"),
    ("אחוזים בכמה שלבים: עלייה ואחר כך ירידה, ריבית דריבית, תערובות", "Hebrew"),
    ("אלגברה: מערכות של שתי משוואות מתוך סיפור, גילאים, ספרות של מספר", "Hebrew"),
    ("גאומטריה בכמה שלבים: פיתגורס, שטחים מורכבים, נפחים", "Hebrew"),
    ("סדרות חשבוניות והנדסיות, סכומים ודפוסים", "Hebrew"),
    ("multi-step word problems and logic puzzles with a numeric answer", "English"),
]
QUESTIONS_PROMPT = ("Write {n} varied, realistic questions that people ask an AI assistant about: {topic}. "
                    "Each must have one clear, correct answer that an expert would agree on (no opinions, no current "
                    "events, nothing about the asker's personal life). Mix easy and harder ones. Write them in {lang}. "
                    "Reply with ONLY a JSON array of strings.")
MATH_QUESTIONS_PROMPT = ("Write {n} varied math questions that people ask an AI assistant about: {topic}. Each must have "
                         "exactly one correct final answer that is a single number (no ranges, no proofs, no opinions). "
                         "Mix easy, medium and harder multi-step ones. Write them in {lang}. "
                         "Reply with ONLY a JSON array of strings.")
CODE_TOPICS = [  # for `--code`: every answer's code is run against tests written separately
    ("Python: פונקציות על מחרוזות וטקסט (כולל עברית)", "Hebrew"), ("Python: רשימות, מילונים וקבוצות", "Hebrew"),
    ("Python: אלגוריתמים - מיון, חיפוש, רקורסיה, תכנות דינמי", "Hebrew"),
    ("Python: תיקון באג בקוד נתון (הקוד מופיע בשאלה)", "Hebrew"), ("Python: מחלקות ואובייקטים", "Hebrew"),
    ("Python: עיבוד נתונים - CSV, JSON, תאריכים ושעות, ספירה וקיבוץ", "Hebrew"),
    ("Python: string processing, parsing and validation", "English"),
    ("Python: algorithms - graphs, intervals, two pointers, dynamic programming", "English"),
    ("Python: fix the bug in the given code (include the buggy code in the question)", "English"),
    ("Python: refactor or complete the given code (include the code in the question)", "English"),
    ("Python: classes, iterators, generators and decorators", "English"),
    ("Python: data wrangling with dicts, lists, collections, itertools, datetime", "English"),
]
CODE_QUESTIONS_PROMPT = ("Write {n} varied, realistic programming tasks that people ask an AI assistant about: {topic}. "
                         "Each asks for ONE Python function (or class) and states its exact name and parameters, e.g. "
                         "`def merge_intervals(intervals):`, and exactly what it must return, so it can be tested "
                         "automatically (no input(), no files, no network, no printing as the result, standard library "
                         "only). Mix easy, medium and hard ones. Write the request in {lang} (code names in English). "
                         "Reply with ONLY a JSON array of strings.")
TESTS_PROMPT = ("Write 6-10 Python assert statements that check a correct solution to this task, including edge cases. "
                "Call the function (or class) exactly as the task names it; do not define it. Use only the standard "
                "library. Reply with only the code.\n\nTask: {question}")
HARD_QUESTIONS_PROMPT = ("Write {n} varied, genuinely challenging problems that people ask an AI assistant about: {topic}. "
                         "Each needs 2-4 steps of reasoning and has exactly one correct final answer that is a single "
                         "number (no ranges, no proofs, no opinions, no trick questions). Write them in {lang}, clearly "
                         "and naturally. Reply with ONLY a JSON array of strings.")
HEQ_ANSWER = ("Answer the question from the passage, in one or two full Hebrew sentences. Use only the passage.\n\n"
              "Passage:\n\"\"\"\n{context}\n\"\"\"\n\nQuestion: {question}")
JUDGE_PROMPT = (
    "You are checking an answer before it is used to teach a smaller AI model. Be strict: a wrong fact, a wrong "
    "number, an unsupported claim, a missing part of the question, or bad language (spelling or grammar mistakes, "
    "words in the wrong language or alphabet) all mean it fails.\n\n"
    "{context}Question:\n{question}\n\nAnswer A:\n{a}\n\nAnswer B (written separately, for comparison):\n{b}\n\n"
    "Reply with ONLY a JSON object: {{\"agree\": true/false (do A and B agree on every fact, number and conclusion? "
    "true if B is not an answer), "
    "\"correct\": true/false (is A fully correct?), \"complete\": true/false (does A answer everything asked?), "
    "\"language_ok\": true/false (is A's language correct and natural?), \"problems\": \"short note\"}}")
JUDGE_FAST_PROMPT = (
    "You are checking an answer before it is used to teach a smaller AI model. Be strict: a wrong fact, a wrong "
    "number, a wrong name, an unsupported claim, a missing part of the question, or bad language (spelling or grammar "
    "mistakes, words in the wrong language or alphabet) all mean it fails.\n\n"
    "{context}Question:\n{question}\n\nAnswer A:\n{a}\n\nAnswer B (written separately, for comparison):\n{b}\n\n"
    "First check A briefly, in at most 6 short lines starting with CHECK: (each fact, name, number or step, and the "
    "language). Then, on the last line, ONLY a JSON object: {{\"agree\": true/false (do A and B agree on every fact, "
    "number and conclusion? true if B is not an answer), \"correct\": true/false, \"complete\": true/false, "
    "\"language_ok\": true/false, \"problems\": \"short note\"}}")
PYTHON_PROMPT = ("Write a short Python program that computes the final numeric answer to this question and prints "
                 "ONLY that number. Reply with only the code.\n\nQuestion: {question}")
BANNED = re.compile(r"upload|העלה קובץ|העלו קובץ|הוסף קובץ|add a file|as an ai|כמודל שפה|I'm an AI|אני מודל",
                    re.IGNORECASE)
HEBREW = re.compile(r"[\u0590-\u05FF]")
FOREIGN = re.compile(r"[\u0600-\u06FF\u0400-\u04FF\u3040-\u30FF\u4E00-\u9FFF]")  # Arabic, Cyrillic, Japanese, Chinese


def home() -> Path:
    return paths.home() / "train" / "general"


@dataclass
class Item:
    id: str
    source: str            # heq | topics
    question: str
    lang: str = "Hebrew"
    context: str = ""      # HeQ passage
    title: str = ""
    gold: list[str] = field(default_factory=list)
    math: bool = False     # the answer is one number: always checked with Python
    code: bool = False     # a programming task: the answer's code must pass tests written separately
    tests: str = ""        # those tests (asserts), written once per task
    probe: str = ""        # the small model's own answer (with `probe`): if it's already right, nothing to teach


@dataclass
class Verdict:
    ok: bool
    reason: str = ""
    answer: str = ""
    seconds: float = 0.0


# --- the checks that need no model -----------------------------------------------------------------------------

def _words(s: str) -> set[str]:
    return set(re.findall(r"[\w\u0590-\u05FF]{2,}", s.lower()))


_EVAL = [(_words(i.question), i.question) for i in EVAL_ITEMS]


def near_benchmark(question: str) -> bool:
    """Close to a benchmark question: never train on it, or the score would lie."""
    w = _words(question)
    if not w:
        return False
    return any(len(w & e) / max(1, len(w | e)) >= 0.5 or q.strip() in question for e, q in _EVAL)


def clean_reason(question: str, answer: str, lang: str, cut_off: bool) -> str:
    """Why an answer is unusable, or "" if it passes the mechanical checks."""
    a = answer.strip()
    if cut_off:
        return "cut off"
    if len(a) < 2 or len(a) > 3000:
        return "length"
    if BANNED.search(a):
        return "asks for a file / talks about itself"
    if FOREIGN.search(a):
        return "foreign alphabet"
    if lang == "Hebrew":
        letters = re.findall(r"[^\W\d_]", re.sub(r"```.*?```|`[^`]*`", "", a, flags=re.S))
        if letters and sum(bool(HEBREW.match(c)) for c in letters) / len(letters) < 0.6:
            return "not in Hebrew"
    return ""


_VOCAB: set[str] = set()
PREFIXES = "והבלמשכ"


def vocab() -> set[str]:
    """Every Hebrew word in the HeQ passages (~74k distinct words of Wikipedia/Geektime text written by people), plus
    the words of Hebrew subtitles seen at least 3 times (~450k). With HeQ alone, correct answers about science were
    thrown away for words like אוקיינוסים, קפאין and המוגלובין (64 of ~95 topic rejections).
    Spelling is checked against this, not against a model: the brain misspells some words the same way every time
    (it wrote "בן-גריון" for בן-גוריון in both answers, and both reviews passed it)."""
    if not _VOCAB:
        subs = subtitle_words_file()
        if subs is not None:
            for line in subs.open(encoding="utf-8"):
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit() and int(parts[1]) >= SUBTITLE_MIN_COUNT:
                    _VOCAB.update(re.findall(r"[\u05D0-\u05EA]+", parts[0]))
        path = paths.home() / "research" / "heq-train-v1.1.json"
        if path.exists():
            for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
                for para in article["paragraphs"]:
                    _VOCAB.update(re.findall(r"[\u05D0-\u05EA]+", para["context"]))
                    for qa in para["qas"]:
                        _VOCAB.update(re.findall(r"[\u05D0-\u05EA]+", qa.get("question", "")))
    return _VOCAB


def subtitle_words_file(download: bool = False) -> Path | None:
    path = paths.home() / "research" / "he-words-opensubtitles2018.txt"
    if download and not (path.exists() and path.stat().st_size == SUBTITLE_WORDS[1]):
        from smarkv import net
        net.download(SUBTITLE_WORDS[0], path, SUBTITLE_WORDS[1], SUBTITLE_WORDS[2])
    return path if path.exists() else None


def _known(word: str, extra: set[str], words: set[str]) -> bool:
    if word in words or word in extra:
        return True
    for k in (1, 2, 3):  # up to three prefix letters: ו+ש+ב...
        if len(word) - k >= 2 and all(c in PREFIXES for c in word[:k]) and (word[k:] in words or word[k:] in extra):
            return True
    return False


def unknown_words(answer: str, *context: str) -> list[str]:
    """Hebrew words of 3+ letters that appear nowhere in real Hebrew text we have, nor in the question/passage."""
    words = vocab()
    if not words:
        return []
    extra = set(re.findall(r"[\u05D0-\u05EA]+", " ".join(context)))
    text = re.sub(r"```.*?```|`[^`]*`", " ", answer, flags=re.S)
    return [w for w in dict.fromkeys(re.findall(r"[\u05D0-\u05EA]+", text)) if len(w) >= 3 and not _known(w, extra, words)]


def _norm(s: str) -> str:
    s = re.sub(r"[\u0591-\u05C7]", "", s)                 # niqqud and cantillation
    s = re.sub(r"[\"'`׳״.,:;!?()\[\]{}\-–—]", " ", s)
    return " ".join(s.split()).lower()


def has_gold(answer: str, gold: list[str]) -> bool:
    a = _norm(answer)
    for g in gold:
        g = _norm(g)
        if not g:
            continue
        if g in a:
            return True
        words = g.split()  # long spans: most of the words is enough (the answer may rephrase a little)
        if len(words) >= 4 and sum(w in a for w in words) / len(words) >= 0.8:
            return True
    return False


_NUM = r"(?:(?<![\w)\]])-)?\d[\d,]*(?:\.\d+)?"  # "ב-30" and "50-20" are not negative numbers
ANSWER_WORDS = re.compile(r"תשובה|התשובה|לסיכום|answer", re.IGNORECASE)


def _numbers(text: str) -> list[float]:
    out = []
    for n in re.findall(_NUM, text.replace("−", "-")):
        try:
            out.append(float(n.replace(",", "")))
        except ValueError:
            continue
    return out


def final_number(text: str) -> float | None:
    """The answer's final number: the first number in the last bold part ("**12 שעות** לייצר 500 חלקים" is 12, not
    500), else in the last line that says "answer", else the last number in the text."""
    text = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", text)
    bold = [b for b in re.findall(r"\*\*(.+?)\*\*", text, re.S)
            if _numbers(b) and not re.match(r"\s*\d+[.)]\s", b) and not b.strip().endswith(":")]
    if bold:
        return _numbers(bold[-1])[0]
    lines = [ln for ln in text.splitlines() if ANSWER_WORDS.search(ln)]
    for ln in reversed(lines):
        after = ln[ANSWER_WORDS.search(ln).end():]
        if _numbers(after):
            return _numbers(after)[0]
    nums = _numbers(text)
    return nums[-1] if nums else None


def _same(x: float | None, y: float | None) -> bool:
    return x is not None and y is not None and abs(x - y) <= 1e-6 * max(1.0, abs(x), abs(y))


# --- sources ---------------------------------------------------------------------------------------------------

def heq_items(limit: int, seed: int = 7) -> list[Item]:
    """Human-checked, answerable HeQ questions (one pinned, verified download, cached)."""
    from smarkv import net

    path = paths.home() / "research" / "heq-train-v1.1.json"
    if not (path.exists() and path.stat().st_size == HEQ_FILE[1]):
        net.download(HEQ_FILE[0], path, HEQ_FILE[1], HEQ_FILE[2])
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    out = []
    for article in data:
        title = article.get("title", "")
        for para in article["paragraphs"]:
            for qa in para["qas"]:
                if qa.get("question quality") not in HEQ_GOOD or str(qa.get("is_impossible")) != "False":
                    continue
                try:
                    answers = ast.literal_eval(qa["answers"]) if isinstance(qa["answers"], str) else qa["answers"]
                except (ValueError, SyntaxError):
                    continue
                gold = [a["text"] for a in answers if a.get("text", "").strip()]
                if gold and qa.get("question", "").strip():
                    out.append(Item(f"heq-{qa['id']}", "heq", qa["question"].strip(), "Hebrew",
                                    para["context"].strip(), title, gold))
    random.Random(seed).shuffle(out)
    return out[:limit]


def topic_items(server, per_topic: int, seed: int, math: bool = False, hard: bool = False,
                code: bool = False) -> list[Item]:
    """`per_topic` questions for each topic, asked for 12 at a time (longer lists get repetitive)."""
    out: dict[str, Item] = {}
    prompt = (CODE_QUESTIONS_PROMPT if code else HARD_QUESTIONS_PROMPT if hard else MATH_QUESTIONS_PROMPT if math
              else QUESTIONS_PROMPT)
    math = (math or hard) and not code
    for topic, lang in (CODE_TOPICS if code else HARD_TOPICS if hard else MATH_TOPICS if math else TOPICS):
        for r_seed in range(seed, seed + -(-per_topic // 12)):
            r = server.chat([{"role": "user", "content": prompt.format(n=min(12, per_topic), topic=topic, lang=lang)}],
                            thinking=False, max_tokens=2000, temperature=0.9, seed=r_seed)
            for q in json_array(r["content"]):
                q = str(q).strip()
                if 8 < len(q) < (1500 if code else 400):
                    if code and not re.search(r"\bdef \w+|\bclass \w+|`\w+\(", q):
                        continue  # no function name: it couldn't be tested
                    source = "code" if code else "hard" if hard else "math" if math else "topics"
                    prefix = "code-" if code else "math-" if math else "topic-"
                    i = Item(prefix + hashlib.sha1(q.encode()).hexdigest()[:12], source, q, lang, math=math, code=code)
                    out.setdefault(i.id, i)
    return list(out.values())


# --- one item through every check -----------------------------------------------------------------------------

def _messages(it: Item, prompt: str | None = None) -> list[dict]:
    user = HEQ_ANSWER.format(context=it.context, question=it.question) if it.context else it.question
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt or user}]


def _thinks(it: Item) -> bool:
    if it.context or it.math or it.code:
        # Math is answered without thinking mode: Python checks the number anyway, and a thought-through answer
        # took up to 4000 tokens (~4 minutes). The short, worked answer is also what the fast model should learn.
        # The same for code: the tests decide.
        return False
    d = router.route([{"role": "user", "content": it.question}]).domain
    return d in ("math", "code") or effort.detect(it.question).level in ("deep", "max")


JUDGE_TOKENS = 1800
JUDGE_FAST = True  # short written checks instead of thinking mode (measured: see _judge)


def _judge(server, it: Item, a: str, b: str, seed: int, fast: bool | None = None) -> tuple[bool, str]:
    """One strict review. fast (default): a few written CHECK lines, then the verdict, without thinking mode. With
    thinking mode, reviews of ambiguous questions thought past 1800-3000 tokens (3-6 minutes) and gave no verdict."""
    fast = JUDGE_FAST if fast is None else fast
    ctx = f"Passage the answer must be based on:\n\"\"\"\n{it.context}\n\"\"\"\n\n" if it.context else ""
    prompt = (JUDGE_FAST_PROMPT if fast else JUDGE_PROMPT).format(context=ctx, question=it.question, a=a, b=b)
    r = server.chat([{"role": "user", "content": prompt}], thinking=not fast,
                    max_tokens=800 if fast else JUDGE_TOKENS, temperature=0.3, seed=seed)
    if r.get("cut_off") or not r["content"].strip():
        # A review that can't decide means the item isn't clear enough to teach: reject it, and early.
        return False, f"review {seed}: undecided (thought too long)"
    found = re.findall(r"\{[^{}]*\}", r["content"], re.S)
    try:
        v = json.loads(found[-1]) if found else {}
    except ValueError:
        v = {}
    for k in ("agree", "correct", "complete", "language_ok"):
        if v.get(k) is not True:
            return False, f"review {seed}: {k} ({str(v.get('problems', ''))[:120]})"
    return True, ""


def _answer(server, it: Item, seed: int) -> tuple[str, bool]:
    think = _thinks(it)
    r = server.chat(_messages(it), thinking=think, max_tokens=4000 if think or it.code else 1500, temperature=0.6,
                    seed=seed)
    return re.sub(r"<think>.*?</think>", "", r["content"], flags=re.S).strip(), r.get("cut_off", False)


def small_knows(it: Item, number: float | None = None) -> bool:
    """The small model's own answer (it.probe) is already right: nothing to teach on this question."""
    if not it.probe:
        return False
    if it.gold:
        return has_gold(it.probe, it.gold)
    return number is not None and _same(final_number(it.probe), number)


def code_of(answer: str) -> str:
    """The Python in an answer: its ```python blocks, joined (the solution, maybe with a usage example)."""
    blocks = re.findall(r"```(?:python|py|python3)?[ \t]*\n(.*?)```", answer, re.S)
    return "\n\n".join(b for b in blocks if re.search(r"^\s*(def|class|import|from) ", b, re.M))


PASSED = "ALL TESTS PASSED"


def passes_tests(answer: str, tests: str) -> tuple[bool, str]:
    code = code_of(answer)
    if not code:
        return False, "no Python code in the answer"
    out = run_python(f"{code}\n\n# --- tests ---\n{tests}\nprint({PASSED!r})")
    if out.ok and PASSED in out.stdout:
        return True, ""
    tail = (out.stderr or out.stdout or "").strip().splitlines()[-1:] or ["no output"]
    return False, f"fails the tests ({tail[0][:100]})"


def write_tests(server, it: Item) -> str:
    r = server.chat([{"role": "user", "content": TESTS_PROMPT.format(question=it.question)}],
                    thinking=False, max_tokens=1500, temperature=0.2, seed=5)["content"]
    return (re.findall(r"```(?:python|py)?\s*\n(.*?)```", r, re.S) or [r])[0].strip()


def check_code(server, it: Item) -> Verdict:
    """A programming task: the answer's code must pass tests the brain wrote separately (never seeing the answer),
    run for real in the sandbox. If the small model's own code already passes, there's nothing to teach."""
    t0 = time.monotonic()

    def no(reason: str, answer: str = "") -> Verdict:
        return Verdict(False, reason, answer, round(time.monotonic() - t0, 1))

    a, cut = _answer(server, it, 1)
    why = clean_reason(it.question, a, it.lang, cut)
    if why:
        return no(why, a)
    if it.lang == "Hebrew":
        odd = unknown_words(a, it.question)
        if odd:
            return no(f"unknown or misspelled words: {' '.join(odd[:6])}", a)
    it.tests = it.tests or write_tests(server, it)
    if it.tests.count("assert") < 3:
        return no("too few tests", a)
    ok, why = passes_tests(a, it.tests)
    if not ok:
        return no(why, a)
    if it.probe and passes_tests(it.probe, it.tests)[0]:
        return no("skip: the small model already answers it", a)
    ok, why = _judge(server, it, a, "(not written: the code passed tests that were written separately)", 11)
    if not ok:
        return no(why, a)
    return Verdict(True, "", a, round(time.monotonic() - t0, 1))


def check_item(server, it: Item) -> Verdict:
    """Cheapest checks first: a bad answer is thrown away before the second answer and the reviews are written."""
    t0 = time.monotonic()

    def no(reason: str, answer: str = "") -> Verdict:
        return Verdict(False, reason, answer, round(time.monotonic() - t0, 1))

    if near_benchmark(it.question):
        return no("close to a benchmark question")
    if it.code:
        return check_code(server, it)
    if it.gold and small_knows(it):
        return no("skip: the small model already answers it")
    a, cut = _answer(server, it, 1)
    why = clean_reason(it.question, a, it.lang, cut)
    if why:
        return no(why, a)
    if it.lang == "Hebrew":
        odd = unknown_words(a, it.question, it.context, " ".join(it.gold))
        if odd:
            return no(f"unknown or misspelled words: {' '.join(odd[:6])}", a)
    if it.gold and not has_gold(a, it.gold):
        return no(f"misses the marked answer ({it.gold[0][:60]})", a)
    is_math = it.math or (router.route([{"role": "user", "content": it.question}]).domain == "math" and not it.context)
    na = None
    if is_math:
        na = final_number(a)
        code = server.chat([{"role": "user", "content": PYTHON_PROMPT.format(question=it.question)}],
                           thinking=False, max_tokens=800, temperature=0.2)["content"]
        code = (re.findall(r"```(?:python|py)?\s*\n(.*?)```", code, re.S) or [code])[0]
        out = run_python(code)
        if not out.ok or not _same(final_number(out.stdout), na):
            return no(f"Python got {final_number(out.stdout) if out.ok else 'an error'}, the answer says {na}", a)
        if small_knows(it, na):
            return no("skip: the small model already answers it", a)
    b, cut = _answer(server, it, 2)
    why = clean_reason(it.question, b, it.lang, cut)
    if why:
        return no(f"second answer: {why}", a)
    if is_math and not _same(na, final_number(b)):
        return no(f"the two answers disagree on the number ({na} vs {final_number(b)})", a)
    for seed in ((11,) if is_math else (11, 12)):  # strict reviews (math: Python and two answers agree already)
        ok, why = _judge(server, it, a, b, seed)
        if not ok:
            return no(why, a)
    return Verdict(True, "", a, round(time.monotonic() - t0, 1))


def probe(server, items: list[Item], cancel: Callable[[], bool] | None = None) -> Iterator[int]:
    """The small model answers each question once, the way it answers in chat (no thinking, temperature 0.7)."""
    for n, it in enumerate(items, 1):
        if cancel and cancel():
            return
        r = server.chat(_messages(it), thinking=False, max_tokens=1024, temperature=0.7, seed=n)
        it.probe = r["content"].strip()
        yield n


# --- the whole run ----------------------------------------------------------------------------------------------

def build(gov, target: int = 300, heq_share: float = 0.4, per_topic: int = 12, hours: float | None = None,
          cancel: Callable[[], bool] | None = None, seed: int = 7, math: bool = False, hard: bool = False,
          probe_small: bool = False, code: bool = False, heq_limit: int | None = None) -> Iterator[dict]:
    """Write verified examples until `target` are kept (or `hours` pass). Yields progress events.
    math: only math questions. hard: add harder multi-step problems (with math: math and hard problems only;
    without: everything mixed). code: add programming tasks (code run against tests). probe_small: skip what the
    small model already answers right."""
    d = home()
    d.mkdir(parents=True, exist_ok=True)
    kept_f, rej_f, skip_f, done_f = d / "verified.jsonl", d / "rejected.jsonl", d / "skipped.jsonl", d / "done.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    kept = sum(1 for _ in kept_f.open(encoding="utf-8")) if kept_f.exists() else 0
    start_kept = kept
    t_end = time.monotonic() + hours * 3600 if hours else None  # counts the setup too (writing questions, probing)
    subtitle_words_file(download=True)
    model, _ = gov.model_for(effort.LEVELS["deep"])
    server = gov.ensure(model)
    yield {"event": "status", "text": f"Teacher: {model.id}. {kept} verified examples so far."}

    s2 = seed + len(done)
    qfile = d / "queue.jsonl"
    cached = []
    if qfile.exists():  # a stopped run's questions (and the small model's tries): no need to write them again
        try:
            cached = [Item(**json.loads(x)) for x in qfile.read_text(encoding="utf-8").splitlines() if x.strip()]
        except (TypeError, ValueError):
            cached = []
        cached = [i for i in cached if i.id not in done]
    if cached:
        queue = cached
        yield {"event": "status", "text": f"Continuing the saved queue: {len(queue)} questions left."}
    elif math:  # math only: no HeQ; enough questions that about half passing still reaches `target`
        queue, per_topic = [], max(per_topic, -(-(target - kept) * 2 // (len(MATH_TOPICS) + len(HARD_TOPICS) * hard)))
        yield {"event": "status", "text": f"Math only: writing {per_topic} questions on each math topic..."}
        topics = topic_items(server, per_topic, s2, math=True)
    else:
        n_heq = int(target * heq_share * (8 if probe_small else 3))
        n_heq = min(n_heq, heq_limit or n_heq)
        queue = [i for i in heq_items(n_heq + sum(x.startswith("heq-") for x in done), seed) if i.id not in done][:n_heq]
        yield {"event": "status", "text": f"{len(queue)} human-checked HeQ questions ready; writing topic questions..."}
        topics = topic_items(server, per_topic, s2)
        if hard:
            topics += topic_items(server, max(6, per_topic // 2), s2, math=True)
    if not cached:
        if hard:
            yield {"event": "status", "text": "Writing harder multi-step problems..."}
            topics += topic_items(server, per_topic, s2, hard=True)
        if code:
            yield {"event": "status", "text": "Writing programming tasks..."}
            topics += topic_items(server, per_topic, s2, code=True)
        topics = [i for i in topics if i.id not in done]
        random.Random(seed).shuffle(topics)  # topics mixed, so a short run still covers all of them
        queue = [i for i in _interleave(queue, topics) if not near_benchmark(i.question)]
    yield {"event": "status", "text": f"{len(queue)} questions in the queue."}

    if probe_small and not cached:
        small = gov.installed("instant")
        tested = [i for i in queue if i.gold or i.math or i.code]
        if small is None:
            yield {"event": "status", "text": "No small model installed: not testing it first."}
        elif tested:
            yield {"event": "status", "text": f"The small model ({small.id}) tries {len(tested)} questions first..."}
            s_server = gov.ensure(small)
            for n in probe(s_server, tested, cancel):
                if n % 50 == 0 or n == len(tested):
                    yield {"event": "status", "text": f"  small model answered {n}/{len(tested)}"}
            server = gov.ensure(model)
            heq_easy = sum(1 for i in tested if i.gold and small_knows(i))
            yield {"event": "status", "text": f"It already answers {heq_easy} of the "
                                              f"{sum(1 for i in tested if i.gold)} passage questions; those are skipped."}

    qfile.write_text("".join(json.dumps(asdict(i), ensure_ascii=False) + "\n" for i in queue), encoding="utf-8")
    reasons: dict[str, int] = {}
    skipped = 0
    for n, it in enumerate(queue, 1):
        if kept >= target or (cancel and cancel()) or (t_end and time.monotonic() > t_end):
            break
        v = check_item(server, it)
        rec = {**asdict(it), "answer": v.answer, "reason": v.reason, "seconds": v.seconds}
        if v.ok:
            source = (it.title or "passage", it.context) if it.context else None
            with kept_f.open("a", encoding="utf-8") as f:
                f.write(json.dumps({**train_data.example(it.question, v.answer, source), "id": it.id,
                                    "source": it.source}, ensure_ascii=False) + "\n")
            kept += 1
        elif v.reason.startswith("skip:"):
            skipped += 1
            with skip_f.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        else:
            key = v.reason.split(" (")[0].split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            with rej_f.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with done_f.open("a") as f:
            f.write(it.id + "\n")
        done.add(it.id)
        yield {"event": "item", "n": n, "of": len(queue), "kept": kept, "ok": v.ok, "reason": v.reason,
               "seconds": v.seconds, "source": it.source, "reasons": reasons, "skipped": skipped}
    if all(i.id in done for i in queue):
        qfile.unlink(missing_ok=True)  # finished: the next run writes new questions
    yield {"event": "done", "kept": kept, "new": kept - start_kept, "skipped": skipped, "file": str(kept_f),
           "reasons": reasons}


def _interleave(a: list[Item], b: list[Item]) -> list[Item]:
    out = []
    for i in range(max(len(a), len(b))):
        out += ([a[i]] if i < len(a) else []) + ([b[i]] if i < len(b) else [])
    return out


def verified_examples() -> list[dict]:
    f = home() / "verified.jsonl"
    if not f.exists():
        return []
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
