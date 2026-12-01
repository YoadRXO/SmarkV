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
  5. spelling: every Hebrew word must appear in real Hebrew text written by people (HeQ's passages)
  6. two independent reviews both say: correct, complete, good language
  7. not the same as (or close to) any benchmark question, so the score stays honest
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
QUESTIONS_PROMPT = ("Write {n} varied, realistic questions that people ask an AI assistant about: {topic}. "
                    "Each must have one clear, correct answer that an expert would agree on (no opinions, no current "
                    "events, nothing about the asker's personal life). Mix easy and harder ones. Write them in {lang}. "
                    "Reply with ONLY a JSON array of strings.")
MATH_QUESTIONS_PROMPT = ("Write {n} varied math questions that people ask an AI assistant about: {topic}. Each must have "
                         "exactly one correct final answer that is a single number (no ranges, no proofs, no opinions). "
                         "Mix easy, medium and harder multi-step ones. Write them in {lang}. "
                         "Reply with ONLY a JSON array of strings.")
HEQ_ANSWER = ("Answer the question from the passage, in one or two full Hebrew sentences. Use only the passage.\n\n"
              "Passage:\n\"\"\"\n{context}\n\"\"\"\n\nQuestion: {question}")
JUDGE_PROMPT = (
    "You are checking an answer before it is used to teach a smaller AI model. Be strict: a wrong fact, a wrong "
    "number, an unsupported claim, a missing part of the question, or bad language (spelling or grammar mistakes, "
    "words in the wrong language or alphabet) all mean it fails.\n\n"
    "{context}Question:\n{question}\n\nAnswer A:\n{a}\n\nAnswer B (written separately, for comparison):\n{b}\n\n"
    "Reply with ONLY a JSON object: {{\"agree\": true/false (do A and B agree on every fact, number and conclusion?), "
    "\"correct\": true/false (is A fully correct?), \"complete\": true/false (does A answer everything asked?), "
    "\"language_ok\": true/false (is A's language correct and natural?), \"problems\": \"short note\"}}")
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
    """Every Hebrew word in the HeQ passages (~74k distinct words of Wikipedia/Geektime text written by people).
    Spelling is checked against this, not against a model: the brain misspells some words the same way every time
    (it wrote "בן-גריון" for בן-גוריון in both answers, and both reviews passed it)."""
    if not _VOCAB:
        path = paths.home() / "research" / "heq-train-v1.1.json"
        if path.exists():
            for article in json.loads(path.read_text(encoding="utf-8"))["data"]:
                for para in article["paragraphs"]:
                    _VOCAB.update(re.findall(r"[\u05D0-\u05EA]+", para["context"]))
                    for qa in para["qas"]:
                        _VOCAB.update(re.findall(r"[\u05D0-\u05EA]+", qa.get("question", "")))
    return _VOCAB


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


def final_number(text: str) -> float | None:
    nums = re.findall(r"-?\d[\d,]*(?:\.\d+)?", text.replace("−", "-"))
    for n in reversed(nums):
        try:
            return float(n.replace(",", ""))
        except ValueError:
            continue
    return None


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


def topic_items(server, per_topic: int, seed: int, math: bool = False) -> list[Item]:
    """`per_topic` questions for each topic, asked for 12 at a time (longer lists get repetitive)."""
    out: dict[str, Item] = {}
    prompt = MATH_QUESTIONS_PROMPT if math else QUESTIONS_PROMPT
    for topic, lang in (MATH_TOPICS if math else TOPICS):
        for r_seed in range(seed, seed + -(-per_topic // 12)):
            r = server.chat([{"role": "user", "content": prompt.format(n=min(12, per_topic), topic=topic, lang=lang)}],
                            thinking=False, max_tokens=2000, temperature=0.9, seed=r_seed)
            for q in json_array(r["content"]):
                q = str(q).strip()
                if 8 < len(q) < 400:
                    i = Item(("math-" if math else "topic-") + hashlib.sha1(q.encode()).hexdigest()[:12],
                             "math" if math else "topics", q, lang, math=math)
                    out.setdefault(i.id, i)
    return list(out.values())


# --- one item through every check -----------------------------------------------------------------------------

def _messages(it: Item, prompt: str | None = None) -> list[dict]:
    user = HEQ_ANSWER.format(context=it.context, question=it.question) if it.context else it.question
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": prompt or user}]


def _thinks(it: Item) -> bool:
    if it.context:
        return False
    if it.math:
        return True
    d = router.route([{"role": "user", "content": it.question}]).domain
    return d in ("math", "code") or effort.detect(it.question).level in ("deep", "max")


def _judge(server, it: Item, a: str, b: str, seed: int) -> tuple[bool, str]:
    ctx = f"Passage the answer must be based on:\n\"\"\"\n{it.context}\n\"\"\"\n\n" if it.context else ""
    r = server.chat([{"role": "user", "content": JUDGE_PROMPT.format(context=ctx, question=it.question, a=a, b=b)}],
                    thinking=True, max_tokens=3000, temperature=0.3, seed=seed)
    m = re.search(r"\{.*\}", r["content"], re.S)
    try:
        v = json.loads(m.group(0)) if m else {}
    except ValueError:
        v = {}
    for k in ("agree", "correct", "complete", "language_ok"):
        if v.get(k) is not True:
            return False, f"review {seed}: {k} ({str(v.get('problems', ''))[:120]})"
    return True, ""


def check_item(server, it: Item) -> Verdict:
    t0 = time.monotonic()

    def no(reason: str, answer: str = "") -> Verdict:
        return Verdict(False, reason, answer, round(time.monotonic() - t0, 1))

    if near_benchmark(it.question):
        return no("close to a benchmark question")
    think = _thinks(it)
    answers = []
    for seed in (1, 2):  # two independent answers
        r = server.chat(_messages(it), thinking=think, max_tokens=4000 if think else 1200, temperature=0.6, seed=seed)
        a = re.sub(r"<think>.*?</think>", "", r["content"], flags=re.S).strip()
        why = clean_reason(it.question, a, it.lang, r.get("cut_off", False))
        if why:
            return no(why, a)
        answers.append(a)
    a, b = answers
    if it.lang == "Hebrew":
        odd = unknown_words(a, it.question, it.context, " ".join(it.gold))
        if odd:
            return no(f"unknown or misspelled words: {' '.join(odd[:6])}", a)
    if it.gold and not has_gold(a, it.gold):
        return no(f"misses the marked answer ({it.gold[0][:60]})", a)
    if it.math or (router.route([{"role": "user", "content": it.question}]).domain == "math" and not it.context):
        na, nb = final_number(a), final_number(b)
        if not _same(na, nb):
            return no(f"the two answers disagree on the number ({na} vs {nb})", a)
        code = server.chat([{"role": "user", "content": PYTHON_PROMPT.format(question=it.question)}],
                           thinking=False, max_tokens=800, temperature=0.2)["content"]
        code = (re.findall(r"```(?:python|py)?\s*\n(.*?)```", code, re.S) or [code])[0]
        out = run_python(code)
        if not out.ok or not _same(final_number(out.stdout), na):
            return no(f"Python got {final_number(out.stdout) if out.ok else 'an error'}, the answer says {na}", a)
    for seed in (11, 12):  # two independent strict reviews
        ok, why = _judge(server, it, a, b, seed)
        if not ok:
            return no(why, a)
    return Verdict(True, "", a, round(time.monotonic() - t0, 1))


# --- the whole run ----------------------------------------------------------------------------------------------

def build(gov, target: int = 300, heq_share: float = 0.4, per_topic: int = 12, hours: float | None = None,
          cancel: Callable[[], bool] | None = None, seed: int = 7, math: bool = False) -> Iterator[dict]:
    """Write verified examples until `target` are kept (or `hours` pass). Yields progress events."""
    d = home()
    d.mkdir(parents=True, exist_ok=True)
    kept_f, rej_f, done_f = d / "verified.jsonl", d / "rejected.jsonl", d / "done.txt"
    done = set(done_f.read_text().split()) if done_f.exists() else set()
    kept = sum(1 for _ in kept_f.open(encoding="utf-8")) if kept_f.exists() else 0
    model, _ = gov.model_for(effort.LEVELS["deep"])
    server = gov.ensure(model)
    yield {"event": "status", "text": f"Teacher: {model.id}. {kept} verified examples so far."}

    if math:  # math only: no HeQ; enough questions that about half passing still reaches `target`
        queue, per_topic = [], max(per_topic, -(-(target - kept) * 2 // len(MATH_TOPICS)))
        yield {"event": "status", "text": f"Math only: writing {per_topic} questions on each of {len(MATH_TOPICS)} topics..."}
    else:
        queue = [i for i in heq_items(int(target * heq_share * 3), seed) if i.id not in done]
        yield {"event": "status", "text": f"{len(queue)} human-checked HeQ questions ready; writing topic questions..."}
    topics = [i for i in topic_items(server, per_topic, seed + len(done), math) if i.id not in done]
    if math:
        random.Random(seed).shuffle(topics)  # topics mixed, so a short run still covers all of them
    queue = _interleave(queue, topics)
    t_end = time.monotonic() + hours * 3600 if hours else None
    reasons: dict[str, int] = {}
    for n, it in enumerate(queue, 1):
        if kept >= target or (cancel and cancel()) or (t_end and time.monotonic() > t_end):
            break
        v = check_item(server, it)
        rec = {**asdict(it), "answer": v.answer, "reason": v.reason, "seconds": v.seconds}
        if v.ok:
            source = (it.title or "passage", it.context) if it.context else None
            with kept_f.open("a", encoding="utf-8") as f:
                f.write(json.dumps({**train_data.example(it.question, v.answer, source), "id": it.id},
                                   ensure_ascii=False) + "\n")
            kept += 1
        else:
            key = v.reason.split(" (")[0].split(":")[0]
            reasons[key] = reasons.get(key, 0) + 1
            with rej_f.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with done_f.open("a") as f:
            f.write(it.id + "\n")
        yield {"event": "item", "n": n, "of": len(queue), "kept": kept, "ok": v.ok, "reason": v.reason,
               "seconds": v.seconds, "source": it.source, "reasons": reasons}
    yield {"event": "done", "kept": kept, "file": str(kept_f), "reasons": reasons}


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
