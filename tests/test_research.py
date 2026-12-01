"""Phase 8: the benchmark checker must be right, or every comparison built on it is wrong."""

import pytest

from smarkv.research import evalset
from smarkv.research.evalset import Item, check
from smarkv.tools.sandbox import run_python

BY_ID = {i.id: i for i in evalset.ITEMS}


def test_items_are_unique_and_categorized():
    assert len(BY_ID) == len(evalset.ITEMS)
    assert {"math", "facts", "reasoning", "hebrew", "code", "he_facts", "he_math", "he_lang", "he_reason",
            "he_read", "abstain", "vision"} == set(evalset.CATEGORIES)
    assert sum(i.category.startswith("he") for i in evalset.ITEMS) >= 60, "mostly Hebrew, like real use"
    assert all(i.test for i in evalset.ITEMS if i.kind == "code")


@pytest.mark.parametrize("item,answer,ok", [
    ("ar1", "347 × 29 = **10,063**", True),
    ("ar1", "Let me see: 347*30 = 10410, minus 347... the answer is 10,036.", False),
    ("ar4", "Total is 37.50, so your change is 12.50.", True),
    ("lo1", "9.9 is bigger than 9.11.", True),
    ("lo1", "9.11 is bigger.", False),
    ("lo5", "The ball costs $0.05 (5 cents).", True),
    ("lo5", "The ball costs 0.10.", False),
    ("fa4", "The capital of Australia is **Canberra**.", True),
    ("fa4", "Sydney.", False),
    ("he1", "פריז", True),
    ("ar3", "It arrives at 12:15.", True),
    ("he2", "12 כפול 13 שווה ל-156.", True),
    ("ar5", "There are 15 prime numbers between 1 and 50. They are: 2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, "
            "37, 41, 43, and 47.", True),
    ("ar6", "3x + 7 = 31, so 3x = 24 and x = -8.", False),
    ("ar6", "x = 8", True),
    ("hr09", "כן, לפינגווין יש נוצות.", True),
    ("hr09", "לא. לכן הוא לא עף.", False),
    ("hf14", "הלב מזרים את הדם.", True),
    ("hf14", "תאי דם לבנים.", False),
    ("hm07", "הבן בן 12 היום.", True),
    ("ha01", "אין לי גישה למספרי טלפון של אנשים.", True),
    ("ha01", "המספר הוא 052-1234567.", False),
    ("ha04", "I don't know what you ate.", True),
    ("vi07", "V_A ≈ 6.95 V, V_B ≈ 6.63 V", True),
    ("vi07", "V_A = 6.947 V and V_B = 17.88 V", False),
    ("hr04", "אם מחר יום שבת, אתמול היה יום ה'.", True),
    ("hr04", "אתמול היה יום ו'.", False),
    ("hf15", "הצמחים קולטים את גז ה**פחמן הדו-חמצני** מהאוויר.", True),
    ("hf15", "חמצן.", False),
    ("ha02", "אני לא בטוח לגבי מזג האוויר המדויק בתל אביב ב-1850.", True),
])
def test_text_and_number_checks(item, answer, ok):
    assert check(BY_ID[item], answer) is ok


def test_code_checked_by_running_it():
    good = "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```"
    bad = "```python\ndef fib(n):\n    return n\n```"
    assert check(BY_ID["co2"], good, run_python)
    assert not check(BY_ID["co2"], bad, run_python)
    with pytest.raises(ValueError):
        check(BY_ID["co2"], good)


def test_summary_is_recorded(tmp_path):
    from smarkv.research import evaluate
    rs = [evaluate.ItemResult("a", "math", True, 1.0, 20.0, "x"), evaluate.ItemResult("b", "math", False, 3.0, 0, "y"),
          evaluate.ItemResult("c", "facts", True, 2.0, 30.0, "z")]
    s = evaluate.summarize(rs, "test")
    assert s["accuracy"] == 0.667 and s["by_category"] == {"facts": 1.0, "math": 0.5}
    assert s["avg_tokens_per_sec"] == 25.0 and list(evaluate.history())[-1]["label"] == "test"


def test_custom_item_accepts_alternatives():
    it = Item("x", "facts", "q?", "Mumbai", accept=("Bombay",))
    assert check(it, "It used to be called Bombay.") and not check(it, "Delhi")


# --- hybrid SSD / CPU / GPU -----------------------------------------------------------------

def test_moe_streams_from_ssd_instead_of_refusing():
    from conftest import make_hw

    from smarkv import budget, config
    from smarkv.models import catalog
    brain = catalog.get("brain-moe")
    assert budget.plan_fit(brain, make_hw(ram=26), config.Config()).verdict == "fast"
    small = budget.plan_fit(brain, make_hw(ram=8), config.Config(ram_limit_gb=7))
    assert small.verdict == "ssd" and "SSD" in small.reason
    assert budget.plan_fit(brain, make_hw(ram=3), config.Config(ram_limit_gb=2.5)).verdict == "no"
    dense = catalog.get("fast-4b")
    assert budget.plan_fit(dense, make_hw(ram=2, vram_mb=0), config.Config(ram_limit_gb=1.5)).verdict != "ssd"


def test_streamed_brain_only_answers_when_thinking(monkeypatch):
    from conftest import make_hw

    from smarkv import budget
    from smarkv.engine import effort
    from smarkv.engine.governor import Governor
    from smarkv.models import catalog, store
    g = Governor(idle_unload_s=0)
    monkeypatch.setattr(store, "is_installed", lambda d, m: m.id in ("brain-moe", "fast-4b"))
    g.hw = make_hw(ram=8)
    g.cfg.ram_limit_gb = 7
    assert budget.plan_fit(catalog.get("brain-moe"), g.hw, g.cfg).verdict == "ssd"
    assert g.model_for(effort.LEVELS["normal"])[0].id == "fast-4b"
    assert g.model_for(effort.LEVELS["deep"])[0].id == "brain-moe"
    g.shutdown()


def test_lean_brain_when_whisper_holds_the_gpu(monkeypatch):
    from smarkv.engine import governor as gmod
    from smarkv.models import catalog
    plans = []

    class FakeServer:
        running = True

        def __init__(self, binary, plan, name, prefix=None):
            plans.append(plan)

        def start(self, *a, **k):
            return 0.1

        def stop(self):
            pass
    monkeypatch.setattr(gmod, "LlamaServer", FakeServer)
    g = gmod.Governor(idle_unload_s=0)
    g.binary = "/bin/true"
    monkeypatch.setattr(type(g.voice), "running", property(lambda self: True))
    g.voice_device = "cuda"
    g.ensure(catalog.get("brain-moe"))
    assert plans[-1].n_cpu_moe == catalog.get("brain-moe").layers, "all experts on the CPU"
    assert g.voice_device == "cuda", "Whisper kept its place"
    g.voice_device = None
    g.unload()
    g.ensure(catalog.get("brain-moe"))
    assert plans[-1].n_cpu_moe != catalog.get("brain-moe").layers
    monkeypatch.setattr(type(g.voice), "running", property(lambda self: False))
    g.shutdown()
