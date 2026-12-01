import io
import tarfile
from pathlib import Path

import pytest
from conftest import make_hw

from smarkv import config
from smarkv.engine import effort, launch, runtime
from smarkv.engine.server import LaunchPlan
from smarkv.models import catalog


# --- difficulty detector -----------------------------------------------------------

@pytest.mark.parametrize("text,level", [
    ("hi", "instant"),
    ("שלום", "instant"),
    ("thanks!", "instant"),
    ("what's the capital of France", "instant"),
    ("Write me a short poem about the sea and the moon at night", "normal"),
    ("Prove that the square root of 2 is irrational, step by step", "deep"),
    ("תפתור את המשוואה 3x + 5 = 20", "deep"),
    ("Debug this:\n```python\ndef f(x): return x/0\n```", "deep"),
    ("Take your time: what is the best opening in chess?", "max"),
    ("תחשוב לעומק: איך עובד מנוע רקטה?", "max"),
])
def test_detect(text, level):
    assert effort.detect(text).level == level


def test_detect_has_reasons():
    d = effort.detect("Calculate the integral of x^2 from 0 to 3")
    assert d.reasons
    assert any("math" in r or "hard" in r for r in d.reasons)


def test_levels_escalate():
    lv = [effort.LEVELS[n] for n in effort.ORDER]
    assert [l.max_tokens for l in lv] == sorted(l.max_tokens for l in lv)
    assert not lv[0].thinking and lv[2].thinking
    assert lv[-1].attempts > 1


# --- launch plans ------------------------------------------------------------------

def test_args_auto_fit_by_default():
    a = LaunchPlan(model_path=Path("/m.gguf")).args(1234)
    assert "-ngl" not in a and "--n-cpu-moe" not in a, "--fit should decide placement"
    assert a[a.index("-ctk") + 1] == "q8_0"
    assert "127.0.0.1" in a


def test_args_draft_on_cpu():
    a = LaunchPlan(model_path=Path("/m.gguf"), spec="draft", draft_path=Path("/d.gguf"),
                   draft_on_gpu=False).args(1)
    assert a[a.index("-md") + 1] == "/d.gguf"
    assert a[a.index("-devd") + 1] == "none"


def test_args_draft_ignored_without_path():
    a = LaunchPlan(model_path=Path("/m.gguf"), spec="draft").args(1)
    assert "-md" not in a


def test_args_ngram():
    a = LaunchPlan(model_path=Path("/m.gguf"), spec="ngram").args(1)
    assert a[a.index("--spec-type") + 1] == "ngram-mod"


def test_plan_brain_without_draft_uses_ngram():
    plan = launch.plan_for(catalog.get("brain-moe"), make_hw(), config.Config())
    assert plan.spec == "ngram"  # draft not installed in the isolated test home
    assert plan.parallel == 2    # Max level runs 2 attempts at once


def test_plan_cpu_only():
    plan = launch.plan_for(catalog.get("fast-4b"), make_hw(vram_mb=0), config.Config())
    assert plan.gpu_layers == 0


def test_plan_uses_tuning():
    launch.save_tuning("fast-4b", {"threads": 3, "spec": "ngram"})
    plan = launch.plan_for(catalog.get("fast-4b"), make_hw(), config.Config())
    assert plan.threads == 3 and plan.spec == "ngram"


def test_args_tuned_moe_split_turns_fit_off():
    a = LaunchPlan(model_path=Path("/m.gguf"), n_cpu_moe=40).args(1)
    assert a[a.index("--n-cpu-moe") + 1] == "40"
    assert a[a.index("-ngl") + 1] == "99"
    assert a[a.index("-fit") + 1] == "off" and "--fit-target" not in a


def test_plan_untuned_brain_never_defaults_to_draft(monkeypatch):
    draft = next(m for m in catalog.load_catalog() if m.role == "draft")
    monkeypatch.setattr(launch, "draft_for", lambda model, cfg: draft)  # draft installed
    plan = launch.plan_for(catalog.get("brain-moe"), make_hw(), config.Config())
    assert plan.spec == "ngram"


def test_plan_uses_tuned_moe_split_only_with_gpu():
    launch.save_tuning("brain-moe", {"spec": "ngram", "n_cpu_moe": 40})
    assert launch.plan_for(catalog.get("brain-moe"), make_hw(), config.Config()).n_cpu_moe == 40
    assert launch.plan_for(catalog.get("brain-moe"), make_hw(vram_mb=0), config.Config()).n_cpu_moe is None


# --- MoE split sweep (bench) --------------------------------------------------------

def _sweep(results: dict):
    """Run the sweep with fake trials: results maps n_cpu_moe -> (tok/s, vram_free_mb) or 'fail'."""
    from smarkv.engine import bench
    tried = []

    def trial(name, settings):
        n = settings["n_cpu_moe"]
        tried.append(n)
        r = results.get(n, "fail")
        if r == "fail":
            return bench.Trial(name, settings, error="out of memory")
        return bench.Trial(name, settings, tokens_per_sec=r[0], vram_free_mb=r[1])

    start = bench.Trial("n-gram speculation", {"spec": "ngram"}, tokens_per_sec=16.0)
    return bench._sweep_moe(catalog.get("brain-moe"), start, trial), tried


def test_sweep_keeps_fastest_safe_split():
    best, tried = _sweep({44: (18, 1700), 42: (17.5, 1000), 40: (22, 320), 38: (17, 330), 36: (13, 300)})
    assert best.settings["n_cpu_moe"] == 40
    assert tried == [44, 42, 40, 38, 36]  # stops after two trials without a new best


def test_sweep_does_not_give_up_before_the_jump():
    # Real numbers from a 6GB RTX 4050: no gain at 44/42, big jump at 40, VRAM spill below.
    best, tried = _sweep({44: (15.9, 1700), 42: (16.7, 1000), 40: (22, 320), 38: (17, 330), 36: (13, 300)})
    assert best.settings["n_cpu_moe"] == 40 and tried == [44, 42, 40, 38, 36]


def test_sweep_rejects_split_that_leaves_too_little_vram():
    best, tried = _sweep({44: (18, 1700), 42: (30, 100)})
    assert best.settings["n_cpu_moe"] == 44 and tried == [44, 42]


def test_sweep_keeps_fit_when_nothing_is_faster():
    best, _ = _sweep({44: (15, 1700), 42: (15.5, 1000)})
    assert "n_cpu_moe" not in best.settings


def test_sweep_stops_at_failure():
    best, tried = _sweep({44: (20, 1500)})
    assert best.settings["n_cpu_moe"] == 44 and tried == [44, 42]


# --- runtime install safety ------------------------------------------------------

def test_safe_extract_blocks_path_traversal(tmp_path):
    archive = tmp_path / "evil.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        data = b"x"
        info = tarfile.TarInfo("../../escape.txt")
        info.size = len(data)
        tar.addfile(info, io.BytesIO(data))
    with pytest.raises(tarfile.TarError):
        runtime._safe_extract(archive, tmp_path / "out")
    assert not (tmp_path / "escape.txt").exists()


def test_builds_are_pinned():
    for assets in runtime.BUILDS.values():
        for a in assets:
            assert len(a.sha256) == 64 and a.size > 0
            assert runtime.LLAMA_CPP_VERSION in a.url


def test_process_memory_splits_real_use_from_file_cache():
    import os

    from smarkv.engine.governor import process_memory
    used, cache = process_memory(os.getpid())
    assert 0 < used < 4 and cache >= 0
    assert process_memory(999_999_999) == (0.0, 0.0)  # gone process: no crash


def test_args_large_prompt_batch_for_chat_and_embedding_fits_one_text():
    a = LaunchPlan(model_path=Path("/m.gguf")).args(1)
    assert a[a.index("-ub") + 1] == "2048" and int(a[a.index("-b") + 1]) >= 2048
    e = LaunchPlan(model_path=Path("/e.gguf"), embedding=True, ctx=2048, parallel=4, gpu_layers=0).args(1)
    assert "--embedding" in e and e[e.index("--pooling") + 1] == "last"
    assert e[e.index("-ub") + 1] == "2048", "each text must fit one micro-batch"
    assert e[e.index("-dev") + 1] == "none" and "--jinja" not in e


def test_short_hebrew_goes_to_the_brain():
    from smarkv.engine import effort
    assert effort.detect("אתה יכול לראות את צילומי המסך?").level == "normal"
    assert effort.detect("תודה").level == "instant", "small talk stays instant"
    assert effort.detect("What is the capital of France?").level == "instant"


def test_model_is_told_what_smarkv_can_do():
    from smarkv.engine.chat import _abilities_note

    class Gov:
        def installed(self, role):
            return object() if role in ("vision", "tts") else None
    note = _abilities_note(Gov())
    assert "screenshots" in note and "Add a file or picture" in note and "aloud" in note
    assert "draw" not in note, "don't promise what isn't installed"
