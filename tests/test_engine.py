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
