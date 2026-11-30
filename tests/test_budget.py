from conftest import make_hw

from smarkv import budget
from smarkv.config import Config
from smarkv.models import catalog


def test_moe_brain_is_fast_on_dev_machine():
    fit = budget.plan_fit(catalog.get("brain-moe"), make_hw(ram=26, vram_mb=6141), Config())
    assert fit.verdict == "fast"
    assert fit.gpu_gb > 0
    assert fit.ram_gb <= 16


def test_small_model_fits_on_gpu():
    fit = budget.plan_fit(catalog.get("fast-4b"), make_hw(vram_mb=6141), Config())
    assert fit.verdict == "fast"
    assert fit.reason == "fits fully on the GPU"


def test_cpu_only_machine():
    fit = budget.plan_fit(catalog.get("fast-4b"), make_hw(ram=16, vram_mb=0), Config())
    assert fit.verdict == "ok"
    assert fit.gpu_gb == 0


def test_brain_over_user_limit_streams_from_ssd():
    # MoE: over the RAM limit it streams experts from the SSD (measured 2-6 words/s) instead of refusing
    fit = budget.plan_fit(catalog.get("brain-moe"), make_hw(ram=26, vram_mb=0), Config(ram_limit_gb=8))
    assert fit.verdict == "ssd"


def test_brain_on_small_machine_streams_but_tiny_machine_wont_fit():
    assert budget.plan_fit(catalog.get("brain-moe"), make_hw(ram=8, vram_mb=0), Config()).verdict == "ssd"
    assert budget.plan_fit(catalog.get("brain-moe"), make_hw(ram=3, vram_mb=0), Config()).verdict == "no"
