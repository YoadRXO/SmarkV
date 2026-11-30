from conftest import make_hw

from smarkv import hardware


def test_parse_nvidia_smi_single():
    out = "NVIDIA GeForce RTX 4050 Laptop GPU, 6141, 499, 610.88, 8.9\n"
    [g] = hardware.parse_nvidia_smi(out)
    assert g.name == "NVIDIA GeForce RTX 4050 Laptop GPU"
    assert g.vram_total_mb == 6141
    assert g.vram_free_mb == 6141 - 499
    assert g.compute_capability == "8.9"


def test_parse_nvidia_smi_multi_and_garbage():
    out = "A, 8192, 0, 1, [N/A]\nnot a gpu line\nB, 24576, 100, 1, 8.6\n"
    gpus = hardware.parse_nvidia_smi(out)
    assert [g.name for g in gpus] == ["A", "B"]
    assert gpus[0].compute_capability == ""


def test_parse_nvidia_smi_empty():
    assert hardware.parse_nvidia_smi("") == []


def test_profiles():
    assert hardware.profile(make_hw(ram=26, vram_mb=6141))[0] == "full"
    assert hardware.profile(make_hw(ram=16, vram_mb=0))[0] == "standard"
    assert hardware.profile(make_hw(ram=8, vram_mb=0))[0] == "lite"
    assert hardware.profile(make_hw(ram=4, vram_mb=0))[0] == "minimal"


def test_ram_limit_never_over_80_percent():
    assert hardware.default_ram_limit_gb(make_hw(ram=64)) == 16.0
    assert hardware.default_ram_limit_gb(make_hw(ram=10)) == 8.0


def test_default_threads_leaves_one_core():
    assert hardware.default_threads(make_hw(cores=14)) == 13
    assert hardware.default_threads(make_hw(cores=1)) == 1


def test_detect_runs_on_this_machine():
    hw = hardware.detect()
    assert hw.ram_total_gb > 0
    assert hw.cpu_threads >= 1
