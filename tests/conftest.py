import pytest

from smarkv.hardware import GPU, Hardware


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    """Every test gets its own empty SmarkV folder."""
    monkeypatch.setenv("SMARKV_HOME", str(tmp_path / "smarkv"))
    return tmp_path / "smarkv"


def make_hw(ram=26.0, vram_mb=6141, threads=20, cores=14) -> Hardware:
    gpus = [GPU("Test GPU", vram_mb, 400)] if vram_mb else []
    return Hardware(
        ram_total_gb=ram, ram_available_gb=ram - 1, cpu_name="Test CPU",
        cpu_physical_cores=cores, cpu_threads=threads, disk_free_gb=500, gpus=gpus,
    )
