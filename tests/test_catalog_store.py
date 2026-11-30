import hashlib
import re
from dataclasses import replace

import pytest

from smarkv.models import catalog, store


def test_catalog_is_valid():
    models = catalog.load_catalog()
    ids = [m.id for m in models]
    assert len(ids) == len(set(ids)), "duplicate model ids"
    for m in models:
        assert re.fullmatch(r"[0-9a-f]{64}", m.sha256), m.id
        assert m.size_bytes > 0
        assert m.license
        assert m.profiles
        assert 0 < m.active_fraction <= 1


def test_every_profile_has_a_model():
    for name in ("full", "standard", "lite", "minimal"):
        assert catalog.for_profile(name), name


def test_unknown_model():
    with pytest.raises(KeyError):
        catalog.get("nope")


def _fake_model(content: bytes) -> catalog.ModelEntry:
    base = catalog.load_catalog()[0]
    return replace(base, id="fake", file="fake.gguf", size_bytes=len(content),
                   sha256=hashlib.sha256(content).hexdigest())


def test_verify_and_install_state(tmp_path):
    content = b"hello model" * 1000
    m = _fake_model(content)
    assert not store.is_installed(tmp_path, m)

    store.model_dir(tmp_path, m).mkdir(parents=True)
    store.model_path(tmp_path, m).write_bytes(content)
    assert not store.is_installed(tmp_path, m), "not installed until verified"

    seen = []
    store.verify(tmp_path, m, progress=seen.append)
    assert sum(seen) == len(content)
    assert store.is_installed(tmp_path, m)

    assert store.remove(tmp_path, m)
    assert not store.is_installed(tmp_path, m)
    assert not store.remove(tmp_path, m)


def test_verify_rejects_corrupt_file(tmp_path):
    m = _fake_model(b"good bytes")
    store.model_dir(tmp_path, m).mkdir(parents=True)
    store.model_path(tmp_path, m).write_bytes(b"evil bytes")
    with pytest.raises(store.VerifyError, match="SHA-256"):
        store.verify(tmp_path, m)
    assert not store.is_installed(tmp_path, m)


def test_verify_rejects_partial_file(tmp_path):
    m = _fake_model(b"full content here")
    store.model_dir(tmp_path, m).mkdir(parents=True)
    store.model_path(tmp_path, m).write_bytes(b"full")
    with pytest.raises(store.VerifyError, match="size"):
        store.verify(tmp_path, m)


def test_download_verifies(tmp_path, monkeypatch):
    content = b"downloaded"
    m = _fake_model(content)

    def fake_hf(repo_id, filename, local_dir):
        (tmp_path / "fake" / filename).write_bytes(content)

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf)
    path = store.download(tmp_path, m)
    assert path.read_bytes() == content
    assert store.is_installed(tmp_path, m)


def test_download_corrupt_is_not_installed(tmp_path, monkeypatch):
    m = _fake_model(b"expected!!")

    def fake_hf(repo_id, filename, local_dir):
        (tmp_path / "fake" / filename).write_bytes(b"tampered!!")

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf)
    with pytest.raises(store.VerifyError):
        store.download(tmp_path, m)
    assert not store.is_installed(tmp_path, m)
