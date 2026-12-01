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
        # starter models belong to setup profiles; optional experts (vision, image, ...) and alternative brains
        # (the previous one stays usable if installed) are downloaded on demand
        assert m.profiles or m.role in ("vision", "image", "video", "stt", "tts", "brain"), m.id
        assert 0 < m.active_fraction <= 1
        for f in m.extra_files:
            assert re.fullmatch(r"[0-9a-f]{64}", f["sha256"]) and f["size_bytes"] > 0, (m.id, f["file"])
            assert ".." not in f.get("dest", f["file"]) and not f.get("dest", f["file"]).startswith("/")


def test_every_profile_has_a_model():
    for name in ("full", "standard", "lite", "minimal"):
        assert catalog.for_profile(name), name


def test_unknown_model():
    with pytest.raises(KeyError):
        catalog.get("nope")


def _fake_model(content: bytes) -> catalog.ModelEntry:
    base = catalog.load_catalog()[0]
    return replace(base, id="fake", file="fake.gguf", size_bytes=len(content),
                   sha256=hashlib.sha256(content).hexdigest(), extra_files=[])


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


class FakeResponse:
    def __init__(self, data, status=200):
        self.data, self.status_code = data, status

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def iter_bytes(self, n):
        for i in range(0, len(self.data), 4):
            yield self.data[i:i + 4]


class FakeClient:
    """Serves `data`, honouring Range requests; optionally dies after `fail_after` bytes once."""
    calls = []

    def __init__(self, data, fail_after=None):
        self.data, self.fail_after = data, fail_after

    def __call__(self, ipv4):
        FakeClient.calls.append(ipv4)
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def stream(self, method, url, headers=None):
        start = int(headers["Range"][6:-1]) if headers else 0
        body = self.data[start:]
        if self.fail_after is not None:
            cut, self.fail_after = self.fail_after, None
            outer = self

            class Dying(FakeResponse):
                def iter_bytes(self, n):
                    yield body[:cut]
                    raise OSError("connection reset")
            return Dying(body, 206 if start else 200)
        return FakeResponse(body, 206 if start else 200)


def test_download_verifies(tmp_path, monkeypatch):
    from smarkv import net
    content = b"downloaded model bytes"
    m = _fake_model(content)
    monkeypatch.setattr(net, "_client", FakeClient(content))
    seen = []
    path = store.download(tmp_path, m, progress=seen.append)
    assert path.read_bytes() == content
    assert store.is_installed(tmp_path, m)
    assert sum(seen) == len(content)
    assert FakeClient.calls[-1] is True, "first try uses IPv4"


def test_download_resumes_after_connection_drop(tmp_path, monkeypatch):
    from smarkv import net
    content = bytes(range(200))
    m = _fake_model(content)
    monkeypatch.setattr(net, "_client", FakeClient(content, fail_after=50))
    path = store.download(tmp_path, m)
    assert path.read_bytes() == content
    assert not path.with_name(path.name + ".part").exists()


def test_download_corrupt_is_not_installed(tmp_path, monkeypatch):
    from smarkv import net
    m = _fake_model(b"expected!!")
    monkeypatch.setattr(net, "_client", FakeClient(b"tampered!!"))
    with pytest.raises(store.VerifyError, match="SHA-256"):
        store.download(tmp_path, m)
    assert not store.is_installed(tmp_path, m)
    assert not store.model_path(tmp_path, m).exists()
