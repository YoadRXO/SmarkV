"""Phase 5: image requests, generation flow, gallery safety (fake worker, no GPU)."""

import json

import pytest
from fastapi.testclient import TestClient
from test_chat_flow import FakeGov

from smarkv.engine import chat
from smarkv.media import images
from smarkv.models import catalog


@pytest.mark.parametrize("text,prompt", [
    ("draw a cat on the moon", "a cat on the moon"),
    ("Generate an image of a red car", "a red car"),
    ("please create a logo for a bakery", "logo for a bakery"),
    ("צייר לי חתול על הירח", "חתול על הירח"),
    ("what does draw mean?", None),
    ("make me a sandwich", None),
    ("a drawing tutorial please", None),
    ("draw", None),
])
def test_wants_image(text, prompt):
    assert images.wants_image(text) == prompt


def test_sizes_are_clamped_to_multiples_of_64():
    assert images._size(1000) == 1024 and images._size(10) == 512 and images._size(99999) == 2048


class FakeWorker:
    def __init__(self):
        self.calls = []

    def run(self, task, model_dir, cmd):
        self.calls.append((task, cmd))
        open(cmd["out"], "wb").write(b"\x89PNG fake")
        return {"file": cmd["out"], "seed": cmd["seed"] if cmd["seed"] is not None else 7, "seconds": 3.2}


@pytest.fixture
def drawing_gov(monkeypatch, tmp_path):
    monkeypatch.setattr(images, "model_dir", lambda: tmp_path)
    gov = FakeGov()
    worker = FakeWorker()
    gov.media_for = lambda task: worker
    gov.worker = worker
    return gov


def test_chat_draws_and_translates_non_english(drawing_gov):
    evs = list(chat.run(drawing_gov, [{"role": "user", "content": "draw a lighthouse, watercolor"}]))
    assert evs[0]["domain"] == "image"
    pic = next(e for e in evs if e["type"] == "image")
    assert pic["prompt"] == "a lighthouse, watercolor" and pic["url"] == f"/images/{pic['name']}"
    assert images.NAME_RE.match(pic["name"]) and (images.gallery_dir() / pic["name"]).exists()
    assert json.loads((images.gallery_dir() / pic["name"]).with_suffix(".json").read_text())["seed"] == 7

    class Translator:
        def chat(self, msgs, **kw):
            assert "חתול" in msgs[-1]["content"]
            return {"content": '"an orange cat sleeping on a sofa"'}
    drawing_gov.ensure = lambda model, **kw: Translator()
    evs = list(chat.run(drawing_gov, [{"role": "user", "content": "צייר לי חתול כתום ישן על ספה"}]))
    assert next(e for e in evs if e["type"] == "image")["prompt"] == "an orange cat sleeping on a sofa"


def test_missing_image_model_is_explained(monkeypatch):
    from smarkv.models import store
    monkeypatch.setattr(store, "is_installed", lambda d, m: False)
    evs = list(chat.run(FakeGov(), [{"role": "user", "content": "draw a cat"}]))
    assert evs[-1]["type"] == "error" and "smarkv models download image-sdxl" in evs[-1]["text"]


def test_gallery_only_serves_and_deletes_its_own_files(drawing_gov, tmp_path):
    from smarkv.web import app as web
    secret = tmp_path / "secret.png"
    secret.write_bytes(b"x")
    with TestClient(web.app) as client:
        web.gov = drawing_gov
        r = client.post("/api/images", json={"prompt": "a fox", "seed": 42}).json()
        assert r["seed"] == 42 and drawing_gov.worker.calls[-1][1]["width"] == 1024
        assert client.get(r["url"]).status_code == 200
        assert [i["name"] for i in client.get("/api/images").json()["images"]] == [r["name"]]
        for bad in ("..%2Fsecret.png", "secret.png", "20261130-231138-zzzzzz.png"):
            assert client.get(f"/images/{bad}").status_code == 404
        assert not images.delete("../secret.png") and secret.exists()
        assert client.delete(f"/api/images/{r['name']}").json() == {"ok": True}
        assert client.get("/api/images").json()["images"] == []
        assert client.post("/api/images", json={"prompt": ""}).status_code == 422


def test_media_and_chat_models_never_share_the_gpu(monkeypatch):
    """Loading a chat model stops the media worker; media work unloads the chat model."""
    from smarkv.engine import governor as gmod

    class FakeServer:
        running = True

        def __init__(self, *a):
            pass

        def start(self, *a, **k):
            return 0.1

        def stop(self):
            self.running = False
    monkeypatch.setattr(gmod, "LlamaServer", FakeServer)
    g = gmod.Governor(idle_unload_s=0)
    g.binary = "/bin/true"
    stopped = []
    monkeypatch.setattr(g.media, "stop", lambda: stopped.append(1))
    monkeypatch.setattr(gmod.budget, "plan_fit", lambda m, hw, cfg: type("F", (), {"ram_gb": 0.1})())
    g.ensure(catalog.get("fast-4b"))
    assert stopped and g.server is not None
    assert g.media_for("image") is g.media and g.server is None
    g.shutdown()
