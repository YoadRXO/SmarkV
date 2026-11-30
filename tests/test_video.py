"""Phase 7: video requests, frame counts, chat flow with progress, safe serving (fake worker)."""

import pytest
from fastapi.testclient import TestClient
from test_chat_flow import FakeGov

from smarkv.engine import chat
from smarkv.media import video


@pytest.mark.parametrize("text,prompt", [
    ("make a video of a cat jumping", "a cat jumping"),
    ("Generate a short clip showing waves at sunset", "waves at sunset"),
    ("תעשה לי סרטון של כלב רץ בחוף", "כלב רץ בחוף"),
    ("what is a video codec?", None),
    ("make a video", None),
])
def test_wants_video(text, prompt):
    assert video.wants_video(text) == prompt


def test_frames_are_4k_plus_1_and_clamped():
    assert video.frames_for(2) == 33 and video.frames_for(0.1) == 17 and video.frames_for(60) == 81
    assert all((video.frames_for(s) - 1) % 4 == 0 for s in (1, 1.5, 2, 3.3, 5))


class FakeVideoWorker:
    def run(self, task, model_dir, cmd, device=None, on_progress=None):
        for i in range(cmd["steps"]):
            on_progress({"progress": (i + 1) / cmd["steps"], "step": i + 1, "steps": cmd["steps"]})
        open(cmd["out"], "wb").write(b"fake mp4")
        return {"file": cmd["out"], "seed": 5, "seconds": 120.0, "frames": cmd["frames"]}


def test_chat_makes_a_clip_with_progress(monkeypatch, tmp_path):
    monkeypatch.setattr(video, "model_dir", lambda: tmp_path)
    gov = FakeGov()
    gov.media_for = lambda task: FakeVideoWorker()
    evs = list(chat.run(gov, [{"role": "user", "content": "make a video of waves crashing"}]))
    assert evs[0]["domain"] == "video"
    steps = [e for e in evs if e["type"] == "status" and e.get("transient")]
    assert len(steps) == 20 and "step 20/20" in steps[-1]["text"]
    clip = next(e for e in evs if e["type"] == "video")
    assert clip["frames"] == 33 and (video.videos_dir() / clip["name"]).exists()
    assert video.gallery()[0].prompt == "waves crashing"


def test_video_errors_reach_the_chat(monkeypatch):
    def boom(*a, **k):
        raise video.VideoError("The video model isn't installed. Run: smarkv models download video-wan")
    monkeypatch.setattr(video, "generate", boom)
    evs = list(chat.run(FakeGov(), [{"role": "user", "content": "make a video of a dog"}]))
    assert evs[-1]["type"] == "error" and "video-wan" in evs[-1]["text"]


def test_videos_served_by_safe_name_only(monkeypatch, tmp_path):
    from smarkv.web import app as web
    video.videos_dir().mkdir(parents=True, exist_ok=True)
    (video.videos_dir() / "20261201-101010-abcdef.mp4").write_bytes(b"x")
    with TestClient(web.app) as client:
        assert client.get("/videos/20261201-101010-abcdef.mp4").status_code == 200
        assert client.get("/videos/..%2F..%2Fetc%2Fpasswd").status_code == 404
        assert client.get("/api/videos").json() == {"videos": []}  # no metadata file -> not listed
