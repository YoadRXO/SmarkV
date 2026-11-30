"""Phase 6: voice - language pick, read-aloud cleanup, audio handling, GPU placement, endpoints."""

import io
import wave
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from smarkv.media import voice


def _wav(path: Path, rate=16000, channels=1, seconds=0.2) -> Path:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"\x00\x00" * int(rate * seconds) * channels)
    return path


def test_language_pick():
    assert voice.language_of("שלום, מה שלומך?") == "he"
    assert voice.language_of("Hello there") == "en"
    assert voice.language_of("זה ה-API של Python") == "he"
    assert voice.language_of("12345") == "en"


def test_speakable_drops_code_links_and_citations():
    md = "# Title\n**Bold** answer [1].\n```python\nprint(1)\n```\n- item\nSee [docs](http://x.y)."
    assert voice.speakable(md) == "Title Bold answer . (code shown on screen) item See docs."


def test_wav_16k_mono_passes_through(tmp_path):
    src = _wav(tmp_path / "a.wav")
    assert voice.to_wav16k(src, tmp_path / "out.wav") == src


def test_other_audio_needs_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.setattr(voice.shutil, "which", lambda name: None)
    with pytest.raises(voice.VoiceError, match="ffmpeg"):
        voice.to_wav16k(_wav(tmp_path / "b.wav", rate=44100, channels=2), tmp_path / "out.wav")


def test_missing_models_explain_download():
    with pytest.raises(voice.VoiceError, match="smarkv models download tts-he"):
        voice.speak("שלום")
    with pytest.raises(voice.VoiceError, match="Nothing to read"):
        voice.speak("** [1] **")


REAL_VOICE = Path.home() / ".smarkv" / "models" / "tts-en"


@pytest.mark.skipif(not (REAL_VOICE / ".verified").exists(), reason="English voice not installed on this machine")
def test_real_piper_voice(monkeypatch):
    monkeypatch.setattr(voice, "_installed_dir", lambda mid: Path.home() / ".smarkv" / "models" / mid)
    data = voice.speak("Hello from SmarkV.")
    with wave.open(io.BytesIO(data)) as w:
        assert w.getnframes() / w.getframerate() > 0.5


def test_whisper_placement(monkeypatch):
    """Whisper (~2GB) shares the GPU with the fast model; the brain makes way; no GPU -> CPU."""
    from smarkv.engine import governor as gmod
    g = gmod.Governor(idle_unload_s=0)
    unloaded = []
    g.unload = lambda: unloaded.append(1) or setattr(g, "server", None)
    g.server = object()
    free = {"mb": 1500}
    monkeypatch.setattr(g, "_vram_free_mb", lambda: free["mb"] + (4000 if unloaded else 0))
    g.hw = type("HW", (), {"best_gpu": True})()
    w, dev = g.voice_for_stt()
    assert dev == "cuda" and unloaded, "not enough room: the chat model made way"
    g.voice_device, unloaded[:] = None, []
    free["mb"] = 3000
    g.server = object()
    assert g.voice_for_stt()[1] == "cuda" and not unloaded, "enough room: both stay"
    g.voice_device = None
    g.hw = type("HW", (), {"best_gpu": None})()
    assert g.voice_for_stt()[1] == "cpu"
    g.shutdown()


def test_voice_endpoints(monkeypatch, tmp_path):
    from smarkv.web import app as web
    with TestClient(web.app) as client:
        monkeypatch.setattr(voice, "transcribe", lambda gov, path, lang=None: {"text": "שלום", "seconds": 0.5,
                                                                              "audio_seconds": 1.0})
        monkeypatch.setattr(voice, "speak", lambda text, lang=None: b"RIFFfake")
        wav = _wav(tmp_path / "s.wav").read_bytes()
        assert client.post("/api/voice/transcribe", files={"audio": ("s.wav", wav, "audio/wav")}).json()["text"] == "שלום"
        assert client.post("/api/voice/transcribe?language=../x", files={"audio": ("s.wav", wav)}).status_code == 422
        r = client.post("/api/voice/speak", json={"text": "hello"})
        assert r.status_code == 200 and r.headers["content-type"] == "audio/wav"
        assert client.post("/api/voice/speak", json={"text": ""}).status_code == 422
        assert set(client.get("/api/voice").json()) == {"stt", "tts"}
