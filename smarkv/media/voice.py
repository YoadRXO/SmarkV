"""Voice: speech to text (Whisper, in a worker) and text to speech (Piper, in this process, on the CPU).

Measured on an RTX 4050: Whisper large-v3-turbo transcribes 5s of speech in 1.3s on the GPU but
12.8s on the CPU, so it uses the GPU. Piper speaks ~25x faster than real time on the CPU.
"""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import threading
import wave
from pathlib import Path

from smarkv import config
from smarkv.media.worker import MediaError
from smarkv.models import catalog, store

STT_ID = "stt-whisper"
VOICES = {"he": "tts-he", "en": "tts-en"}
HEBREW = re.compile(r"[֐-׿]")


class VoiceError(ValueError):
    pass


def _installed_dir(model_id: str) -> Path:
    cfg = config.load()
    m = catalog.get(model_id)
    if not store.is_installed(cfg.models_path, m):
        raise VoiceError(f"{m.title} isn't installed. Run: smarkv models download {model_id} "
                         f"({m.size_gb:.1f}GB, license: {m.license})")
    return store.model_dir(cfg.models_path, m)


# --- speech to text ---------------------------------------------------------------------------

def to_wav16k(src: Path, dest: Path) -> Path:
    """Any audio file -> 16kHz mono 16-bit WAV. WAVs are converted in Python; other formats need ffmpeg."""
    try:
        with wave.open(str(src)) as w:
            if w.getsampwidth() == 2 and w.getframerate() == 16000 and w.getnchannels() == 1:
                return src
    except (wave.Error, EOFError):
        pass
    exe = shutil.which("ffmpeg")
    if not exe:
        raise VoiceError("This audio format needs ffmpeg (sudo apt install ffmpeg), or use a WAV file.")
    p = subprocess.run([exe, "-loglevel", "error", "-y", "-i", str(src), "-ar", "16000", "-ac", "1",
                        "-sample_fmt", "s16", str(dest)], capture_output=True, text=True, timeout=300)
    if p.returncode != 0:
        raise VoiceError(f"Couldn't read the audio: {p.stderr.strip()[-200:]}")
    return dest


def transcribe(gov, audio: Path, language: str | None = None) -> dict:
    d = _installed_dir(STT_ID)
    with tempfile.TemporaryDirectory(prefix="smarkv-stt-") as tmp:
        wav = to_wav16k(audio, Path(tmp) / "audio.wav")
        worker, device = gov.voice_for_stt()
        try:
            return worker.run("stt", d, {"audio": str(wav), "language": language}, device=device)
        except MediaError as e:
            raise VoiceError(str(e)) from None


# --- text to speech ---------------------------------------------------------------------------

_voices: dict[str, object] = {}
_tts_lock = threading.Lock()


def language_of(text: str) -> str:
    letters = re.findall(r"[^\W\d_]", text)
    heb = sum(1 for c in letters if HEBREW.match(c))
    return "he" if letters and heb / len(letters) > 0.3 else "en"


def speakable(text: str) -> str:
    """Markdown answer -> what should be read aloud (no code blocks, links or symbols)."""
    text = re.sub(r"```.*?```", " (code shown on screen) ", text, flags=re.S)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\[(\d{1,2})\]", "", text)                 # [1] citations
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)    # links / images
    text = re.sub(r"^\s*#{1,6}\s*", "", text, flags=re.M)
    text = re.sub(r"[*_~>|]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    return re.sub(r"\s+", " ", text).strip()


def speak(text: str, language: str | None = None) -> bytes:
    """WAV bytes of the text read aloud (Hebrew or English voice, picked from the text)."""
    from piper import PiperVoice

    text = speakable(text)[:5000]
    if not text:
        raise VoiceError("Nothing to read aloud.")
    lang = language or language_of(text)
    model_id = VOICES.get(lang, VOICES["en"])
    with _tts_lock:
        voice = _voices.get(model_id)
        if voice is None:
            d = _installed_dir(model_id)
            onnx = next(d.glob("*.onnx"))
            voice = _voices[model_id] = PiperVoice.load(str(onnx))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            voice.synthesize_wav(text, w)
    return buf.getvalue()
