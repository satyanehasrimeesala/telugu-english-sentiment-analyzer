"""Multimodal text extraction helpers (Image OCR, Audio/Voice, and Video)."""

import subprocess
import tempfile
from pathlib import Path


def extract_text_from_image(image_bytes: bytes) -> str:
    """Extract Telugu and English text from an image using EasyOCR."""
    try:
        import easyocr
    except ImportError as exc:
        raise ImportError(
            "Image OCR requires `easyocr`. Install it with: pip install easyocr"
        ) from exc

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        tmp.write(image_bytes)
        tmp_path = Path(tmp.name)

    try:
        reader = easyocr.Reader(["te", "en"], gpu=False)
        results = reader.readtext(str(tmp_path), detail=0)
        return " ".join(results).strip()
    finally:
        tmp_path.unlink(missing_ok=True)


def transcribe_audio(audio_bytes: bytes, suffix: str = ".wav") -> str:
    """Transcribe Telugu/English speech from audio bytes using faster-whisper."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "Audio transcription requires `faster-whisper`. "
            "Install it with: pip install faster-whisper"
        ) from exc

    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(audio_bytes)
        tmp_path = Path(tmp.name)

    try:
        model = WhisperModel("small", device="cpu", compute_type="int8")
        segments, _ = model.transcribe(str(tmp_path))
        return " ".join(seg.text.strip() for seg in segments).strip()
    finally:
        tmp_path.unlink(missing_ok=True)


def extract_text_from_video(video_bytes: bytes, suffix: str = ".mp4") -> str:
    """Extract audio from a video using ffmpeg and transcribe it."""
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as v_tmp:
        v_tmp.write(video_bytes)
        video_path = Path(v_tmp.name)

    audio_path = video_path.with_suffix(".wav")
    try:
        proc = subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-i",
                str(video_path),
                "-vn",
                "-acodec",
                "pcm_s16le",
                "-ar",
                "16000",
                "-ac",
                "1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0 or not audio_path.exists():
            raise RuntimeError(
                "Could not extract audio from video. Ensure `ffmpeg` is installed on PATH."
            )
        return transcribe_audio(audio_path.read_bytes(), suffix=".wav")
    finally:
        video_path.unlink(missing_ok=True)
        audio_path.unlink(missing_ok=True)
