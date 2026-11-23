"""Voice I/O behind a thin interface (STT in, TTS out)."""
from __future__ import annotations

import os
from abc import ABC, abstractmethod

import httpx


class VoiceIO(ABC):
    @abstractmethod
    def transcribe(self, audio: bytes, filename: str = "question.wav") -> str: ...

    @abstractmethod
    def speak(self, text: str) -> bytes: ...


class NullVoiceIO(VoiceIO):
    """Dev/test stand-in: audio is treated as UTF-8 text and speech is the text bytes."""

    def transcribe(self, audio: bytes, filename: str = "question.wav") -> str:
        return audio.decode("utf-8", errors="ignore").strip()

    def speak(self, text: str) -> bytes:
        return text.encode("utf-8")


class OpenAIVoiceIO(VoiceIO):
    def __init__(self, stt_model: str = "whisper-1", tts_model: str = "tts-1", voice: str = "alloy"):
        self.base = os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        self.headers = {"Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', '')}"}
        self.stt_model, self.tts_model, self.voice = stt_model, tts_model, voice

    def transcribe(self, audio: bytes, filename: str = "question.wav") -> str:
        r = httpx.post(f"{self.base}/audio/transcriptions", headers=self.headers,
                       data={"model": self.stt_model}, files={"file": (filename, audio)}, timeout=60)
        r.raise_for_status()
        return r.json()["text"]

    def speak(self, text: str) -> bytes:
        r = httpx.post(f"{self.base}/audio/speech", headers=self.headers, timeout=60,
                       json={"model": self.tts_model, "voice": self.voice, "input": text})
        r.raise_for_status()
        return r.content


def create_voice() -> VoiceIO:
    """Server-side STT/TTS only when a speech-capable endpoint is configured (the local LLM server has none)."""
    return OpenAIVoiceIO() if os.environ.get("MAILASSISTANT_VOICE", "").lower() == "openai" else NullVoiceIO()
