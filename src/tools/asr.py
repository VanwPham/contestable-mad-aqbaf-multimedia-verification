"""ASR (Automatic Speech Recognition) tool.

Backends:
  whisper_local — openai-whisper running locally (free, no key)
  whisper_api   — OpenAI Whisper API (OPENAI_API_KEY required)

Import-guarded so the module loads even if whisper is not installed.
"""

import asyncio
import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from src.models import SourceType
from src.tools.base import ToolResult


class ASRSegment(BaseModel):
    start: float
    end: float
    text: str


class ASRResult(BaseModel):
    segments: list[ASRSegment] = []
    language: str = ""
    full_text: str = ""


# --------------------------------------------------------------------------- #
# whisper_local backend
# --------------------------------------------------------------------------- #

async def _transcribe_local(
    media_path: Path,
    model_size: str = "base",
    language: Optional[str] = None,
) -> ASRResult:
    try:
        import whisper  # type: ignore
    except ImportError:
        raise ImportError("openai-whisper not installed — pip install openai-whisper")

    def _run() -> dict:
        model = whisper.load_model(model_size)
        opts: dict = {"verbose": False}
        if language:
            opts["language"] = language
        return model.transcribe(str(media_path), **opts)

    result = await asyncio.get_event_loop().run_in_executor(None, _run)
    segments = [
        ASRSegment(start=s["start"], end=s["end"], text=s["text"].strip())
        for s in result.get("segments", [])
    ]
    return ASRResult(
        segments=segments,
        language=result.get("language", ""),
        full_text=result.get("text", "").strip(),
    )


# --------------------------------------------------------------------------- #
# whisper_api backend (OpenAI)
# --------------------------------------------------------------------------- #

async def _transcribe_api(
    media_path: Path,
    language: Optional[str] = None,
) -> ASRResult:
    import httpx

    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not set — required for whisper_api backend")

    headers = {"Authorization": f"Bearer {api_key}"}
    data: dict = {"model": "whisper-1"}
    if language:
        data["language"] = language

    async with httpx.AsyncClient(timeout=120) as client:
        with open(media_path, "rb") as f:
            resp = await client.post(
                "https://api.openai.com/v1/audio/transcriptions",
                headers=headers,
                data=data,
                files={"file": (media_path.name, f, "audio/mpeg")},
            )
            resp.raise_for_status()
            result = resp.json()

    return ASRResult(
        segments=[],
        language=result.get("language", ""),
        full_text=result.get("text", "").strip(),
    )


# --------------------------------------------------------------------------- #
# Public interface
# --------------------------------------------------------------------------- #

async def transcribe(
    media_path: Path,
    backend: str = "whisper_local",
    model_size: str = "base",
    language: Optional[str] = None,
) -> ToolResult:
    """
    Transcribe audio from *media_path* using the specified backend.

    Returns ToolResult with ok=False (not an error) when the file has no
    audio track or transcription yields empty text.
    """
    if not media_path.exists():
        return ToolResult(
            tool="asr",
            ok=False,
            source_type=SourceType.ASR,
            text=f"File not found: {media_path}",
            raw={},
            confidence=0.0,
        )

    try:
        if backend == "whisper_local":
            asr = await _transcribe_local(media_path, model_size=model_size, language=language)
        elif backend == "whisper_api":
            asr = await _transcribe_api(media_path, language=language)
        else:
            raise ValueError(f"Unknown ASR backend: {backend}")
    except ImportError as exc:
        return ToolResult(
            tool="asr",
            ok=False,
            source_type=SourceType.ASR,
            text=f"ASR backend '{backend}' not available: {exc}",
            raw={},
            confidence=0.0,
        )
    except Exception as exc:
        return ToolResult(
            tool="asr",
            ok=False,
            source_type=SourceType.ASR,
            text=f"ASR error: {exc}",
            raw={},
            confidence=0.0,
        )

    if not asr.full_text:
        return ToolResult(
            tool="asr",
            ok=True,
            source_type=SourceType.ASR,
            text="ASR: no speech detected in audio track.",
            raw={"language": asr.language, "segments": []},
            confidence=0.0,
        )

    # Summarise segment timeline
    timeline = ""
    if asr.segments:
        seg_lines = [
            f"  [{s.start:.1f}s–{s.end:.1f}s] {s.text}"
            for s in asr.segments[:10]
        ]
        timeline = "\nSegments:\n" + "\n".join(seg_lines)

    text = (
        f"Audio transcript (lang={asr.language or 'unknown'}):\n"
        f"{asr.full_text}"
        + timeline
    )

    return ToolResult(
        tool="asr",
        ok=True,
        source_type=SourceType.ASR,
        text=text,
        raw={
            "language": asr.language,
            "full_text": asr.full_text,
            "segments": [s.model_dump() for s in asr.segments],
        },
        confidence=0.85,
    )
