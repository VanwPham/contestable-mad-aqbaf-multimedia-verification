"""ffprobe video metadata extraction.

Runs ffprobe as a subprocess to extract rich container/stream metadata
(creation_time, handler_name, codec, duration, bitrate, GPS tags, etc.)
that PIL/EXIF cannot provide for video files.
"""

import asyncio
import json
from pathlib import Path

from src.models import SourceType
from src.tools.base import ToolResult

_FFPROBE_CMD = [
    "ffprobe",
    "-v", "quiet",
    "-print_format", "json",
    "-show_format",
    "-show_streams",
]

_INTERESTING_FORMAT_KEYS = {
    "duration", "bit_rate", "size", "format_name", "format_long_name",
}
_INTERESTING_TAG_KEYS = {
    "creation_time", "handler_name", "encoder", "location", "com.apple.quicktime.location.ISO6709",
    "language", "title", "artist", "comment", "description",
}
_INTERESTING_STREAM_KEYS = {
    "codec_name", "codec_long_name", "profile", "codec_type",
    "width", "height", "r_frame_rate", "avg_frame_rate",
    "sample_rate", "channels", "channel_layout",
    "nb_frames", "duration",
}


async def probe_video(path: Path) -> ToolResult:
    """
    Run ffprobe on *path* and return a ToolResult with the most
    verification-relevant metadata fields.

    Returns ok=False if ffprobe is not installed or the file is unreadable.
    """
    cmd = _FFPROBE_CMD + [str(path)]
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
    except FileNotFoundError:
        return ToolResult(
            tool="ffprobe",
            ok=False,
            source_type=SourceType.METADATA,
            text="ffprobe not found — install ffmpeg.",
            raw={},
            confidence=0.0,
        )
    except asyncio.TimeoutError:
        return ToolResult(
            tool="ffprobe",
            ok=False,
            source_type=SourceType.METADATA,
            text="ffprobe timed out.",
            raw={},
            confidence=0.0,
        )

    if proc.returncode != 0:
        return ToolResult(
            tool="ffprobe",
            ok=False,
            source_type=SourceType.METADATA,
            text=f"ffprobe error: {stderr.decode(errors='replace')[:200]}",
            raw={},
            confidence=0.0,
        )

    try:
        raw = json.loads(stdout.decode())
    except json.JSONDecodeError as exc:
        return ToolResult(
            tool="ffprobe",
            ok=False,
            source_type=SourceType.METADATA,
            text=f"ffprobe JSON parse error: {exc}",
            raw={},
            confidence=0.0,
        )

    highlights = _extract_highlights(raw)
    text = _format_highlights(highlights, path)

    return ToolResult(
        tool="ffprobe",
        ok=True,
        source_type=SourceType.METADATA,
        text=text,
        source_url=None,
        raw=raw,
        confidence=1.0,
    )


def _extract_highlights(raw: dict) -> dict:
    """Pull the most verification-relevant fields from raw ffprobe output."""
    result: dict = {}

    fmt = raw.get("format", {})
    for key in _INTERESTING_FORMAT_KEYS:
        if key in fmt:
            result[key] = fmt[key]

    # Top-level format tags
    for tag_key, tag_val in fmt.get("tags", {}).items():
        if tag_key.lower() in _INTERESTING_TAG_KEYS or any(
            k in tag_key.lower() for k in ("time", "date", "location", "gps", "creat")
        ):
            result[f"tag:{tag_key}"] = tag_val

    # Per-stream highlights
    for i, stream in enumerate(raw.get("streams", [])):
        codec_type = stream.get("codec_type", f"stream{i}")
        prefix = f"{codec_type}"
        for key in _INTERESTING_STREAM_KEYS:
            if key in stream:
                result[f"{prefix}:{key}"] = stream[key]
        for tag_key, tag_val in stream.get("tags", {}).items():
            if tag_key.lower() in _INTERESTING_TAG_KEYS:
                result[f"{prefix}:tag:{tag_key}"] = tag_val

    return result


def _format_highlights(highlights: dict, path: Path) -> str:
    """Format highlights dict as human-readable evidence text."""
    lines = [f"ffprobe metadata for {path.name}:"]
    for key, val in highlights.items():
        lines.append(f"  {key}: {val}")
    return "\n".join(lines)
