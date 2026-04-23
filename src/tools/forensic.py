"""Forensic artifact analyzer — P2.9 STUB.

Planned techniques (not yet implemented):
  - ELA (Error Level Analysis): recompress JPEG, diff to find tampered regions.
  - Copy-move detection: block-matching for duplicated regions.
  - Deepfake classifier: pretrained model (dfdc-net or similar).
  - Metadata-visual consistency: EXIF camera model vs image characteristics.

Status: interface contract established; analysis returns a placeholder result.
Implementation deferred to Phase 3 (beyond competition deadline S1-S5 scope).
"""

from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from src.models import SourceType
from src.tools.base import ToolResult


class ForensicReport(BaseModel):
    """Forensic analysis output."""
    ela_score: Optional[float] = None       # 0=clean, 1=heavily tampered
    copy_move_detected: Optional[bool] = None
    deepfake_score: Optional[float] = None  # 0=authentic, 1=synthetic
    metadata_consistent: Optional[bool] = None
    notes: str = ""
    techniques_applied: list[str] = []


async def analyze(path: Path) -> ToolResult:
    """
    Run forensic artifact analysis on an image or video frame.

    Currently a stub — returns ok=False with a human-readable explanation.
    Replace this body with real ELA/copy-move implementations in Phase 3.
    """
    return ToolResult(
        tool="forensic",
        ok=False,
        source_type=SourceType.FORENSIC,
        text=(
            f"Forensic analysis of {path.name}: not yet implemented (Phase 3 scope). "
            "No ELA/copy-move/deepfake detection performed."
        ),
        raw={"path": str(path), "status": "stub"},
        confidence=0.0,
    )
