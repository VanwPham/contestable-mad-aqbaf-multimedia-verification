"""OCR tool for extracting text from images/keyframes.

Supports three backends (in preference order when auto-selected):
  1. PaddleOCR  — free, offline, best for overlays/watermarks
  2. Tesseract  — free, offline, good fallback
  3. Cloud Vision — Google Cloud Vision API (requires key)

Import guards ensure the module loads even if none of the libs is installed.
"""

import asyncio
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from src.models import SourceType
from src.tools.base import ToolResult

# --------------------------------------------------------------------------- #
# Output types
# --------------------------------------------------------------------------- #

class OCRRegion(BaseModel):
    """A single detected text region."""
    text: str
    confidence: float = 1.0
    bbox: Optional[list] = None  # [x1,y1,x2,y2] or polygon


# --------------------------------------------------------------------------- #
# Backend implementations
# --------------------------------------------------------------------------- #

async def _ocr_paddleocr(image_path: Path, lang: str = "en") -> list[OCRRegion]:
    """Run PaddleOCR in a thread pool (it is synchronous)."""
    try:
        from paddleocr import PaddleOCR  # type: ignore
    except ImportError:
        raise ImportError("paddleocr not installed — pip install paddleocr")

    def _run() -> list[OCRRegion]:
        ocr = PaddleOCR(use_angle_cls=True, lang=lang, show_log=False)
        result = ocr.ocr(str(image_path), cls=True)
        regions: list[OCRRegion] = []
        if not result or result[0] is None:
            return regions
        for line in result[0]:
            if not line:
                continue
            box, (text, conf) = line
            regions.append(OCRRegion(text=text, confidence=float(conf), bbox=box))
        return regions

    return await asyncio.get_event_loop().run_in_executor(None, _run)


async def _ocr_tesseract(image_path: Path) -> list[OCRRegion]:
    """Run pytesseract in a thread pool."""
    try:
        import pytesseract  # type: ignore
        from PIL import Image  # type: ignore
    except ImportError:
        raise ImportError("pytesseract/Pillow not installed")

    def _run() -> list[OCRRegion]:
        img = Image.open(image_path)
        data = pytesseract.image_to_data(img, output_type=pytesseract.Output.DICT)
        regions: list[OCRRegion] = []
        for i, text in enumerate(data["text"]):
            text = text.strip()
            if not text:
                continue
            conf = max(0.0, float(data["conf"][i])) / 100.0
            if conf < 0.3:
                continue
            x, y, w, h = data["left"][i], data["top"][i], data["width"][i], data["height"][i]
            regions.append(OCRRegion(text=text, confidence=conf, bbox=[x, y, x + w, y + h]))
        return regions

    return await asyncio.get_event_loop().run_in_executor(None, _run)


async def _ocr_cloud_vision(image_path: Path) -> list[OCRRegion]:
    """Google Cloud Vision OCR (requires CLOUD_VISION_KEY or service account)."""
    import os
    import base64
    import httpx

    api_key = os.getenv("CLOUD_VISION_KEY")
    if not api_key:
        raise ValueError("CLOUD_VISION_KEY not set")

    image_data = base64.b64encode(image_path.read_bytes()).decode()
    payload = {
        "requests": [
            {
                "image": {"content": image_data},
                "features": [{"type": "TEXT_DETECTION"}],
            }
        ]
    }
    url = f"https://vision.googleapis.com/v1/images:annotate?key={api_key}"

    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()

    regions: list[OCRRegion] = []
    for ann in data.get("responses", [{}])[0].get("textAnnotations", []):
        text = ann.get("description", "").strip()
        if not text:
            continue
        verts = ann.get("boundingPoly", {}).get("vertices", [])
        bbox = [[v.get("x", 0), v.get("y", 0)] for v in verts] if verts else None
        regions.append(OCRRegion(text=text, confidence=0.95, bbox=bbox))

    return regions


# --------------------------------------------------------------------------- #
# Public interface
# --------------------------------------------------------------------------- #

async def ocr_image(
    image_path: Path,
    backend: str = "paddleocr",
    lang: str = "en",
) -> ToolResult:
    """
    Run OCR on *image_path* and return all detected text as a ToolResult.

    Falls back gracefully: paddleocr → tesseract → empty result.
    """
    try:
        if backend == "paddleocr":
            regions = await _ocr_paddleocr(image_path, lang=lang)
        elif backend == "tesseract":
            regions = await _ocr_tesseract(image_path)
        elif backend == "cloud_vision":
            regions = await _ocr_cloud_vision(image_path)
        else:
            raise ValueError(f"Unknown OCR backend: {backend}")
    except ImportError:
        # Graceful fallback: try tesseract
        if backend == "paddleocr":
            try:
                regions = await _ocr_tesseract(image_path)
            except ImportError:
                return ToolResult(
                    tool="ocr",
                    ok=False,
                    source_type=SourceType.OCR,
                    text="OCR unavailable — install paddleocr or pytesseract.",
                    raw={},
                    confidence=0.0,
                )
        else:
            return ToolResult(
                tool="ocr",
                ok=False,
                source_type=SourceType.OCR,
                text=f"OCR backend '{backend}' not installed.",
                raw={},
                confidence=0.0,
            )
    except Exception as exc:
        return ToolResult(
            tool="ocr",
            ok=False,
            source_type=SourceType.OCR,
            text=f"OCR error: {exc}",
            raw={},
            confidence=0.0,
        )

    if not regions:
        return ToolResult(
            tool="ocr",
            ok=True,
            source_type=SourceType.OCR,
            text="OCR: no text detected in image.",
            raw={"regions": []},
            confidence=1.0,
        )

    # Filter to high-confidence regions (≥ 0.5)
    high_conf = [r for r in regions if r.confidence >= 0.5]
    all_text = " | ".join(r.text for r in high_conf) if high_conf else " | ".join(r.text for r in regions)
    avg_conf = sum(r.confidence for r in regions) / len(regions)

    return ToolResult(
        tool="ocr",
        ok=True,
        source_type=SourceType.OCR,
        text=f"OCR detected text in {image_path.name}: {all_text}",
        raw={"regions": [r.model_dump() for r in regions]},
        confidence=min(avg_conf, 1.0),
    )
