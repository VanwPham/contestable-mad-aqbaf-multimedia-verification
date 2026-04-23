"""External tool integrations."""

from .base import BaseTool, ToolResult
from .video import extract_keyframes, KeyframeResult
from .search import execute_search, SearchResult, deduplicate_results
from .ffprobe import probe_video
from .ocr import ocr_image, OCRRegion
from .social import fetch_post, PostMetadata
from .reverse_image import reverse_image_search, ReverseHit
from .factcheck import factcheck_search, factcheck_search_tool, FactCheckHit
from .geocode import geocode_place, geocode_tool, GeoHit, dms_string, haversine_km
from .asr import transcribe
from .forensic import analyze as forensic_analyze

__all__ = [
    "BaseTool",
    "ToolResult",
    "extract_keyframes",
    "KeyframeResult",
    "execute_search",
    "SearchResult",
    "deduplicate_results",
    "probe_video",
    "ocr_image",
    "OCRRegion",
    "fetch_post",
    "PostMetadata",
    "reverse_image_search",
    "ReverseHit",
    "factcheck_search",
    "factcheck_search_tool",
    "FactCheckHit",
    "geocode_place",
    "geocode_tool",
    "GeoHit",
    "dms_string",
    "haversine_km",
    "transcribe",
    "forensic_analyze",
]
