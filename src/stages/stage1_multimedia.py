"""Stage 1: Raw Multimedia Processing."""

import asyncio
import base64
import json
from pathlib import Path
from typing import Optional

from src.models import (
    CaseInput, Evidence, EvidencePool, SourceType
)
from src.config import PipelineConfig
from src.tools import extract_keyframes
from src.llm import call_model_with_images, call_model
from src.prompts.stage1 import (
    STAGE1_SYSTEM_PROMPT,
    STAGE1_FRAME_ANALYSIS_TEMPLATE,
    STAGE1_METADATA_EXTRACTION_TEMPLATE,
)


async def run_stage1(case_input: CaseInput, config: PipelineConfig) -> EvidencePool:
    """
    Stage 1: Extract raw evidence from multimedia content.

    Steps:
    1. Detect media type (video/image)
    2. Extract keyframes (if video)
    3. Analyze frames with multimodal LLM
    4. Extract metadata
    5. Combine into evidence pool

    Args:
        case_input: Input case with metadata and media paths
        config: Pipeline configuration

    Returns:
        EvidencePool: Extracted evidence items
    """
    evidences = []

    # Social-media scrape (Stage1 first step — high-confidence structured data)
    social_link = case_input.metadata.social_media_link
    if config.tools.social_scraper.enabled and social_link:
        print(f"      Scraping social post: {social_link}")
        social_evidence = await _run_social_scrape(social_link, config)
        if social_evidence:
            evidences.append(social_evidence)

    # Geocode location from metadata (when enabled)
    if config.tools.geocode.enabled and case_input.metadata.location:
        from src.tools.geocode import geocode_place
        print(f"      Geocoding: {case_input.metadata.location}")
        try:
            geo_hit = await geocode_place(case_input.metadata.location)
            if geo_hit:
                evidences.append(Evidence(
                    id="geocode_metadata",
                    text=f"Geocode result for '{case_input.metadata.location}': "
                         f"lat={geo_hit.lat:.5f}, lon={geo_hit.lon:.5f}, "
                         f"display='{geo_hit.display_name}'",
                    source_type=SourceType.GEOCODE,
                    source_url=geo_hit.source_url,
                    raw_data=geo_hit.model_dump(),
                    confidence=geo_hit.confidence,
                ))
        except Exception as exc:
            print(f"      Geocode error: {exc}")

    # Process media file(s)
    media_path = case_input.media_path
    if media_path.is_file():
        print(f"      Processing: {media_path.name}")
        file_evidences = await _process_media_file(media_path, case_input, config)
        evidences.extend(file_evidences)
    elif media_path.is_dir():
        media_files = [p for p in media_path.rglob("*") if p.is_file() and _is_media_file(p)]
        print(f"      Found {len(media_files)} media file(s)")
        for item_path in media_files:
            print(f"      Processing: {item_path.name}")
            file_evidences = await _process_media_file(item_path, case_input, config)
            evidences.extend(file_evidences)

    # Create evidence pool
    evidence_pool = EvidencePool(
        case_id=case_input.case_id,
        evidences=evidences,
    )

    return evidence_pool


async def _process_media_file(
    file_path: Path,
    case_input: CaseInput,
    config: PipelineConfig,
) -> list[Evidence]:
    """Process a single media file (video or image)."""
    evidences = []

    if _is_video(file_path):
        video_evidences = await _process_video(file_path, case_input, config)
        evidences.extend(video_evidences)
    elif _is_image(file_path):
        image_evidences = await _process_image(file_path, case_input, config)
        evidences.extend(image_evidences)

    return evidences


def _is_media_file(path: Path) -> bool:
    """Check if file is video or image."""
    return _is_video(path) or _is_image(path)


def _is_video(path: Path) -> bool:
    """Check if file is video."""
    video_extensions = {".mp4", ".mkv", ".avi", ".mov", ".flv", ".wmv", ".webm"}
    return path.suffix.lower() in video_extensions


def _is_image(path: Path) -> bool:
    """Check if file is image."""
    image_extensions = {".jpg", ".jpeg", ".png", ".gif", ".bmp", ".tiff", ".webp"}
    return path.suffix.lower() in image_extensions


async def _process_video(
    video_path: Path,
    case_input: CaseInput,
    config: PipelineConfig,
) -> list[Evidence]:
    """
    Process video: extract keyframes, analyze with MLLM, extract metadata.
    """
    evidences = []

    # Extract keyframes
    keyframes = await extract_keyframes(
        video_path,
        method=config.keyframe_method,
        max_frames=config.max_keyframes,
    )

    # Analyze frames with MLLM
    frame_paths = [kf.image_path for kf in keyframes]
    frame_analyses = await _analyze_frames_with_mllm(
        frame_paths,
        keyframes,
        case_input,
        config.multimedia_model,
    )
    evidences.extend(frame_analyses)

    # OCR on keyframes (parallel, when enabled)
    if config.tools.ocr.enabled and frame_paths:
        ocr_evidences = await _run_ocr_on_frames(frame_paths, config)
        evidences.extend(ocr_evidences)

    # Reverse image search on top keyframes (when enabled)
    if config.tools.reverse_image.enabled and frame_paths:
        rev_evidences = await _run_reverse_image_search(frame_paths[:3], config)
        evidences.extend(rev_evidences)

    # ASR on video (when enabled)
    if config.tools.asr.enabled:
        asr_evidence = await _run_asr(video_path, config)
        if asr_evidence:
            evidences.append(asr_evidence)

    # Extract metadata (ffprobe for video when enabled)
    metadata_evidence = await _extract_metadata(video_path, case_input, config)
    if metadata_evidence:
        evidences.append(metadata_evidence)

    return evidences


async def _process_image(
    image_path: Path,
    case_input: CaseInput,
    config: PipelineConfig,
) -> list[Evidence]:
    """
    Process image: analyze with MLLM, extract metadata.
    """
    evidences = []

    # Analyze image with MLLM
    image_analyses = await _analyze_frames_with_mllm(
        [image_path],
        [],  # No keyframe metadata
        case_input,
        config.multimedia_model,
    )
    evidences.extend(image_analyses)

    # OCR on image (when enabled)
    if config.tools.ocr.enabled:
        ocr_evidences = await _run_ocr_on_frames([image_path], config)
        evidences.extend(ocr_evidences)

    # Reverse image search (when enabled)
    if config.tools.reverse_image.enabled:
        rev_evidences = await _run_reverse_image_search([image_path], config)
        evidences.extend(rev_evidences)

    # Extract metadata (EXIF for image)
    metadata_evidence = await _extract_metadata(image_path, case_input, config)
    if metadata_evidence:
        evidences.append(metadata_evidence)

    return evidences


async def _analyze_frames_with_mllm(
    frame_paths: list[Path],
    keyframes: list = None,
    case_input: CaseInput = None,
    model_config = None,
) -> list[Evidence]:
    """
    Send frames to multimodal LLM for analysis.

    Returns evidence items for each frame.
    """
    if not frame_paths or not model_config:
        return []

    evidences = []

    for i, frame_path in enumerate(frame_paths):
        try:
            print(f"        Frame {i+1}/{len(frame_paths)}: {frame_path.name} → LLM analysis...")
            timestamp = None
            if keyframes and i < len(keyframes):
                timestamp = keyframes[i].timestamp_sec

            prompt = STAGE1_FRAME_ANALYSIS_TEMPLATE.format(
                case_description=case_input.metadata.description,
                title=case_input.metadata.title,
                location=case_input.metadata.location,
                category=case_input.metadata.category,
                violence_level=case_input.metadata.violence_level or "unknown",
                description=case_input.metadata.description,
            )

            # Call multimodal LLM via shared dispatcher
            analysis_text = await call_model_with_images(
                prompt=prompt,
                image_paths=[frame_path],
                model_config=model_config,
                system=STAGE1_SYSTEM_PROMPT,
            )

            # Create evidence
            evidence = Evidence(
                id=f"frame_{i}",
                text=analysis_text,
                source_type=SourceType.FRAME,
                raw_data={
                    "frame_index": i,
                    "timestamp": timestamp,
                    "frame_path": str(frame_path),
                },
                confidence=0.8,
            )
            evidences.append(evidence)

        except Exception as e:
            print(f"Error analyzing frame {i}: {e}")

    return evidences


async def _extract_metadata(
    file_path: Path,
    case_input: CaseInput,
    config: Optional[PipelineConfig] = None,
) -> Optional[Evidence]:
    """
    Extract file metadata (EXIF for images; ffprobe for video; file stats always).
    """
    metadata_dict: dict = {}

    try:
        # File stats (always available)
        stat = file_path.stat()
        metadata_dict["file_size"] = stat.st_size
        metadata_dict["created_time"] = stat.st_ctime
        metadata_dict["modified_time"] = stat.st_mtime

        if _is_video(file_path):
            # Use ffprobe if enabled
            use_ffprobe = (config is None) or (config.tools.ffprobe)
            if use_ffprobe:
                from src.tools.ffprobe import probe_video
                result = await probe_video(file_path)
                if result.ok:
                    metadata_dict.update(result.raw.get("format", {}).get("tags", {}))
                    metadata_dict["ffprobe_highlights"] = result.text
                    return Evidence(
                        id="metadata",
                        text=result.text,
                        source_type=SourceType.METADATA,
                        raw_data=result.raw,
                        confidence=1.0,
                    )
        elif _is_image(file_path):
            try:
                from PIL.Image import open as open_image
                from PIL.ExifTags import TAGS
                img = open_image(file_path)
                exif_data = img._getexif()
                if exif_data:
                    for tag_id, value in exif_data.items():
                        tag_name = TAGS.get(tag_id, tag_id)
                        metadata_dict[tag_name] = str(value)[:200]
            except ImportError:
                pass

        metadata_text = json.dumps(metadata_dict, indent=2, default=str)
        return Evidence(
            id="metadata",
            text=metadata_text,
            source_type=SourceType.METADATA,
            raw_data=metadata_dict,
            confidence=1.0,
        )

    except Exception as e:
        print(f"Error extracting metadata from {file_path}: {e}")
        return None


# ============================================================================
# Phase-2 tool helpers
# ============================================================================

async def _run_ocr_on_frames(
    frame_paths: list[Path],
    config: PipelineConfig,
) -> list[Evidence]:
    """Run OCR on multiple frames concurrently; return Evidence items."""
    from src.tools.ocr import ocr_image

    backend = config.tools.ocr.backend

    async def _ocr_one(path: Path, idx: int) -> Optional[Evidence]:
        try:
            result = await ocr_image(path, backend=backend)
            if not result.ok or "no text detected" in result.text.lower():
                return None
            return Evidence(
                id=f"ocr_{idx}",
                text=result.text,
                source_type=SourceType.OCR,
                raw_data=result.raw,
                confidence=result.confidence,
            )
        except Exception as exc:
            print(f"      OCR error on {path.name}: {exc}")
            return None

    tasks = [_ocr_one(p, i) for i, p in enumerate(frame_paths)]
    results = await asyncio.gather(*tasks)
    return [e for e in results if e is not None]


async def _run_reverse_image_search(
    frame_paths: list[Path],
    config: PipelineConfig,
) -> list[Evidence]:
    """Run reverse image search on select frames; return Evidence items."""
    from src.tools.reverse_image import reverse_image_search

    backend = config.tools.reverse_image.backend
    all_evidences: list[Evidence] = []

    for i, path in enumerate(frame_paths):
        try:
            hits = await reverse_image_search(path, backend=backend)
            for j, hit in enumerate(hits):
                text_parts = [f"Reverse image search match: {hit.title}"]
                if hit.snippet:
                    text_parts.append(hit.snippet)
                if hit.source_date:
                    text_parts.append(f"Source date: {hit.source_date}")
                all_evidences.append(Evidence(
                    id=f"reverse_search_{i}_{j}",
                    text=" — ".join(text_parts),
                    source_type=SourceType.REVERSE_SEARCH,
                    source_url=hit.url,
                    raw_data=hit.model_dump(),
                    confidence=0.7,
                ))
        except Exception as exc:
            print(f"      Reverse image search error on {path.name}: {exc}")

    return all_evidences


async def _run_asr(video_path: Path, config: PipelineConfig) -> Optional[Evidence]:
    """Transcribe audio track of a video; return Evidence item."""
    from src.tools.asr import transcribe

    backend = config.tools.asr.backend
    try:
        result = await transcribe(video_path, backend=backend)
        # confidence == 0.0 means no speech or failed — discard
        if not result.ok or result.confidence == 0.0:
            return None
        return Evidence(
            id="asr",
            text=result.text,
            source_type=SourceType.ASR,
            raw_data=result.raw,
            confidence=result.confidence,
        )
    except Exception as exc:
        print(f"      ASR error: {exc}")
        return None


async def _run_social_scrape(url: str, config: PipelineConfig) -> Optional[Evidence]:
    """Fetch social-media post metadata; return Evidence item."""
    from src.tools.social import fetch_post

    try:
        post = await fetch_post(url)
        if post is None:
            return None
        lines = [f"Social media post from {post.platform} (@{post.handle}):"]
        if post.caption:
            lines.append(f"Caption: {post.caption}")
        if post.timestamp_utc:
            lines.append(f"Posted: {post.timestamp_utc}")
        if post.views is not None:
            lines.append(f"Views: {post.views:,}")
        if post.likes is not None:
            lines.append(f"Likes: {post.likes:,}")
        if post.verified:
            lines.append("Account: verified")
        return Evidence(
            id="social_media",
            text=" | ".join(lines),
            source_type=SourceType.SOCIAL_MEDIA,
            source_url=url,
            raw_data=post.model_dump(),
            confidence=0.9,
        )
    except Exception as exc:
        print(f"      Social scrape error: {exc}")
        return None
