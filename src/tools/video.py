"""Video keyframe extraction tool."""

import asyncio
import contextlib
import os
from pathlib import Path
from typing import Optional

from pydantic import BaseModel

from .base import BaseTool


@contextlib.contextmanager
def _suppress_stderr():
    """Redirect OS-level stderr to /dev/null to silence FFmpeg/swscaler noise.

    cv2/FFmpeg write directly to fd 2, so Python-level sys.stderr redirect
    has no effect — must dup2 at the OS level.
    """
    saved = os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(saved)
        os.close(devnull)


class KeyframeResult(BaseModel):
    """Result of keyframe extraction."""
    frame_number: int
    timestamp_sec: float
    image_path: Path


async def extract_keyframes(
    video_path: Path,
    method: str = "scene_detect",
    max_frames: int = 10,
    output_dir: Optional[Path] = None,
) -> list[KeyframeResult]:
    """
    Extract keyframes from video.

    Args:
        video_path: Path to video file
        method: Extraction method ("scene_detect" or "uniform")
        max_frames: Maximum number of frames to extract
        output_dir: Directory to save extracted frames (default: temp dir)

    Returns:
        List of KeyframeResult with frame paths
    """
    if not video_path.exists():
        raise FileNotFoundError(f"Video file not found: {video_path}")

    if method == "scene_detect":
        return await _extract_keyframes_scene_detect(video_path, max_frames, output_dir)
    elif method == "uniform":
        return await _extract_keyframes_uniform(video_path, max_frames, output_dir)
    else:
        raise ValueError(f"Unknown extraction method: {method}")


async def _extract_keyframes_scene_detect(
    video_path: Path,
    max_frames: int,
    output_dir: Optional[Path],
) -> list[KeyframeResult]:
    """
    Extract keyframes using scene detection (scenedetect).

    Detects scene boundaries and extracts frame at each boundary.
    Uses cv2 for frame reading to handle interlaced video properly.
    """
    try:
        import cv2
        from scenedetect import open_video, SceneManager, ContentDetector
        from PIL import Image
    except ImportError:
        raise ImportError("scenedetect, opencv-python, and Pillow required for scene-based extraction")

    if output_dir is None:
        output_dir = Path("/tmp/mv2026_frames")
    output_dir.mkdir(parents=True, exist_ok=True)

    video = open_video(str(video_path))
    scene_manager = SceneManager()
    scene_manager.add_detector(ContentDetector(threshold=27.0))
    scene_manager.detect_scenes(video)
    if hasattr(scene_manager, "get_scenes"):
        scenes = scene_manager.get_scenes()
    else:
        scenes = scene_manager.get_scene_list()

    # Limit to max_frames
    if len(scenes) > max_frames:
        # Select evenly spaced scenes
        step = len(scenes) // max_frames
        scenes = scenes[::step][:max_frames]

    # Use cv2 to extract frames (handles interlaced video better).
    # Suppress FFmpeg swscaler warnings at the fd level.
    results = []
    with _suppress_stderr():
        cap = cv2.VideoCapture(str(video_path))

        for i, scene in enumerate(scenes):
            frame_num = scene[0].get_frames()
            timestamp = scene[0].get_seconds()

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
            ret, frame = cap.read()

            if ret and frame is not None:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_path = output_dir / f"frame_{i:04d}.jpg"
                Image.fromarray(frame_rgb).save(frame_path, "JPEG", quality=95)
                results.append(KeyframeResult(
                    frame_number=frame_num,
                    timestamp_sec=timestamp,
                    image_path=frame_path,
                ))

        cap.release()
    return results


async def _extract_keyframes_uniform(
    video_path: Path,
    max_frames: int,
    output_dir: Optional[Path],
) -> list[KeyframeResult]:
    """
    Extract keyframes uniformly across video duration.
    """
    try:
        import cv2
        from PIL import Image
    except ImportError:
        raise ImportError("opencv-python and Pillow required for uniform extraction")

    if output_dir is None:
        output_dir = Path("/tmp/mv2026_frames")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    with _suppress_stderr():
        cap = cv2.VideoCapture(str(video_path))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        if total_frames == 0:
            cap.release()
            raise ValueError(f"Could not read video: {video_path}")

        frame_interval = max(1, total_frames // max_frames)
        frame_idx = 0

        while frame_idx < total_frames:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()

            if not ret:
                break

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            timestamp = frame_idx / fps if fps > 0 else 0
            result_idx = len(results)
            frame_path = output_dir / f"frame_{result_idx:04d}.jpg"
            Image.fromarray(frame_rgb).save(frame_path, "JPEG", quality=95)

            results.append(KeyframeResult(
                frame_number=frame_idx,
                timestamp_sec=timestamp,
                image_path=frame_path,
            ))

            frame_idx += frame_interval

        cap.release()
    return results
