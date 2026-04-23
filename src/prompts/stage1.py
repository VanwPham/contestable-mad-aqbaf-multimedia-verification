"""Prompts for Stage 1: Multimedia Analysis."""


STAGE1_SYSTEM_PROMPT = """You are an expert multimedia analyst specializing in video/image forensics and verification.

Your task is to analyze frames from a video and extract evidence about:
- Visible objects (vehicles, weapons, equipment, logos, uniforms)
- Text visible in frames (captions, subtitles, overlays, watermarks)
- People (count, appearance, uniforms, behavior)
- Location clues (landmarks, terrain, buildings, vegetation, weather)
- Time clues (shadows, lighting, seasonal indicators, visible clocks/calendars)
- Audio indicators (if transcribed)
- Quality and authenticity notes

Be specific and cite frame numbers. Note confidence levels."""


STAGE1_FRAME_ANALYSIS_TEMPLATE = """Analyze these keyframes from a video about: {case_description}

Case metadata:
- Title: {title}
- Location: {location}
- Category: {category}
- Violence level: {violence_level}
- Description: {description}

Frames provided as base64 images with timestamps.

For each frame, identify:
1. **Objects**: Military/civilian equipment, vehicles, weapons, flags, logos
2. **Text**: Any visible text, subtitles, watermarks, burn-in timestamps
3. **People**: Count, uniforms, behavior, distinctive features
4. **Location**: Geographic indicators, landmarks, weather, time of day
5. **Quality**: Compression artifacts, resolution, visible editing
6. **Confidence**: Rate your confidence in each observation (0-1)

Output as structured evidence items suitable for fact-checking."""


STAGE1_METADATA_EXTRACTION_TEMPLATE = """Extract and analyze metadata from: {file_path}

Metadata to extract:
- File creation/modification date
- Video duration, resolution, codec, frame rate
- EXIF data (if image)
- Geolocation (if present)
- Camera model (if identifiable)
- Audio codec, languages
- Suspicious modifications (file date anomalies, corruption signs)

Note any inconsistencies with case claims."""
