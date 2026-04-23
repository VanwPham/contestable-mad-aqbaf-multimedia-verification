"""Shared LLM dispatcher - single source of truth for all provider calls.

Migrated from the deprecated `google.generativeai` (google-generativeai)
package to the new `google.genai` (google-genai) SDK.

Usage:
    from src.llm import call_model, call_model_with_images

    text = await call_model(prompt, model_config, system_prompt)
    text = await call_model_with_images(prompt, image_parts, model_config)
"""

import asyncio
import logging
import os
import random
from pathlib import Path
from typing import Awaitable, Callable

from src.config import ModelConfig

logger = logging.getLogger(__name__)


# Retry knobs
_GOOGLE_RETRY_ATTEMPTS = 5
_GOOGLE_QUOTA_DELAY_SEC = 65.0        # base wait after RESOURCE_EXHAUSTED
_GOOGLE_QUOTA_JITTER_SEC = 15.0       # uniform jitter added to quota delay
_GOOGLE_TRANSIENT_BASE_DELAY_SEC = 2.0  # exponential base for 5xx errors

# Rate-limit state — call configure_google_rate_limit() once at pipeline start.
# Slot-based throttle: each of `_google_max_concurrent` semaphore slots is held
# for `60 * max_concurrent / rpm` seconds after a successful call, which spreads
# throughput evenly across the minute without a strict sequential lock.
_google_rpm: int = 60
_google_max_concurrent: int = 5
_google_semaphore: asyncio.Semaphore | None = None


def configure_google_rate_limit(rpm: int, max_concurrent: int) -> None:
    """Set Google API rate limits. Call once before run_pipeline()."""
    global _google_rpm, _google_max_concurrent, _google_semaphore
    _google_rpm = max(1, rpm)
    _google_max_concurrent = max(1, max_concurrent)
    _google_semaphore = asyncio.Semaphore(_google_max_concurrent)
    logger.info("Google rate limit configured: %d RPM, %d concurrent", rpm, max_concurrent)


def _get_google_semaphore() -> asyncio.Semaphore:
    global _google_semaphore
    if _google_semaphore is None:
        _google_semaphore = asyncio.Semaphore(_google_max_concurrent)
    return _google_semaphore


# ============================================================================
# Public dispatcher
# ============================================================================

async def call_model(
    prompt: str,
    model_config: ModelConfig,
    system: str = "",
) -> str:
    """Dispatch a text-only LLM call to the correct provider."""
    provider = model_config.provider.lower()
    if provider == "anthropic":
        return await _call_claude(prompt, model_config, system)
    elif provider == "openai":
        return await _call_gpt(prompt, model_config, system)
    elif provider == "google":
        return await _call_gemini(prompt, model_config, system)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


async def call_model_with_images(
    prompt: str,
    image_paths: list[Path],
    model_config: ModelConfig,
    system: str = "",
) -> str:
    """Dispatch a multimodal (text + images) LLM call."""
    provider = model_config.provider.lower()
    if provider == "google":
        return await _call_gemini_with_images(prompt, image_paths, model_config, system)
    elif provider == "openai":
        return await _call_gpt_with_images(prompt, image_paths, model_config, system)
    elif provider == "anthropic":
        return await _call_claude_with_images(prompt, image_paths, model_config, system)
    else:
        raise ValueError(f"Unsupported provider for multimodal: {provider}")


# ============================================================================
# Google Gemini — new google-genai SDK
# ============================================================================

def _get_gemini_client():
    """Create a google.genai Client (singleton-ish, cheap to create)."""
    from google import genai
    api_key = os.environ.get("GOOGLE_API_KEY", "")
    return genai.Client(api_key=api_key)


def _is_retryable_google_error(exc: Exception) -> bool:
    """Return True for transient Google API failures worth retrying."""
    try:
        from google.genai.errors import APIError, ClientError, ServerError
    except ImportError:
        return False

    if not isinstance(exc, (APIError, ClientError, ServerError)):
        return False

    code = getattr(exc, "code", None)
    status = str(getattr(exc, "status", "")).upper()
    message = str(getattr(exc, "message", exc)).upper()
    return code in {429, 500, 502, 503, 504} or "RESOURCE_EXHAUSTED" in status or "RESOURCE_EXHAUSTED" in message


def _quota_retry_delay(exc: Exception) -> float:
    """Return seconds to wait before retrying a quota/rate-limit error.

    Reads Retry-After from the error details when available; falls back to
    _GOOGLE_QUOTA_DELAY_SEC plus random jitter to avoid thundering herd.
    """
    # google-genai wraps gRPC status details; retry_info may carry a delay
    for attr in ("details", "error", "metadata"):
        details = getattr(exc, attr, None)
        if not details:
            continue
        # details can be a list of proto messages or a dict
        items = details if isinstance(details, (list, tuple)) else [details]
        for item in items:
            retry_delay = getattr(item, "retry_delay", None)
            if retry_delay is not None:
                seconds = getattr(retry_delay, "seconds", 0) or 0
                nanos = getattr(retry_delay, "nanos", 0) or 0
                total = seconds + nanos / 1e9
                if total > 0:
                    return total + random.uniform(0, 5)

    return _GOOGLE_QUOTA_DELAY_SEC + random.uniform(0, _GOOGLE_QUOTA_JITTER_SEC)


async def _call_google_with_retries(
    func: Callable[[], Awaitable[str]],
    *,
    model_name: str,
) -> str:
    """Rate-limited Google API call with retry on transient and quota errors.

    Uses a slot-based semaphore: each slot is held for
    ``60 * max_concurrent / rpm`` seconds after a successful call so that
    throughput stays at or below the configured RPM without serialising all
    calls behind a single lock.
    """
    sem = _get_google_semaphore()
    # Seconds each slot must be occupied to cap throughput at _google_rpm.
    # Safety margin: divide by 0.9 so we stay ~10% under the hard limit.
    min_hold_sec = 60.0 * _google_max_concurrent / (_google_rpm * 0.9)

    for attempt in range(1, _GOOGLE_RETRY_ATTEMPTS + 1):
        try:
            async with sem:
                t0 = asyncio.get_running_loop().time()
                result = await func()
                elapsed = asyncio.get_running_loop().time() - t0
                remaining = min_hold_sec - elapsed
                if remaining > 0:
                    await asyncio.sleep(remaining)
            return result
        except Exception as exc:
            if not _is_retryable_google_error(exc) or attempt == _GOOGLE_RETRY_ATTEMPTS:
                raise

            code = getattr(exc, "code", None)
            status = str(getattr(exc, "status", "")).upper()
            is_quota = code == 429 or "RESOURCE_EXHAUSTED" in status

            if is_quota:
                delay = _quota_retry_delay(exc)
                kind = "quota"
            else:
                delay = _GOOGLE_TRANSIENT_BASE_DELAY_SEC * (2 ** (attempt - 1))
                kind = "transient"

            logger.warning(
                "Google API %s error from %s (attempt %d/%d): %s — retrying in %.1fs.",
                kind, model_name, attempt, _GOOGLE_RETRY_ATTEMPTS, exc, delay,
            )
            await asyncio.sleep(delay)


async def _call_gemini(prompt: str, model_config: ModelConfig, system: str) -> str:
    """Call Google Gemini (text-only) via the new google-genai SDK."""
    from google.genai import types

    client = _get_gemini_client()

    config = types.GenerateContentConfig(
        temperature=model_config.temperature,
        max_output_tokens=model_config.max_tokens,
    )
    if system:
        config.system_instruction = system

    async def _generate() -> str:
        response = await client.aio.models.generate_content(
            model=model_config.model,
            contents=prompt,
            config=config,
        )
        return response.text or ""

    return await _call_google_with_retries(_generate, model_name=model_config.model)


async def _call_gemini_with_images(
    prompt: str,
    image_paths: list[Path],
    model_config: ModelConfig,
    system: str = "",
) -> str:
    """Call Google Gemini with images via the new google-genai SDK."""
    from google.genai import types

    client = _get_gemini_client()

    # Build content parts: images first, then prompt text
    parts: list[types.Part] = []
    for img_path in image_paths:
        img_bytes = img_path.read_bytes()
        # Determine mime type from extension
        suffix = img_path.suffix.lower()
        mime_map = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".gif": "image/gif",
            ".webp": "image/webp",
            ".bmp": "image/bmp",
        }
        mime_type = mime_map.get(suffix, "image/png")
        parts.append(types.Part.from_bytes(data=img_bytes, mime_type=mime_type))
    parts.append(types.Part.from_text(text=prompt))

    config = types.GenerateContentConfig(
        temperature=model_config.temperature,
        max_output_tokens=model_config.max_tokens,
    )
    if system:
        config.system_instruction = system

    async def _generate() -> str:
        response = await client.aio.models.generate_content(
            model=model_config.model,
            contents=parts,
            config=config,
        )
        return response.text or ""

    return await _call_google_with_retries(_generate, model_name=model_config.model)


# ============================================================================
# Anthropic Claude
# ============================================================================

async def _call_claude(prompt: str, model_config: ModelConfig, system: str) -> str:
    """Call Anthropic Claude (text-only)."""
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("anthropic package required")
    client = Anthropic()
    kwargs: dict = dict(
        model=model_config.model,
        max_tokens=model_config.max_tokens,
        temperature=model_config.temperature,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    message = client.messages.create(**kwargs)
    return message.content[0].text if message.content else ""


async def _call_claude_with_images(
    prompt: str,
    image_paths: list[Path],
    model_config: ModelConfig,
    system: str = "",
) -> str:
    """Call Anthropic Claude with images."""
    import base64
    try:
        from anthropic import Anthropic
    except ImportError:
        raise ImportError("anthropic package required")

    client = Anthropic()
    content: list[dict] = []
    for img_path in image_paths:
        image_data = base64.standard_b64encode(img_path.read_bytes()).decode()
        suffix = img_path.suffix.lower()
        media_type = "image/png" if suffix == ".png" else "image/jpeg"
        content.append({
            "type": "image",
            "source": {"type": "base64", "media_type": media_type, "data": image_data},
        })
    content.append({"type": "text", "text": prompt})

    kwargs: dict = dict(
        model=model_config.model,
        max_tokens=model_config.max_tokens,
        messages=[{"role": "user", "content": content}],
    )
    if system:
        kwargs["system"] = system
    response = client.messages.create(**kwargs)
    return response.content[0].text if response.content else ""


# ============================================================================
# OpenAI GPT
# ============================================================================

async def _call_gpt(prompt: str, model_config: ModelConfig, system: str) -> str:
    """Call OpenAI GPT (text-only)."""
    try:
        from openai import AsyncOpenAI
    except ImportError:
        raise ImportError("openai package required")
    client = AsyncOpenAI()
    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    response = await client.chat.completions.create(
        model=model_config.model,
        max_tokens=model_config.max_tokens,
        temperature=model_config.temperature,
        messages=messages,
    )
    return response.choices[0].message.content if response.choices else ""


async def _call_gpt_with_images(
    prompt: str,
    image_paths: list[Path],
    model_config: ModelConfig,
    system: str = "",
) -> str:
    """Call OpenAI GPT-4V with images."""
    import base64
    try:
        from openai import AsyncOpenAI
    except ImportError:
        raise ImportError("openai package required")

    client = AsyncOpenAI()
    content: list[dict] = [{"type": "text", "text": prompt}]
    for img_path in image_paths:
        image_data = base64.standard_b64encode(img_path.read_bytes()).decode()
        content.append({
            "type": "image_url",
            "image_url": {"url": f"data:image/png;base64,{image_data}"},
        })

    messages: list[dict] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})

    response = await client.chat.completions.create(
        model=model_config.model,
        max_tokens=model_config.max_tokens,
        temperature=model_config.temperature,
        messages=messages,
    )
    return response.choices[0].message.content if response.choices else ""
