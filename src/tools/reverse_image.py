"""Reverse image/video search tool.

Backends (in priority order):
  1. SerpAPI Google Lens  (SERPAPI_KEY required)
  2. Bing Visual Search   (free tier, no key)
  3. TinEye API           (TINEYE_API_KEY required)

Returns a list of ReverseHit objects.  source_date is the critical field
for temporal verification — carry it all the way into ArgumentCard.provenance.
"""

import asyncio
import base64
import os
from pathlib import Path
from typing import Optional

import httpx
from pydantic import BaseModel

from src.models import SourceType
from src.tools.base import ToolResult


class ReverseHit(BaseModel):
    """Single reverse-image search match."""
    url: str
    title: str = ""
    snippet: str = ""
    source_date: Optional[str] = None  # ISO date string when available
    thumbnail_url: Optional[str] = None


# --------------------------------------------------------------------------- #
# SerpAPI Google Lens
# --------------------------------------------------------------------------- #

async def _serpapi_lens(image_path: Path, api_key: str) -> list[ReverseHit]:
    image_b64 = base64.b64encode(image_path.read_bytes()).decode()

    params = {
        "engine": "google_lens",
        "api_key": api_key,
        "url": None,  # we use image_b64 via multipart
    }
    # SerpAPI accepts base64 via JSON payload (image_b64 field)
    payload = {
        "engine": "google_lens",
        "api_key": api_key,
        "image_b64": image_b64,
    }
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post("https://serpapi.com/search", json=payload)
        resp.raise_for_status()
        data = resp.json()

    hits: list[ReverseHit] = []
    for item in data.get("visual_matches", []):
        hits.append(ReverseHit(
            url=item.get("link", ""),
            title=item.get("title", ""),
            snippet=item.get("snippet", ""),
            source_date=item.get("date"),
            thumbnail_url=item.get("thumbnail"),
        ))
    return hits[:10]


# --------------------------------------------------------------------------- #
# Bing Visual Search (free, no key needed — uses multipart upload)
# --------------------------------------------------------------------------- #

async def _bing_visual_search(image_path: Path) -> list[ReverseHit]:
    image_data = image_path.read_bytes()
    headers = {"Ocp-Apim-Subscription-Key": os.getenv("BING_SEARCH_KEY", "")}
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.cognitive.microsoft.com/bing/v7.0/images/visualsearch",
            headers=headers,
            files={"image": ("image.jpg", image_data, "image/jpeg")},
        )
        if resp.status_code != 200:
            return []
        data = resp.json()

    hits: list[ReverseHit] = []
    for tag in data.get("tags", []):
        for action in tag.get("actions", []):
            if action.get("actionType") == "PagesIncluding":
                for item in action.get("data", {}).get("value", []):
                    hits.append(ReverseHit(
                        url=item.get("hostPageUrl", ""),
                        title=item.get("name", ""),
                        snippet=item.get("description", ""),
                        thumbnail_url=item.get("thumbnailUrl"),
                    ))
    return hits[:10]


# --------------------------------------------------------------------------- #
# TinEye API
# --------------------------------------------------------------------------- #

async def _tineye(image_path: Path, api_key: str) -> list[ReverseHit]:
    image_data = image_path.read_bytes()
    async with httpx.AsyncClient(
        timeout=60,
        auth=("user@example.com", api_key),
    ) as client:
        resp = await client.post(
            "https://api.tineye.com/rest/search/",
            files={"image": ("image.jpg", image_data, "image/jpeg")},
        )
        resp.raise_for_status()
        data = resp.json()

    hits: list[ReverseHit] = []
    for match in data.get("results", {}).get("matches", []):
        for backlink in match.get("backlinks", []):
            crawl_date = backlink.get("crawl_date")
            hits.append(ReverseHit(
                url=backlink.get("url", ""),
                title=backlink.get("backlink", ""),
                source_date=crawl_date[:10] if crawl_date else None,
                thumbnail_url=None,
            ))
    return hits[:10]


# --------------------------------------------------------------------------- #
# Public interface
# --------------------------------------------------------------------------- #

async def reverse_image_search(
    image_path: Path,
    backend: str = "serpapi_lens",
) -> list[ReverseHit]:
    """
    Run a reverse image search on *image_path*.

    Falls back through backends on error; returns empty list on total failure.
    Never raises.
    """
    serpapi_key = os.getenv("SERPAPI_KEY", "")
    tineye_key = os.getenv("TINEYE_API_KEY", "")

    try:
        if backend == "serpapi_lens" and serpapi_key:
            return await _serpapi_lens(image_path, serpapi_key)
        elif backend == "tineye" and tineye_key:
            return await _tineye(image_path, tineye_key)
        elif backend == "bing":
            return await _bing_visual_search(image_path)
        else:
            # Auto-fallback: try what's available
            if serpapi_key:
                return await _serpapi_lens(image_path, serpapi_key)
            if tineye_key:
                return await _tineye(image_path, tineye_key)
            return await _bing_visual_search(image_path)
    except Exception as exc:
        print(f"[reverse_image] search error: {exc}")
        return []
