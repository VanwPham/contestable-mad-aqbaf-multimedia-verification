"""Geolocation tool.

Backends:
  nominatim  — OSM Nominatim (free, no key, 1 req/s TOS)
  mapillary  — Mapillary street-level API (optional, requires key)

Coordinates are returned in decimal degrees; caller should format
as DD°MM'SS when writing to reports.
"""

import asyncio
import math
import os
import time
from typing import Optional

import httpx
from pydantic import BaseModel

from src.models import SourceType
from src.tools.base import ToolResult

_NOMINATIM_URL = "https://nominatim.openstreetmap.org/search"
_USER_AGENT = "MV2026-pipeline/1.0 (research; vanphamanh2303@gmail.com)"

# Respect 1 req/s TOS
_last_nominatim_call: float = 0.0
_nominatim_lock = asyncio.Lock()


class GeoHit(BaseModel):
    """A geocode result."""
    lat: float
    lon: float
    display_name: str = ""
    osm_type: str = ""
    osm_id: Optional[int] = None
    confidence: float = 0.8
    source_url: Optional[str] = None


def dms_string(lat: float, lon: float) -> str:
    """Format decimal degrees as DD°MM'SS.ss" N/S E/W."""
    def _to_dms(d: float) -> tuple[int, int, float]:
        d = abs(d)
        deg = int(d)
        m = (d - deg) * 60
        mins = int(m)
        secs = (m - mins) * 60
        return deg, mins, secs

    lat_d, lat_m, lat_s = _to_dms(lat)
    lon_d, lon_m, lon_s = _to_dms(lon)
    lat_h = "N" if lat >= 0 else "S"
    lon_h = "E" if lon >= 0 else "W"
    return (
        f"{lat_d:02d}°{lat_m:02d}'{lat_s:05.2f}\" {lat_h} "
        f"{lon_d:03d}°{lon_m:02d}'{lon_s:05.2f}\" {lon_h}"
    )


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in kilometres."""
    R = 6371.0
    phi1, phi2 = math.radians(lat1), math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlam = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
    return 2 * R * math.asin(math.sqrt(a))


async def geocode_place(place: str, country_code: str = "") -> Optional[GeoHit]:
    """
    Forward-geocode a place name using OSM Nominatim.

    Respects 1 req/s TOS via an async lock + sleep.
    Returns None if no result found or on error.
    """
    global _last_nominatim_call

    if not place.strip():
        return None

    params = {
        "q": place,
        "format": "jsonv2",
        "limit": 1,
        "addressdetails": 0,
    }
    if country_code:
        params["countrycodes"] = country_code

    async with _nominatim_lock:
        now = time.monotonic()
        wait = 1.05 - (now - _last_nominatim_call)
        if wait > 0:
            await asyncio.sleep(wait)

        try:
            async with httpx.AsyncClient(
                timeout=10,
                headers={"User-Agent": _USER_AGENT},
            ) as client:
                resp = await client.get(_NOMINATIM_URL, params=params)
                _last_nominatim_call = time.monotonic()
                resp.raise_for_status()
                data = resp.json()
        except Exception as exc:
            _last_nominatim_call = time.monotonic()
            print(f"[geocode] Nominatim error: {exc}")
            return None

    if not data:
        return None

    hit = data[0]
    lat = float(hit.get("lat", 0))
    lon = float(hit.get("lon", 0))
    importance = float(hit.get("importance", 0.5))

    return GeoHit(
        lat=lat,
        lon=lon,
        display_name=hit.get("display_name", place),
        osm_type=hit.get("osm_type", ""),
        osm_id=hit.get("osm_id"),
        confidence=min(0.95, max(0.5, importance)),
        source_url=f"https://www.openstreetmap.org/{hit.get('osm_type', 'node')}/{hit.get('osm_id', '')}",
    )


async def geocode_tool(place: str) -> ToolResult:
    """Wrapper returning a ToolResult for pipeline integration."""
    hit = await geocode_place(place)
    if hit is None:
        return ToolResult(
            tool="geocode",
            ok=False,
            source_type=SourceType.GEOCODE,
            text=f"No geocode result for: {place}",
            raw={},
            confidence=0.0,
        )
    coords = dms_string(hit.lat, hit.lon)
    return ToolResult(
        tool="geocode",
        ok=True,
        source_type=SourceType.GEOCODE,
        text=f"Location '{place}' → {coords} (lat={hit.lat:.5f}, lon={hit.lon:.5f}) — {hit.display_name}",
        source_url=hit.source_url,
        raw=hit.model_dump(),
        confidence=hit.confidence,
    )
