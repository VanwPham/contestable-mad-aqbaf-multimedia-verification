"""Social-media post scraper.

Supports X/Twitter, YouTube, Facebook, Instagram, TikTok via multiple backends.
All backends are guarded with try/except to tolerate missing installs.

Backend selection per URL:
  YouTube  → yt-dlp (most reliable, handles metadata + video info)
  X/Twitter → snscrape (no-auth), then yt-dlp fallback
  Instagram → instaloader public-mode
  TikTok   → yt-dlp
  Facebook → yt-dlp + requests fallback
  Other    → yt-dlp generic
"""

import asyncio
import re
from typing import Optional
from urllib.parse import urlparse

import httpx
from pydantic import BaseModel


class PostMetadata(BaseModel):
    """Structured social-media post metadata."""
    platform: str
    handle: str = ""
    display_name: str = ""
    caption: str = ""
    timestamp_utc: Optional[str] = None
    views: Optional[int] = None
    likes: Optional[int] = None
    replies: Optional[int] = None
    reposts: Optional[int] = None
    account_type: str = ""
    verified: bool = False
    video_urls: list[str] = []
    image_urls: list[str] = []
    raw_html: str = ""


def _detect_platform(url: str) -> str:
    host = urlparse(url).netloc.lower().replace("www.", "")
    if "twitter.com" in host or "x.com" in host:
        return "twitter"
    if "youtube.com" in host or "youtu.be" in host:
        return "youtube"
    if "instagram.com" in host:
        return "instagram"
    if "tiktok.com" in host:
        return "tiktok"
    if "facebook.com" in host or "fb.com" in host:
        return "facebook"
    return "generic"


# --------------------------------------------------------------------------- #
# yt-dlp backend (handles YouTube, TikTok, Twitter fallback, Facebook)
# --------------------------------------------------------------------------- #

async def _fetch_ytdlp(url: str, platform: str) -> Optional[PostMetadata]:
    try:
        import yt_dlp  # type: ignore
    except ImportError:
        return None

    def _run() -> Optional[dict]:
        opts = {
            "quiet": True,
            "no_warnings": True,
            "skip_download": True,
            "noplaylist": True,
        }
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                return ydl.extract_info(url, download=False)
        except Exception:
            return None

    info = await asyncio.get_event_loop().run_in_executor(None, _run)
    if not info:
        return None

    upload_date = info.get("upload_date")  # YYYYMMDD
    timestamp_utc = None
    if upload_date and len(upload_date) == 8:
        timestamp_utc = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}T00:00:00Z"
    elif info.get("timestamp"):
        from datetime import datetime, timezone
        timestamp_utc = datetime.fromtimestamp(info["timestamp"], tz=timezone.utc).isoformat()

    return PostMetadata(
        platform=platform,
        handle=info.get("uploader_id", "") or info.get("channel_id", ""),
        display_name=info.get("uploader", "") or info.get("channel", ""),
        caption=(info.get("description", "") or "")[:500],
        timestamp_utc=timestamp_utc,
        views=info.get("view_count"),
        likes=info.get("like_count"),
        replies=info.get("comment_count"),
        video_urls=[info.get("url", "")] if info.get("url") else [],
        account_type="channel" if platform == "youtube" else "account",
    )


# --------------------------------------------------------------------------- #
# snscrape backend (Twitter/X, no auth)
# --------------------------------------------------------------------------- #

async def _fetch_snscrape_twitter(url: str) -> Optional[PostMetadata]:
    try:
        import snscrape.modules.twitter as sntwitter  # type: ignore
    except ImportError:
        return None

    # Extract tweet ID from URL
    m = re.search(r"/status/(\d+)", url)
    if not m:
        return None
    tweet_id = int(m.group(1))

    def _run() -> Optional[PostMetadata]:
        try:
            tweet = sntwitter.TwitterTweetScraper(tweet_id).get_items()
            t = next(iter(tweet), None)
            if t is None:
                return None
            ts = t.date.isoformat() if t.date else None
            return PostMetadata(
                platform="twitter",
                handle=t.user.username if t.user else "",
                display_name=t.user.displayname if t.user else "",
                caption=t.rawContent or t.content or "",
                timestamp_utc=ts,
                views=getattr(t, "viewCount", None),
                likes=getattr(t, "likeCount", None),
                replies=getattr(t, "replyCount", None),
                reposts=getattr(t, "retweetCount", None),
                verified=bool(getattr(t.user, "verified", False)) if t.user else False,
            )
        except Exception:
            return None

    return await asyncio.get_event_loop().run_in_executor(None, _run)


# --------------------------------------------------------------------------- #
# instaloader backend (Instagram public mode)
# --------------------------------------------------------------------------- #

async def _fetch_instaloader(url: str) -> Optional[PostMetadata]:
    try:
        import instaloader  # type: ignore
    except ImportError:
        return None

    # Extract shortcode from URL
    m = re.search(r"/p/([A-Za-z0-9_-]+)", url)
    if not m:
        return None
    shortcode = m.group(1)

    def _run() -> Optional[PostMetadata]:
        try:
            loader = instaloader.Instaloader()
            post = instaloader.Post.from_shortcode(loader.context, shortcode)
            ts = post.date_utc.isoformat() if post.date_utc else None
            return PostMetadata(
                platform="instagram",
                handle=post.owner_username,
                display_name=post.owner_profile.full_name if post.owner_profile else "",
                caption=(post.caption or "")[:500],
                timestamp_utc=ts,
                views=post.video_view_count if post.is_video else None,
                likes=post.likes,
            )
        except Exception:
            return None

    return await asyncio.get_event_loop().run_in_executor(None, _run)


# --------------------------------------------------------------------------- #
# Public interface
# --------------------------------------------------------------------------- #

async def fetch_post(url: str) -> Optional[PostMetadata]:
    """
    Fetch social-media post metadata from *url*.

    Tries platform-specific backends first, then yt-dlp as universal fallback.
    Returns None on complete failure (never raises).
    """
    if not url:
        return None

    platform = _detect_platform(url)

    # Platform-specific first attempts
    try:
        if platform == "twitter":
            result = await _fetch_snscrape_twitter(url)
            if result:
                return result
            # fallback to yt-dlp
            return await _fetch_ytdlp(url, platform)

        if platform == "instagram":
            result = await _fetch_instaloader(url)
            if result:
                return result

        # YouTube, TikTok, Facebook, generic → yt-dlp
        return await _fetch_ytdlp(url, platform)

    except Exception as exc:
        print(f"[social] fetch_post error for {url}: {exc}")
        return None
