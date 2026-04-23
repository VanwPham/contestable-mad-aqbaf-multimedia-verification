"""Fact-check database lookup tool.

Backend: Google Fact Check Tools API (free, no-cost tier).
Returns ClaimReview-schema results from Alt News, Snopes, PolitiFact, PIB, etc.

Result stance mapping:
  "True" / "Correct" / "Verified"  → SUPPORT  (confidence boost)
  "False" / "Fake" / "Misleading"  → ATTACK   (used directly in Stage4)
  Other                             → NEUTRAL
"""

import os
from typing import Optional

import httpx
from pydantic import BaseModel

from src.models import SourceType
from src.tools.base import ToolResult

_FACTCHECK_API = "https://factchecktools.googleapis.com/v1alpha1/claims:search"

_SUPPORT_RATINGS = {
    "true", "correct", "verified", "accurate", "mostly true", "mostly correct",
}
_ATTACK_RATINGS = {
    "false", "fake", "misleading", "inaccurate", "incorrect", "fabricated",
    "pants on fire", "mostly false", "partially false", "outdated", "missing context",
}


class FactCheckHit(BaseModel):
    """A single fact-check result."""
    claim_text: str
    claim_rating: str
    reviewer_name: str = ""
    reviewer_url: str = ""
    review_date: Optional[str] = None
    stance_hint: str = "neutral"  # "support" | "attack" | "neutral"


def _infer_stance(rating: str) -> str:
    import re
    rating_lower = rating.lower().strip()
    # Use word-boundary match to avoid "unverified" matching "verified"
    def _matches(rating_str: str, terms: set) -> bool:
        for term in terms:
            pattern = r"\b" + re.escape(term) + r"\b"
            if re.search(pattern, rating_str):
                return True
        return False

    if _matches(rating_lower, _SUPPORT_RATINGS):
        return "support"
    if _matches(rating_lower, _ATTACK_RATINGS):
        return "attack"
    return "neutral"


async def factcheck_search(
    query: str,
    language_code: str = "en",
    max_results: int = 5,
) -> list[FactCheckHit]:
    """
    Search Google Fact Check Tools API for claims matching *query*.

    Returns empty list when the key is missing or on any error.
    """
    api_key = os.getenv("GOOGLE_FACTCHECK_KEY", "")
    if not api_key:
        return []

    params = {
        "key": api_key,
        "query": query,
        "languageCode": language_code,
        "pageSize": max_results,
    }
    try:
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(_FACTCHECK_API, params=params)
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:
        print(f"[factcheck] API error: {exc}")
        return []

    hits: list[FactCheckHit] = []
    for claim in data.get("claims", []):
        text = claim.get("text", "")
        for review in claim.get("claimReview", []):
            rating = review.get("textualRating", "Unknown")
            review_date = review.get("reviewDate")
            publisher = review.get("publisher", {})
            hits.append(FactCheckHit(
                claim_text=text,
                claim_rating=rating,
                reviewer_name=publisher.get("name", ""),
                reviewer_url=publisher.get("site", ""),
                review_date=review_date,
                stance_hint=_infer_stance(rating),
            ))
            if len(hits) >= max_results:
                break
        if len(hits) >= max_results:
            break

    return hits


async def factcheck_search_tool(query: str) -> ToolResult:
    """Wrapper returning a ToolResult — used when integrating with Evidence pipeline."""
    hits = await factcheck_search(query)
    if not hits:
        return ToolResult(
            tool="factcheck",
            ok=False,
            source_type=SourceType.FACT_CHECK,
            text=f"No fact-check results for: {query}",
            raw={},
            confidence=0.0,
        )

    lines = [f"Fact-check results for '{query}':"]
    for h in hits:
        lines.append(
            f"  [{h.reviewer_name}] '{h.claim_text[:80]}' → {h.claim_rating} "
            f"({h.stance_hint})"
            + (f" [{h.review_date[:10]}]" if h.review_date else "")
        )
    text = "\n".join(lines)
    reviewer_url = hits[0].reviewer_url if hits else None

    return ToolResult(
        tool="factcheck",
        ok=True,
        source_type=SourceType.FACT_CHECK,
        text=text,
        source_url=reviewer_url,
        raw={"hits": [h.model_dump() for h in hits]},
        confidence=0.9,
    )
