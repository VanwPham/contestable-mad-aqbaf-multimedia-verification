"""Web search tool with multiple API support."""

import asyncio
import os
from typing import Optional

import httpx
from pydantic import BaseModel


class SearchResult(BaseModel):
    """Standardized search result."""
    title: str
    url: str
    content: str
    score: float = 0.0
    raw_content: str = ""


async def execute_search(
    api: str,
    queries: list[str],
    max_results: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """
    Execute search queries using specified API.

    Args:
        api: Search API ("tavily", "exa", "duckduckgo", "perplexity", "linkup", "google")
        queries: List of search queries
        max_results: Max results per query
        **kwargs: Additional API-specific arguments

    Returns:
        List of SearchResult objects
    """
    if api == "tavily":
        return await tavily_search(queries, max_results=max_results, **kwargs)
    elif api == "exa":
        return await exa_search(queries, max_results=max_results, **kwargs)
    elif api == "duckduckgo":
        return await duckduckgo_search(queries, max_results=max_results, **kwargs)
    elif api == "perplexity":
        return await perplexity_search(queries, max_results=max_results, **kwargs)
    elif api == "linkup":
        return await linkup_search(queries, max_results=max_results, **kwargs)
    elif api == "google":
        return await google_search(queries, max_results=max_results, **kwargs)
    else:
        raise ValueError(f"Unknown search API: {api}")


async def tavily_search(
    queries: list[str],
    max_results: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """Search using Tavily API."""
    try:
        from tavily import AsyncTavily
    except ImportError:
        raise ImportError("tavily-python package required")

    api_key = kwargs.get("api_key") or os.getenv("TAVILY_API_KEY")
    if not api_key:
        raise ValueError("TAVILY_API_KEY not set")

    client = AsyncTavily(api_key=api_key)
    results = []

    for query in queries:
        try:
            response = await client.search(query, max_results=max_results)
            for item in response.get("results", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("content", ""),
                    score=item.get("score", 0.0),
                ))
        except Exception as e:
            print(f"Tavily search error for '{query}': {e}")

    return results


async def exa_search(
    queries: list[str],
    max_results: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """Search using Exa API."""
    try:
        import exa_py
    except ImportError:
        raise ImportError("exa-py package required")

    api_key = kwargs.get("api_key") or os.getenv("EXA_API_KEY")
    if not api_key:
        raise ValueError("EXA_API_KEY not set")

    client = exa_py.Exa(api_key=api_key)
    results = []

    for query in queries:
        try:
            response = client.search_and_contents(query, num_results=max_results)
            for item in response.results:
                results.append(SearchResult(
                    title=item.title or "",
                    url=item.url or "",
                    content=item.text or "",
                    raw_content=item.text or "",
                ))
        except Exception as e:
            print(f"Exa search error for '{query}': {e}")

    return results


async def duckduckgo_search(
    queries: list[str],
    max_results: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """Search using DuckDuckGo (supports both ddgs and duckduckgo_search packages)."""
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            raise ImportError("Run: pip install ddgs")

    results = []

    def _ddg_search(query: str):
        return list(DDGS().text(query, max_results=max_results))

    for query in queries:
        if not query or not query.strip():
            continue
        try:
            items = await asyncio.to_thread(_ddg_search, query)
            for item in (items or []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("href", ""),
                    content=item.get("body", ""),
                ))
        except Exception as e:
            print(f"DuckDuckGo search error for '{query}': {e}")

    return results


async def perplexity_search(
    queries: list[str],
    max_results: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """Search using Perplexity API."""
    api_key = kwargs.get("api_key") or os.getenv("PERPLEXITY_API_KEY")
    if not api_key:
        raise ValueError("PERPLEXITY_API_KEY not set")

    results = []
    async with httpx.AsyncClient() as client:
        for query in queries:
            try:
                response = await client.post(
                    "https://api.perplexity.ai/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json={
                        "model": "pplx-7b-online",
                        "messages": [{"role": "user", "content": query}],
                    },
                    timeout=30,
                )
                response.raise_for_status()
                data = response.json()
                content = data.get("choices", [{}])[0].get("message", {}).get("content", "")
                if content:
                    results.append(SearchResult(
                        title=query,
                        url="perplexity.ai",
                        content=content,
                    ))
            except Exception as e:
                print(f"Perplexity search error for '{query}': {e}")

    return results


async def linkup_search(
    queries: list[str],
    max_results: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """Search using Linkup API."""
    try:
        from linkup import Linkup
    except ImportError:
        raise ImportError("linkup-sdk package required")

    api_key = kwargs.get("api_key") or os.getenv("LINKUP_API_KEY")
    if not api_key:
        raise ValueError("LINKUP_API_KEY not set")

    client = Linkup(api_key=api_key)
    results = []

    for query in queries:
        try:
            response = client.search(query, depth="standard", output_format="json")
            for item in response.get("results", []):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    url=item.get("url", ""),
                    content=item.get("snippet", ""),
                ))
        except Exception as e:
            print(f"Linkup search error for '{query}': {e}")

    return results


async def google_search(
    queries: list[str],
    max_results: int = 5,
    **kwargs,
) -> list[SearchResult]:
    """Search using Google Custom Search API."""
    api_key = kwargs.get("api_key") or os.getenv("GOOGLE_API_KEY")
    search_engine_id = kwargs.get("search_engine_id") or os.getenv("GOOGLE_SEARCH_ENGINE_ID")

    if not api_key or not search_engine_id:
        raise ValueError("GOOGLE_API_KEY and GOOGLE_SEARCH_ENGINE_ID required")

    results = []
    async with httpx.AsyncClient() as client:
        for query in queries:
            try:
                response = await client.get(
                    "https://www.googleapis.com/customsearch/v1",
                    params={
                        "q": query,
                        "key": api_key,
                        "cx": search_engine_id,
                        "num": max_results,
                    },
                    timeout=30,
                )
                response.raise_for_status()
                data = response.json()
                for item in data.get("items", []):
                    results.append(SearchResult(
                        title=item.get("title", ""),
                        url=item.get("link", ""),
                        content=item.get("snippet", ""),
                    ))
            except Exception as e:
                print(f"Google search error for '{query}': {e}")

    return results


def deduplicate_results(results: list[SearchResult]) -> list[SearchResult]:
    """Remove duplicate results by URL."""
    seen_urls = set()
    deduplicated = []

    for result in results:
        if result.url not in seen_urls:
            seen_urls.add(result.url)
            deduplicated.append(result)

    return deduplicated
