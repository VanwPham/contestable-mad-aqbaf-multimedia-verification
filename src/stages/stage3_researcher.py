"""Stage 3: Deep Research per Claim."""

import asyncio

from src.config import PipelineConfig
from src.llm import call_model
from src.models import (
    CaseInput,
    Claim,
    ClaimEvidence,
    ClaimSet,
    Evidence,
    EvidencePool,
    ResearchResult,
    SourceType,
)
from src.parsing import parse_json_value
from src.prompts.stage3 import (
    STAGE3_EVIDENCE_RANKING_TEMPLATE,
    STAGE3_QUERY_GENERATION_TEMPLATE,
    STAGE3_SYSTEM_PROMPT,
)
from src.tools import deduplicate_results, execute_search


async def run_stage3(
    claim_set: ClaimSet,
    evidence_pool: EvidencePool,
    case_input: CaseInput,
    config: PipelineConfig,
) -> ResearchResult:
    """
    Stage 3: Deep research for each claim.

    For each claim:
    1. Generate targeted search queries
    2. Execute searches
    3. Rank results by relevance
    4. Select top-k evidence

    All claims researched concurrently.

    Args:
        claim_set: Claims to research
        evidence_pool: Initial evidence pool
        case_input: Original case input
        config: Pipeline configuration

    Returns:
        ResearchResult: Evidence per claim
    """
    research_tasks = [
        _research_claim(claim, evidence_pool, case_input, config)
        for claim in claim_set.claims
    ]

    claim_evidences = await asyncio.gather(*research_tasks)

    return ResearchResult(
        case_id=case_input.case_id,
        claim_evidences=claim_evidences,
    )


async def _research_claim(
    claim: Claim,
    evidence_pool: EvidencePool,
    case_input: CaseInput,
    config: PipelineConfig,
) -> ClaimEvidence:
    """
    Research a single claim: generate queries, search, rank.
    """
    print(f"      [{claim.claim_type.value}] generating queries...")
    search_queries = await _generate_search_queries(
        claim,
        evidence_pool,
        case_input,
        config,
    )

    print(f"      [{claim.claim_type.value}] searching ({len(search_queries)} queries)...")

    # Web search + factcheck in parallel
    factcheck_query = f"{claim.question} {case_input.metadata.title}"
    search_coro = execute_search(
        api=config.search_api,
        queries=search_queries,
        max_results=config.top_k,
    )
    factcheck_coro = _factcheck_for_claim(factcheck_query, config)
    search_results, factcheck_evidences = await asyncio.gather(search_coro, factcheck_coro)

    # Deduplicate results
    search_results = deduplicate_results(search_results)

    # Convert search results to Evidence objects
    search_evidences = [
        Evidence(
            id=f"search_{i}",
            text=result.content,
            source_type=SourceType.WEB_SEARCH,
            source_url=result.url,
            raw_data={
                "title": result.title,
                "score": result.score,
                "search_api": config.search_api,
            },
            confidence=min(0.9, 0.5 + result.score * 0.4),
        )
        for i, result in enumerate(search_results)
    ]
    search_evidences.extend(factcheck_evidences)

    # Rank and select evidence
    selected_evidences = await _select_relevant_evidence(
        claim,
        search_evidences + evidence_pool.evidences,
        case_input,
        config,
        top_k=config.top_k,
    )

    print(f"      [{claim.claim_type.value}] done — {len(selected_evidences)} evidence selected")
    return ClaimEvidence(
        claim=claim,
        evidences=selected_evidences,
    )


async def _generate_search_queries(
    claim: Claim,
    evidence_pool: EvidencePool,
    case_input: CaseInput,
    config: PipelineConfig,
) -> list[str]:
    """
    Use LLM to generate entity-aware search queries for a claim.

    Passes structured entity extractions (OCR text, social-media captions,
    geocode results, ASR transcript) from Stage1 evidence so the LLM can
    produce specific queries like "PAF Mirage crash Vehari April 2025".
    """
    evidence_summary = _summarize_evidence_for_claim(evidence_pool, claim)
    entity_context = _extract_entity_context(evidence_pool)
    timeline = case_input.metadata.extra.get("date", "unknown")

    from src.prompts.stage3 import STAGE3_QUERY_GENERATION_TEMPLATE
    prompt = STAGE3_QUERY_GENERATION_TEMPLATE.format(
        claim_type=claim.claim_type.value,
        question=claim.question,
        context=claim.context,
        location=case_input.metadata.location,
        category=case_input.metadata.category,
        timeline=timeline,
        description=case_input.metadata.description,
        evidence_summary=evidence_summary,
        entity_context=entity_context,
    )

    response = await _call_researcher_model(
        prompt,
        config.researcher_model,
        STAGE3_SYSTEM_PROMPT,
    )
    return _parse_queries(response)


def _extract_entity_context(evidence_pool: EvidencePool) -> str:
    """
    Build a structured summary of named entities extracted by Phase-2 tools.

    Picks up OCR text, social-media captions, ASR transcripts, and geocode
    results — the high-specificity signals that generic metadata searches miss.
    """
    from src.models import SourceType as ST
    lines: list[str] = []

    priority_types = {ST.OCR, ST.SOCIAL_MEDIA, ST.ASR, ST.GEOCODE, ST.FACT_CHECK}
    for evidence in evidence_pool.evidences:
        if evidence.source_type in priority_types:
            label = evidence.source_type.value.upper()
            snippet = evidence.text[:200].replace("\n", " ")
            lines.append(f"[{label}] {snippet}")

    # Also pull the first FRAME evidence as baseline visual context
    for evidence in evidence_pool.evidences:
        if evidence.source_type == ST.FRAME:
            snippet = evidence.text[:150].replace("\n", " ")
            lines.append(f"[FRAME] {snippet}")
            break

    return "\n".join(lines) if lines else "No additional entity context available."


async def _select_relevant_evidence(
    claim: Claim,
    all_evidences: list[Evidence],
    case_input: CaseInput,
    config: PipelineConfig,
    top_k: int = 5,
) -> list[Evidence]:
    """
    Rank evidence by relevance to claim, select top-k.
    """
    if not all_evidences:
        return []

    if len(all_evidences) <= top_k:
        return all_evidences

    # Format evidence items for ranking
    evidence_text = "\n".join([
        f"{i}. [{e.source_type.value}] {e.text[:150]}..."
        for i, e in enumerate(all_evidences[:20])  # Limit to first 20 for LLM
    ])

    prompt = STAGE3_EVIDENCE_RANKING_TEMPLATE.format(
        claim_question=claim.question,
        search_results=evidence_text,
        top_k=top_k,
    )

    # Call LLM to rank
    response = await _call_researcher_model(
        prompt,
        config.researcher_model,
        STAGE3_SYSTEM_PROMPT,
    )

    # Parse ranking
    ranked_indices = _parse_ranking(response, len(all_evidences))

    # Select top-k
    selected = [all_evidences[i] for i in ranked_indices[:top_k] if i < len(all_evidences)]

    return selected


async def _call_researcher_model(
    prompt: str,
    model_config,
    system_prompt: str,
) -> str:
    """Call researcher model."""
    return await call_model(prompt, model_config, system_prompt)


def _parse_queries(response: str) -> list[str]:
    """
    Parse search queries from LLM response.

    Expects JSON with "queries" field, or numbered list.
    """
    queries = []

    # Try JSON first
    try:
        data = parse_json_value(response)
        queries = data.get("queries", [])

        if isinstance(queries, list) and all(isinstance(q, str) for q in queries):
            return queries[:5]  # Max 5 queries

    except (ValueError, KeyError, AttributeError):
        pass

    # Fallback: extract numbered items
    lines = response.split("\n")
    for line in lines:
        line = line.strip()
        # Look for patterns like "1. Query text" or "- Query text"
        if line and (line[0].isdigit() or line.startswith("-")):
            # Extract query (after number/dash and optional punctuation)
            query = line.lstrip("0123456789.- ").strip()
            if query and len(query) > 5:
                queries.append(query)

    return queries[:5]


def _parse_ranking(response: str, total_items: int) -> list[int]:
    """
    Parse evidence ranking from LLM response.

    Returns list of indices in order of relevance.
    """
    ranked_indices = []

    # Try JSON first
    try:
        data = parse_json_value(response)

        # Look for "ranked_results" with score/index info
        if isinstance(data, dict) and "ranked_results" in data:
            for i, result in enumerate(data["ranked_results"]):
                if isinstance(result, dict):
                    # Try to extract original index
                    idx = result.get("original_index", result.get("index", i))
                    if isinstance(idx, int) and idx < total_items:
                        ranked_indices.append(idx)
        elif isinstance(data, list):
            # Direct list of indices
            for item in data:
                if isinstance(item, int) and item < total_items:
                    ranked_indices.append(item)

        if ranked_indices:
            return ranked_indices

    except (ValueError, KeyError):
        pass

    # Fallback: extract numbers from text
    import re
    numbers = re.findall(r"\b([0-9]+)\b", response)
    for num_str in numbers:
        idx = int(num_str) - 1  # Convert to 0-indexed
        if 0 <= idx < total_items and idx not in ranked_indices:
            ranked_indices.append(idx)

    # If still empty, return natural order
    if not ranked_indices:
        ranked_indices = list(range(min(5, total_items)))

    return ranked_indices


async def _factcheck_for_claim(query: str, config: PipelineConfig) -> list[Evidence]:
    """Run factcheck lookup; returns 0 or more Evidence items (never raises)."""
    if not config.tools.factcheck.enabled:
        return []
    try:
        from src.tools.factcheck import factcheck_search
        hits = await factcheck_search(query)
        evidences = []
        for i, hit in enumerate(hits):
            text = (
                f"[FACT-CHECK] {hit.reviewer_name}: '{hit.claim_text[:120]}' "
                f"→ rated '{hit.claim_rating}' (stance: {hit.stance_hint})"
            )
            evidences.append(Evidence(
                id=f"factcheck_{i}",
                text=text,
                source_type=SourceType.FACT_CHECK,
                source_url=hit.reviewer_url or None,
                raw_data=hit.model_dump(),
                confidence=0.9,
            ))
        return evidences
    except Exception as exc:
        print(f"      [factcheck] error: {exc}")
        return []


def _summarize_evidence_for_claim(
    evidence_pool: EvidencePool,
    claim: Claim,
) -> str:
    """Summarize existing evidence items for the query-generation prompt."""
    if not evidence_pool.evidences:
        return "No existing evidence."

    summary_parts = []
    for i, evidence in enumerate(evidence_pool.evidences[:8]):
        # More characters for high-value source types
        limit = 200 if evidence.source_type.value in {"social_media", "asr", "ocr", "fact_check"} else 120
        summary_parts.append(
            f"{i+1}. [{evidence.source_type.value}] {evidence.text[:limit]}"
        )

    return "\n".join(summary_parts)
