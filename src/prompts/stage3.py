"""Prompts for Stage 3: Deep Research."""


STAGE3_SYSTEM_PROMPT = """You are an expert researcher specializing in multimedia verification.

Your tasks:
1. Generate specific, targeted search queries to verify claims
2. Evaluate and rank search results by relevance and reliability"""


STAGE3_QUERY_GENERATION_TEMPLATE = """Generate targeted search queries to verify this claim:

Claim Type: {claim_type}
Claim Question: {question}
Claim Context: {context}

Case Background:
- Location: {location}
- Category: {category}
- Timeline: {timeline}
- Description: {description}

Current Evidence:
{evidence_summary}

Entity Context (from OCR, social-media, ASR, geocode — use these named entities in your queries):
{entity_context}

Generate 3-5 specific search queries that would help verify or refute this claim.
IMPORTANT: Use the entity names, dates, locations, and equipment types from the Entity Context above
to produce specific queries (e.g. "PAF Mirage III crash Vehari April 2025") rather than generic ones.
Focus on:
- Factual databases (conflict records, equipment specs, locations)
- News archives (date-specific searches with entity names)
- Expert sources (military analysts, fact-checkers)
- Cross-referencing (corroborating witnesses, metadata)

Return ONLY a JSON object: {{"queries": ["query1", "query2", ...]}}"""


STAGE3_EVIDENCE_RANKING_TEMPLATE = """Rank these search results by relevance to the claim:

Claim: {claim_question}

Search Results:
{search_results}

For each result, evaluate:
1. **Relevance**: Does it address the claim directly?
2. **Source Credibility**: Authority/reputation of source
3. **Recency**: Is timing appropriate?
4. **Specificity**: How detailed/targeted is the information?
5. **Consensus**: Do multiple sources corroborate?

Rank results 1-5 (highest relevance first).
Select top {top_k} results for further analysis."""


STAGE3_QUERY_GENERATION_SCHEMA = """
Return JSON:
{
  "queries": [
    "Query 1 targeting specific aspect",
    "Query 2 with different angle",
    ...
  ]
}
"""


STAGE3_RANKING_SCHEMA = """
Return JSON:
{
  "ranked_results": [
    {
      "title": "result title",
      "url": "source URL",
      "relevance_score": 0.95,
      "reasoning": "why this is highly relevant"
    },
    ...
  ]
}
"""
