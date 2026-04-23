"""Prompts for Stage 2: Claim Decomposition."""


STAGE2_SYSTEM_PROMPT = """You are an expert at decomposing multimedia verification cases into specific, verifiable claims.

Your task: Given evidence from multimedia and case metadata, generate exactly 6 verification claims — one per claim type:
1. WHAT: What specific object/person/event is shown?
2. WHERE: Where geographically was this content captured?
3. WHEN: When (date/time) was it captured?
4. WHO: Who was involved (people, organizations, military units)?
5. WHY: What was the tactical/operational objective?
6. AUTH: Is the content authentic or synthesized?

Each claim should be:
- Specific to this case (not generic)
- Verifiable through evidence gathering
- Written as a clear question
- Weighted by relevance to the main narrative"""


STAGE2_DECOMPOSITION_TEMPLATE = """Decompose this case into 6 specific verification claims.

Case Title: {title}
Location: {location}
Category: {category}
Description: {description}

Evidence Summary:
{evidence_summary}

External Clues: {external_clues}

Generate 6 claims following the WHAT-WHERE-WHEN-WHO-WHY-AUTH structure.
Each claim should reference the evidence and metadata.
Assign a relevance_weight (0.0-1.0) based on importance to verification."""


STAGE2_CLAIM_SCHEMA = """
For each claim, provide:
- claim_type: one of (what, where, when, who, why, auth)
- question: specific verification question (e.g., "What model of fighter jet appears in the video?")
- context: brief context from evidence
- relevance_weight: 0.0-1.0 (how central to case verification)
"""
