"""Stage 2: Claim Decomposition and Planning."""

import json

from src.config import PipelineConfig
from src.llm import call_model
from src.models import CaseInput, Claim, ClaimSet, ClaimType, EvidencePool
from src.parsing import parse_json_value
from src.prompts.stage2 import (
    STAGE2_DECOMPOSITION_TEMPLATE,
    STAGE2_SYSTEM_PROMPT,
)


async def run_stage2(
    evidence_pool: EvidencePool,
    case_input: CaseInput,
    config: PipelineConfig,
) -> ClaimSet:
    """
    Stage 2: Decompose case into 6 verification claims.

    Each claim is a specific, verifiable question about one aspect:
    - WHAT: What specific object/person/event?
    - WHERE: Where geographically?
    - WHEN: When (date/time)?
    - WHO: Who was involved?
    - WHY: What was the objective?
    - AUTH: Is it authentic?

    Args:
        evidence_pool: Evidence from Stage 1
        case_input: Original case input
        config: Pipeline configuration

    Returns:
        ClaimSet: Exactly 6 claims, one per ClaimType
    """
    evidence_summary = _summarize_evidence(evidence_pool)

    print(f"      Calling planner LLM ({config.planner_model.model})...")
    claims = await _generate_claims(
        evidence_summary,
        case_input,
        evidence_pool,
        config,
    )

    claim_set = _ensure_claim_set(claims, case_input)
    for c in claim_set.claims:
        print(f"        [{c.claim_type.value}] {c.question[:70]}")
    return claim_set


async def _generate_claims(
    evidence_summary: str,
    case_input: CaseInput,
    evidence_pool: EvidencePool,
    config: PipelineConfig,
) -> list[Claim]:
    """
    Use LLM to generate claims from evidence summary.
    """
    # Format external clues
    external_clues = ", ".join(case_input.external_clues) if case_input.external_clues else "None"

    # Create prompt
    prompt = STAGE2_DECOMPOSITION_TEMPLATE.format(
        title=case_input.metadata.title,
        location=case_input.metadata.location,
        category=case_input.metadata.category,
        description=case_input.metadata.description,
        evidence_summary=evidence_summary,
        external_clues=external_clues,
    )

    # Call LLM
    response = await _call_planner_model(
        prompt,
        config.planner_model,
        STAGE2_SYSTEM_PROMPT,
    )

    # Parse response into claims
    claims = _parse_claims_response(response, evidence_summary)

    return claims


async def _call_planner_model(
    prompt: str,
    model_config,
    system_prompt: str,
) -> str:
    """Call planner model with structured output."""
    return await call_model(prompt, model_config, system_prompt)


def _parse_claims_response(response: str, evidence_summary: str) -> list[Claim]:
    """
    Parse LLM response into Claim objects.

    Tries to extract JSON first, then falls back to parsing text.
    """
    claims = []

    # Try JSON parsing first
    try:
        data = parse_json_value(response)

        # Handle both direct list and {"claims": [...]} format
        claims_list = data if isinstance(data, list) else data.get("claims", [])

        for claim_data in claims_list:
            claim = Claim(
                claim_type=ClaimType(claim_data.get("claim_type", "what")),
                question=claim_data.get("question", ""),
                context=claim_data.get("context", ""),
                relevance_weight=float(claim_data.get("relevance_weight", 1.0)),
            )
            if claim.question:  # Only add if has question
                claims.append(claim)

    except (json.JSONDecodeError, ValueError, KeyError) as e:
        print(f"Failed to parse JSON claims: {e}, falling back to text parsing")
        claims = _parse_claims_from_text(response)

    return claims


def _parse_claims_from_text(response: str) -> list[Claim]:
    """
    Fallback: Parse claims from plain text response.

    Looks for claim_type labels and question text.
    """
    claims = []
    lines = response.split("\n")

    current_claim_type = None
    current_question = ""
    current_context = ""

    for line in lines:
        line = line.strip()

        # Check for claim type markers
        for ct in ClaimType:
            if ct.value.lower() in line.lower() and ":" in line:
                # Start new claim if we have a previous one
                if current_question:
                    claim = Claim(
                        claim_type=current_claim_type,
                        question=current_question,
                        context=current_context,
                        relevance_weight=1.0,
                    )
                    claims.append(claim)

                current_claim_type = ct
                # Extract question from line (after ":")
                current_question = line.split(":", 1)[-1].strip()
                current_context = ""
                break

    # Add last claim
    if current_question and current_claim_type:
        claim = Claim(
            claim_type=current_claim_type,
            question=current_question,
            context=current_context,
            relevance_weight=1.0,
        )
        claims.append(claim)

    return claims


def _ensure_claim_set(claims: list[Claim], case_input: CaseInput) -> ClaimSet:
    """
    Ensure we have exactly 6 claims, one per ClaimType.

    If missing claims, generate placeholder claims.
    """
    # Create dict of claims by type
    claims_by_type = {claim.claim_type: claim for claim in claims}

    # Generate missing claims
    final_claims = []
    for claim_type in ClaimType:
        if claim_type in claims_by_type:
            final_claims.append(claims_by_type[claim_type])
        else:
            # Generate placeholder claim
            placeholder = _generate_placeholder_claim(claim_type, case_input)
            final_claims.append(placeholder)

    return ClaimSet(
        case_id=case_input.case_id,
        claims=final_claims,
    )


def _generate_placeholder_claim(claim_type: ClaimType, case_input: CaseInput) -> Claim:
    """Generate placeholder claim if LLM didn't generate one."""
    templates = {
        ClaimType.WHAT: f"What specific object or event is depicted in the {case_input.metadata.category.lower()} content?",
        ClaimType.WHERE: f"Where geographically was the {case_input.metadata.category.lower()} content captured?",
        ClaimType.WHEN: f"When (date and time) was the {case_input.metadata.category.lower()} content captured?",
        ClaimType.WHO: f"Who was involved in or responsible for the {case_input.metadata.category.lower()} event?",
        ClaimType.WHY: f"What was the tactical or strategic objective of the {case_input.metadata.category.lower()} event?",
        ClaimType.AUTH: "Is the multimedia content authentic or has it been synthesized, deepfaked, or significantly altered?",
    }

    question = templates.get(claim_type, f"Verify claim about {claim_type.value}")

    return Claim(
        claim_type=claim_type,
        question=question,
        context=case_input.metadata.description,
        relevance_weight=0.8 if claim_type == ClaimType.AUTH else 1.0,
    )


def _summarize_evidence(evidence_pool: EvidencePool) -> str:
    """Create a text summary of the evidence pool."""
    if not evidence_pool.evidences:
        return "No evidence extracted."

    summary_parts = []

    for i, evidence in enumerate(evidence_pool.evidences[:10]):  # Limit to first 10
        summary_parts.append(f"{i+1}. [{evidence.source_type.value}] {evidence.text[:200]}")

    if len(evidence_pool.evidences) > 10:
        summary_parts.append(f"... and {len(evidence_pool.evidences) - 10} more evidence items")

    return "\n".join(summary_parts)
