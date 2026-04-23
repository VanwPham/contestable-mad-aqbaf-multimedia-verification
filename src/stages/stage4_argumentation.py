"""Stage 4: Evidence to Argument Generation.

Multi-model debater system: 3 different LLMs independently generate argument cards
from per-claim evidence, results are merged and deduplicated.
"""

import asyncio
import hashlib

from src.config import ModelConfig, PipelineConfig
from src.llm import call_model
from src.models import (
    ArgumentCard,
    ArgumentResult,
    ClaimArguments,
    ClaimEvidence,
    ClaimType,
    Provenance,
    ResearchResult,
    Stance,
)
from src.parsing import extract_json_objects, parse_json_array as _parse_shared_json_array
from src.prompts.stage4 import (
    STAGE4_DEBATER_TEMPLATE,
    STAGE4_EVIDENCE_ITEM_TEMPLATE,
    STAGE4_SYSTEM_PROMPT,
)

# ============================================================================
# LLM dispatcher (mirrors Person A's pattern exactly)
# ============================================================================

async def _call_model(
    prompt: str,
    model_config: ModelConfig,
    system: str = "",
) -> str:
    """Dispatch LLM call to the correct provider."""
    return await call_model(prompt, model_config, system)


# ============================================================================
# JSON parsing helpers
# ============================================================================

def _parse_json_array(response: str) -> list[dict]:
    """
    Parse a JSON array of argument cards from an LLM response.

    Three strategies in order:
    1. Shared JSON-array parser (handles fences, wrapper keys, trailing commas).
    2. Single-object response → wrap as one-element list.
    3. Balanced-brace scan → extract every valid {...} object from the text.
    """
    # Strategy 1: standard path
    try:
        result = _parse_shared_json_array(
            response,
            wrapper_keys=("arguments", "argument_cards", "cards", "results"),
        )
        items = [item for item in result if isinstance(item, dict)]
        if items:
            return items
    except ValueError:
        pass

    # Strategy 2: LLM returned a single object instead of an array
    try:
        from src.parsing import parse_json_object
        obj = parse_json_object(response)
        if isinstance(obj, dict) and obj.get("text"):
            return [obj]
    except Exception:
        pass

    # Strategy 3: brute-force extract all {...} blocks from the text
    objects = [o for o in extract_json_objects(response) if o.get("text")]
    return objects


# ============================================================================
# Argument card parsing
# ============================================================================

def _parse_argument_cards(
    response: str,
    claim_evidence: ClaimEvidence,
    model_name: str,
) -> list[ArgumentCard]:
    """Parse raw LLM JSON response into ArgumentCard objects."""
    cards_data = _parse_json_array(response)
    if not cards_data:
        print(f"  [Stage4] {model_name}: failed to parse argument cards from response")
        return []

    cards: list[ArgumentCard] = []
    for item in cards_data:
        if not isinstance(item, dict):
            continue

        text = item.get("text", "").strip()
        if not text:
            continue

        # Validate stance
        stance_str = item.get("stance", "neutral").lower()
        try:
            stance = Stance(stance_str)
        except ValueError:
            stance = Stance.NEUTRAL

        # Quality scores: clamp to [0, 1]
        def _clamp(v: object, default: float = 0.5) -> float:
            try:
                return max(0.0, min(1.0, float(v)))
            except (TypeError, ValueError):
                return default

        q_src  = _clamp(item.get("q_src",  0.5))
        q_corr = _clamp(item.get("q_corr", 0.5))
        q_mod  = _clamp(item.get("q_mod",  0.5))
        q_rel  = _clamp(item.get("q_rel",  0.5))

        provenance = Provenance(
            source_url=item.get("source_url"),
            tool_used=item.get("tool_used", "web_search"),
        )

        # Placeholder ID — will be reassigned by _assign_ids
        card = ArgumentCard(
            id="tmp",
            text=text,
            stance=stance,
            provenance=provenance,
            rationale=item.get("rationale", ""),
            q_src=q_src,
            q_corr=q_corr,
            q_mod=q_mod,
            q_rel=q_rel,
            intrinsic_strength=0.5,  # computed later
        )
        cards.append(card)

    print(f"  [Stage4] {model_name}: parsed {len(cards)} argument card(s)")
    return cards


# ============================================================================
# Single debater call
# ============================================================================

async def _single_debater(
    claim_evidence: ClaimEvidence,
    model_config: ModelConfig,
    lambda_weights: list[float],
) -> list[ArgumentCard]:
    """
    Call a single debater model to generate argument cards for one claim.
    """
    claim = claim_evidence.claim
    evidence_items = claim_evidence.evidences

    # Format evidence items
    evidence_text = "\n\n".join(
        STAGE4_EVIDENCE_ITEM_TEMPLATE.format(
            index=i + 1,
            source_type=e.source_type.value,
            text=e.text[:400],
            source_url=e.source_url or "N/A",
            confidence=e.confidence,
        )
        for i, e in enumerate(evidence_items)
    ) or "(No evidence items provided)"

    prompt = STAGE4_DEBATER_TEMPLATE.format(
        claim_type=claim.claim_type.value.upper(),
        claim_question=claim.question,
        claim_context=claim.context,
        evidence_items=evidence_text,
    )

    model_name = f"{model_config.provider}/{model_config.model}"
    try:
        response = await _call_model(prompt, model_config, STAGE4_SYSTEM_PROMPT)
        cards = _parse_argument_cards(response, claim_evidence, model_name)

        # Compute intrinsic strengths
        for card in cards:
            card.intrinsic_strength = card.compute_strength(lambda_weights)

        return cards
    except Exception as e:
        print(f"  [Stage4] {model_name} failed: {e}")
        return []


# ============================================================================
# Deduplication (content-hash based)
# ============================================================================

def _deduplicate_arguments(all_args: list[ArgumentCard]) -> list[ArgumentCard]:
    """
    Remove near-duplicate arguments by hashing normalised text.

    Two arguments are considered duplicates if their first 120 characters
    (lowercased, stripped) hash to the same value.
    """
    seen: set[str] = set()
    unique: list[ArgumentCard] = []
    for arg in all_args:
        key = hashlib.md5(arg.text.lower().strip()[:120].encode()).hexdigest()
        if key not in seen:
            seen.add(key)
            unique.append(arg)
    return unique


# ============================================================================
# ID assignment
# ============================================================================

def _assign_ids(arguments: list[ArgumentCard], claim_type: ClaimType) -> list[ArgumentCard]:
    """Assign IDs in the format '{claim_type}_a{n}' (1-indexed)."""
    for i, arg in enumerate(arguments, start=1):
        arg.id = f"{claim_type.value}_a{i}"
    return arguments


# ============================================================================
# Per-claim argument generation (all debaters concurrently)
# ============================================================================

async def _generate_arguments_for_claim(
    claim_evidence: ClaimEvidence,
    config: PipelineConfig,
) -> ClaimArguments:
    """
    Run all debater models concurrently for one claim, merge, deduplicate.
    """
    claim = claim_evidence.claim
    print(f"\n[Stage4] Claim: {claim.claim_type.value} — {claim.question[:60]}...")
    print(f"  Evidence items: {len(claim_evidence.evidences)}")
    print(f"  Debater models: {len(config.debater_models)}")

    # Run all debaters concurrently
    debater_tasks = [
        _single_debater(claim_evidence, model_config, config.lambda_weights)
        for model_config in config.debater_models
    ]
    results = await asyncio.gather(*debater_tasks, return_exceptions=True)

    # Collect valid results
    all_args: list[ArgumentCard] = []
    for i, result in enumerate(results):
        if isinstance(result, Exception):
            print(f"  [Stage4] Debater {i} raised exception: {result}")
        elif isinstance(result, list):
            all_args.extend(result)

    print(f"  Total before deduplication: {len(all_args)}")

    # Deduplicate
    unique_args = _deduplicate_arguments(all_args)
    print(f"  After deduplication: {len(unique_args)}")

    # Assign IDs
    unique_args = _assign_ids(unique_args, claim.claim_type)

    return ClaimArguments(claim=claim, arguments=unique_args)


# ============================================================================
# Main Stage 4 entry point
# ============================================================================

async def run_stage4(
    research_result: ResearchResult,
    config: PipelineConfig,
) -> ArgumentResult:
    """
    Stage 4: Generate structured arguments from research evidence.

    For each claim:
      - 3 debater models generate argument cards concurrently
      - Cards are merged, deduplicated, assigned IDs
      - intrinsic_strength = Σ λ_i · q_i computed per card

    Args:
        research_result: Research from Stage 3
        config: Pipeline configuration

    Returns:
        ArgumentResult: Argument cards per claim
    """
    print(f"[Stage4] Generating arguments for {len(research_result.claim_evidences)} claims...")

    # All claims processed concurrently
    claim_tasks = [
        _generate_arguments_for_claim(claim_evidence, config)
        for claim_evidence in research_result.claim_evidences
    ]
    claim_arguments_list = await asyncio.gather(*claim_tasks)

    total_args = sum(len(ca.arguments) for ca in claim_arguments_list)
    print(f"\n[Stage4] Complete. Total arguments generated: {total_args}")
    for ca in claim_arguments_list:
        n_sup = sum(1 for a in ca.arguments if a.stance == Stance.SUPPORT)
        n_att = sum(1 for a in ca.arguments if a.stance == Stance.ATTACK)
        n_neu = sum(1 for a in ca.arguments if a.stance == Stance.NEUTRAL)
        print(
            f"  {ca.claim.claim_type.value}: {len(ca.arguments)} args "
            f"({n_sup}↑ {n_att}↓ {n_neu}~)"
        )

    return ArgumentResult(
        case_id=research_result.case_id,
        claim_arguments=list(claim_arguments_list),
    )
