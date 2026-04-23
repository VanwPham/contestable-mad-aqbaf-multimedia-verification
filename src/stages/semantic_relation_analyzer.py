"""
Semantic Relation Analyzer — ported from project root to src/stages/.

Ported changes vs. original:
- Replaced call_llm() with async _call_model() dispatcher (bare SDK pattern matching stages 2-3)
- arg.parent_option / arg.argument_type → ArgumentCard.stance.value
- Sync batch analysis → async batch analysis
- Added ModelConfig parameter to all public callsites
"""

from dataclasses import dataclass

from src.config import ModelConfig
from src.llm import call_model as _call_llm
from src.models import ArgumentCard
from src.parsing import parse_json_array

# ============================================================================
# Data class
# ============================================================================

@dataclass
class ArgumentRelation:
    """Represents a semantic relationship between two arguments."""
    source_id: str
    target_id: str
    relation_type: str   # "attack" | "support" | "neutral"
    confidence: float    # 0–1
    reasoning: str


# ============================================================================
# Internal LLM dispatcher (mirrors Person A's pattern exactly)
# ============================================================================

async def _call_model(prompt: str, model_config: ModelConfig) -> str:
    """Dispatch LLM call to the correct provider."""
    return await _call_llm(prompt, model_config)


# ============================================================================
# Semantic Relation Analyzer class
# ============================================================================

class SemanticRelationAnalyzer:
    def __init__(
        self,
        threshold_attack: float = 0.6,
        threshold_support: float = 0.6,
    ):
        self.threshold_attack = threshold_attack
        self.threshold_support = threshold_support

    async def analyze_batch_relations(
        self,
        pairs: list[dict],
        task_context: str,
        model_config: ModelConfig,
    ) -> list[dict]:
        """Analyze multiple argument pairs in a single LLM call (batch mode)."""
        if not pairs:
            return []

        pairs_text = ""
        for pair in pairs:
            arg1 = pair["arg1_content"].replace('"', "'").replace("\n", " ")[:500]
            arg2 = pair["arg2_content"].replace('"', "'").replace("\n", " ")[:500]
            pairs_text += f"""
--- PAIR {pair['pair_id']} ---
Argument A (Stance: {pair['arg1_stance']}):
{arg1}

Argument B (Stance: {pair['arg2_stance']}):
{arg2}
"""

        prompt = f"""You are an expert in argumentation analysis for multimedia fact-checking.

Task: Analyze the semantic relationships between pairs of arguments about a multimedia verification case.

Context: {task_context or "Multimedia fact-checking and OSINT verification"}

{pairs_text}

For EACH pair, determine the relationship from Argument A to Argument B:

**ATTACK**: Argument A contradicts, refutes, or undermines Argument B
- Direct logical contradiction
- One argument refutes the premise/conclusion of the other
- One argument presents evidence that invalidates the other

**SUPPORT**: Argument A reinforces, strengthens, or provides additional evidence for Argument B
- One argument provides corroborating evidence for the other
- Arguments build on the same reasoning chain
- One argument's conclusion reinforces the other's claim

**NEUTRAL**: Arguments are independent, address different aspects, or have no direct logical connection
- No semantic overlap or logical dependency
- Arguments about different aspects of the claim

IMPORTANT RULES:
1. Analyze SEMANTIC CONTENT, not just the stances (support/attack)
2. Two arguments with opposite stances MAY be neutral if they address different aspects
3. Two arguments with the same stance MAY still be neutral if independent
4. Focus on LOGICAL relationships

Return a JSON array with one object per pair:
[
    {{
        "pair_id": "pair_0_1",
        "relation_type": "attack" | "support" | "neutral",
        "confidence": 0.0-1.0,
        "reasoning": "Brief explanation"
    }}
]

Return ONLY the JSON array."""

        try:
            response = await _call_model(prompt, model_config)
            results = parse_json_array(response)
            if isinstance(results, list):
                return results
            return []

        except Exception as e:
            print(f"[SemanticAnalyzer] Batch analysis failed: {e}")
            return []

    def _fallback_heuristic(
        self,
        arg1_stance: str,
        arg2_stance: str,
    ) -> ArgumentRelation:
        """Fallback to simple heuristic if LLM analysis fails."""
        if arg1_stance != arg2_stance:
            # Opposite stances — likely attack
            return ArgumentRelation(
                source_id="arg1",
                target_id="arg2",
                relation_type="attack",
                confidence=0.7,
                reasoning="Fallback: Arguments support opposing conclusions",
            )
        else:
            # Same stance — likely support
            return ArgumentRelation(
                source_id="arg1",
                target_id="arg2",
                relation_type="support",
                confidence=0.6,
                reasoning="Fallback: Arguments of same stance",
            )

    async def analyze_all_relations(
        self,
        arguments: list[ArgumentCard],
        task_context: str,
        model_config: ModelConfig,
        use_semantic: bool = True,
        batch_size: int = 10,
    ) -> tuple[dict[tuple[str, str], ArgumentRelation], bool]:
        """
        Analyze relations between all pairs of arguments.

        Returns:
            Tuple of:
                - Dict mapping (arg_i_id, arg_j_id) → ArgumentRelation
                - bool: True if any pair used heuristic fallback
        """
        relations: dict[tuple[str, str], ArgumentRelation] = {}
        used_heuristic_fallback = False
        total_pairs = len(arguments) * (len(arguments) - 1) // 2

        print(f"[SemanticAnalyzer] Analyzing {total_pairs} argument pairs...")
        print(f"[SemanticAnalyzer] Mode: {'LLM semantic (batch)' if use_semantic else 'Heuristic only'}")

        if use_semantic and total_pairs > 0:
            # Collect all pairs first
            all_pairs: list[dict] = []
            pair_info: list[tuple[int, int, ArgumentCard, ArgumentCard]] = []

            for i, arg_i in enumerate(arguments):
                for j, arg_j in enumerate(arguments):
                    if i >= j:
                        continue
                    pair_id = f"pair_{i}_{j}"
                    all_pairs.append({
                        "pair_id": pair_id,
                        "arg1_content": arg_i.text,
                        "arg1_stance": arg_i.stance.value,
                        "arg2_content": arg_j.text,
                        "arg2_stance": arg_j.stance.value,
                    })
                    pair_info.append((i, j, arg_i, arg_j))

            # Process in batches
            num_batches = (len(all_pairs) + batch_size - 1) // batch_size
            print(f"[SemanticAnalyzer] Processing {num_batches} batch(es) of {batch_size}")

            processed = 0
            for batch_idx in range(num_batches):
                start = batch_idx * batch_size
                end = min(start + batch_size, len(all_pairs))
                batch_pairs = all_pairs[start:end]
                batch_pair_info = pair_info[start:end]

                batch_results = await self.analyze_batch_relations(
                    batch_pairs, task_context, model_config
                )
                result_map = {r["pair_id"]: r for r in batch_results}

                for i, j, arg_i, arg_j in batch_pair_info:
                    pair_id = f"pair_{i}_{j}"
                    arg_i_id = f"arg_{i}"
                    arg_j_id = f"arg_{j}"

                    if pair_id in result_map:
                        result = result_map[pair_id]
                        relation = ArgumentRelation(
                            source_id=arg_i_id,
                            target_id=arg_j_id,
                            relation_type=result.get("relation_type", "neutral"),
                            confidence=float(result.get("confidence", 0.5)),
                            reasoning=result.get("reasoning", ""),
                        )
                    else:
                        used_heuristic_fallback = True
                        print(f"[SemanticAnalyzer] No result for {pair_id}, using heuristic")
                        relation = self._fallback_heuristic(
                            arg_i.stance.value, arg_j.stance.value
                        )
                        relation.source_id = arg_i_id
                        relation.target_id = arg_j_id

                    relations[(arg_i_id, arg_j_id)] = relation
                    processed += 1

                print(f"[SemanticAnalyzer] Progress: {processed}/{total_pairs}")

        else:
            # Heuristic-only mode
            for i, arg_i in enumerate(arguments):
                for j, arg_j in enumerate(arguments):
                    if i >= j:
                        continue
                    arg_i_id = f"arg_{i}"
                    arg_j_id = f"arg_{j}"
                    relation = self._fallback_heuristic(
                        arg_i.stance.value, arg_j.stance.value
                    )
                    relation.source_id = arg_i_id
                    relation.target_id = arg_j_id
                    relations[(arg_i_id, arg_j_id)] = relation
            used_heuristic_fallback = bool(arguments)

        # Summary
        attack_count = sum(1 for r in relations.values() if r.relation_type == "attack")
        support_count = sum(1 for r in relations.values() if r.relation_type == "support")
        neutral_count = sum(1 for r in relations.values() if r.relation_type == "neutral")
        print(
            f"[SemanticAnalyzer] Results: "
            f"{attack_count} attack, {support_count} support, {neutral_count} neutral"
        )
        if used_heuristic_fallback:
            print("[SemanticAnalyzer] ⚠️  Heuristic fallback used for some pairs")

        return relations, used_heuristic_fallback

    def filter_relations_by_threshold(
        self,
        relations: dict[tuple[str, str], ArgumentRelation],
    ) -> dict[tuple[str, str], ArgumentRelation]:
        """Convert low-confidence relations to neutral."""
        filtered: dict[tuple[str, str], ArgumentRelation] = {}
        for key, relation in relations.items():
            if relation.relation_type == "attack" and relation.confidence < self.threshold_attack:
                relation.relation_type = "neutral"
            elif relation.relation_type == "support" and relation.confidence < self.threshold_support:
                relation.relation_type = "neutral"
            filtered[key] = relation
        return filtered


# ============================================================================
# Convenience function
# ============================================================================

async def analyze_argument_relations_semantic(
    arguments: list[ArgumentCard],
    claim_context: str,
    model_config: ModelConfig,
    use_semantic: bool = True,
    threshold_attack: float = 0.6,
    threshold_support: float = 0.6,
) -> tuple[dict[tuple[str, str], ArgumentRelation], bool]:
    """
    Analyze inter-argument semantic relations for A-QBAF graph construction.

    Args:
        arguments: List of ArgumentCard objects (IDs will be arg_0, arg_1, ...)
        claim_context: Context string for the LLM (claim question + case info)
        model_config: LLM config to use for semantic analysis
        use_semantic: True = LLM-based batch analysis; False = heuristic only
        threshold_attack: Min confidence to keep an attack relation
        threshold_support: Min confidence to keep a support relation

    Returns:
        Tuple of (relations dict, used_heuristic_fallback bool)
    """
    analyzer = SemanticRelationAnalyzer(
        threshold_attack=threshold_attack,
        threshold_support=threshold_support,
    )
    relations, used_heuristic = await analyzer.analyze_all_relations(
        arguments=arguments,
        task_context=claim_context,
        model_config=model_config,
        use_semantic=use_semantic,
    )
    relations = analyzer.filter_relations_by_threshold(relations)
    return relations, used_heuristic
