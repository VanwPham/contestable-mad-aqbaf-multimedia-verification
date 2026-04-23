"""Stage 5: A-QBAF Construction and Reasoning.

Implements the bipolar argumentation framework from the paper:
  σ(x) = τ(x) + (1 − τ(x)) · h(E(x)) − τ(x) · h(−E(x))
  h(x) = max(x, 0)² / (1 + max(x, 0)²)
  E(x) = Σ σ(supporters) − Σ σ(attackers)

Per-claim micro-graphs with optional:
  - Inter-argument semantic edges (SemanticRelationAnalyzer)
  - Selective Clash Resolution (CR): Δτ = β(2w−1)
  - Uncertainty-Aware Escalation (UAE): stronger model revises σ
"""

from src.config import ModelConfig, PipelineConfig
from src.llm import call_model
from src.models import (
    AQBAFEdge,
    AQBAFGraph,
    ArgumentCard,
    ArgumentResult,
    Claim,
    ClaimArguments,
    ClaimScore,
    ClaimType,
    ReasoningResult,
    Stance,
    Verdict,
)
from src.parsing import parse_json_object
from src.prompts.stage5 import (
    STAGE5_CR_JUDGE_TEMPLATE,
    STAGE5_CR_SYSTEM_PROMPT,
    STAGE5_UAE_SYSTEM_PROMPT,
    STAGE5_UAE_TEMPLATE,
)
from src.stages.semantic_relation_analyzer import (
    ArgumentRelation,
    analyze_argument_relations_semantic,
)

# ============================================================================
# Pure A-QBAF math — no LLM dependency
# ============================================================================

def h(x: float) -> float:
    """Quadratic energy function: h(x) = max(x, 0)² / (1 + max(x, 0)²)."""
    v = max(x, 0.0)
    return (v * v) / (1.0 + v * v)


def compute_energy(
    node_id: str,
    sigma: dict[str, float],
    support_edges: list[AQBAFEdge],
    attack_edges: list[AQBAFEdge],
) -> float:
    """E(x) = Σ σ(supporters) − Σ σ(attackers)."""
    supporters = [e.source_id for e in support_edges if e.target_id == node_id]
    attackers  = [e.source_id for e in attack_edges  if e.target_id == node_id]
    energy = sum(sigma.get(s, 0.0) for s in supporters) \
           - sum(sigma.get(a, 0.0) for a in attackers)
    return energy


def compute_sigma(tau: float, energy: float) -> float:
    """σ(x) = τ(x) + (1 − τ(x))·h(E) − τ(x)·h(−E), result clamped to [0, 1]."""
    result = tau + (1.0 - tau) * h(energy) - tau * h(-energy)
    return max(0.0, min(1.0, result))


def build_graph(
    claim: Claim,
    arguments: list[ArgumentCard],
    arg_arg_relations: dict[tuple[str, str], ArgumentRelation] | None = None,
) -> AQBAFGraph:
    """
    Build a per-claim A-QBAF micro-graph.

    Structure:
      - Claim node: id = "claim_{claim_type}", base_strength = 0.5
      - Argument nodes: id = "arg_{i}"
      - Arg-to-claim edges: support args → support_edges; attack args → attack_edges
      - Arg-to-arg edges (bidirectional): from arg_arg_relations if provided
    """
    claim_node_id = f"claim_{claim.claim_type.value}"
    argument_node_ids: list[str] = []
    support_edges: list[AQBAFEdge] = []
    attack_edges: list[AQBAFEdge] = []
    base_strengths: dict[str, float] = {claim_node_id: 0.5}

    for i, arg in enumerate(arguments):
        arg_id = f"arg_{i}"
        argument_node_ids.append(arg_id)
        base_strengths[arg_id] = arg.intrinsic_strength

        # Arg → claim edges
        if arg.stance == Stance.SUPPORT:
            support_edges.append(AQBAFEdge(
                source_id=arg_id,
                target_id=claim_node_id,
                edge_type=Stance.SUPPORT,
            ))
        elif arg.stance == Stance.ATTACK:
            attack_edges.append(AQBAFEdge(
                source_id=arg_id,
                target_id=claim_node_id,
                edge_type=Stance.ATTACK,
            ))
        # NEUTRAL args: no claim edge

    # Arg-to-arg edges from semantic analysis (bidirectional)
    if arg_arg_relations:
        for (src_id, tgt_id), relation in arg_arg_relations.items():
            if relation.relation_type == "support":
                # A supports B
                support_edges.append(AQBAFEdge(
                    source_id=src_id,
                    target_id=tgt_id,
                    edge_type=Stance.SUPPORT,
                ))
                # B supports A (bidirectional)
                support_edges.append(AQBAFEdge(
                    source_id=tgt_id,
                    target_id=src_id,
                    edge_type=Stance.SUPPORT,
                ))
            elif relation.relation_type == "attack":
                # A attacks B
                attack_edges.append(AQBAFEdge(
                    source_id=src_id,
                    target_id=tgt_id,
                    edge_type=Stance.ATTACK,
                ))
                # B attacks A (bidirectional)
                attack_edges.append(AQBAFEdge(
                    source_id=tgt_id,
                    target_id=src_id,
                    edge_type=Stance.ATTACK,
                ))
            # neutral → not added

    return AQBAFGraph(
        claim=claim,
        claim_node_id=claim_node_id,
        argument_nodes=argument_node_ids,
        support_edges=support_edges,
        attack_edges=attack_edges,
        base_strengths=base_strengths,
    )


def propagate_scores(graph: AQBAFGraph, max_iterations: int = 100, tol: float = 1e-6) -> float:
    """
    Iteratively propagate A-QBAF scores until convergence.

    Returns:
        Final σ of the claim node.
    """
    # Initialise sigma from base strengths
    sigma: dict[str, float] = dict(graph.base_strengths)

    all_node_ids = [graph.claim_node_id] + list(graph.argument_nodes)

    for iteration in range(max_iterations):
        new_sigma: dict[str, float] = {}
        for node_id in all_node_ids:
            tau = graph.base_strengths.get(node_id, 0.5)
            energy = compute_energy(node_id, sigma, graph.support_edges, graph.attack_edges)
            new_sigma[node_id] = compute_sigma(tau, energy)

        # Check convergence
        max_change = max(abs(new_sigma[n] - sigma.get(n, 0.0)) for n in all_node_ids)
        sigma = new_sigma
        if max_change < tol:
            print(f"[Stage5] Propagation converged after {iteration + 1} iterations")
            break
    else:
        print(f"[Stage5] Propagation reached max {max_iterations} iterations")

    return sigma.get(graph.claim_node_id, 0.5)


def detect_clash_pairs(
    arguments: list[ArgumentCard],
    delta: float = 0.1,
) -> list[tuple[ArgumentCard, ArgumentCard]]:
    """
    Return (support_arg, attack_arg) pairs where |τ_s − τ_t| < delta.

    Only considers support-vs-attack cross pairs.
    """
    support_args = [a for a in arguments if a.stance == Stance.SUPPORT]
    attack_args  = [a for a in arguments if a.stance == Stance.ATTACK]

    clash_pairs: list[tuple[ArgumentCard, ArgumentCard]] = []
    for s_arg in support_args:
        for a_arg in attack_args:
            diff = abs(s_arg.intrinsic_strength - a_arg.intrinsic_strength)
            if diff < delta - 1e-9:  # account for floating point inaccuracy like 0.6 - 0.5 = 0.09999999999999998
                clash_pairs.append((s_arg, a_arg))

    return clash_pairs


def determine_verdict(claim_scores: list[ClaimScore]) -> Verdict:
    """
    Map A-QBAF claim scores to the competition verdict (TRUE / FALSE).

    Rules (in priority order):
    1. Key claims (what/where/when) σ < 0.3  → FALSE
    2. All σ > 0.7                            → TRUE
    3. Otherwise                              → FALSE
    """
    if not claim_scores:
        return Verdict.FALSE

    sigmas = [cs.sigma for cs in claim_scores]

    # Key claims: what / where / when
    key_types = {ClaimType.WHAT, ClaimType.WHERE, ClaimType.WHEN}
    key_scores = [cs.sigma for cs in claim_scores if cs.claim.claim_type in key_types]

    # Rule 1: any key claim strongly refuted
    if key_scores and any(s < 0.3 for s in key_scores):
        return Verdict.FALSE

    # Rule 2: all claims well-supported
    if all(s > 0.7 for s in sigmas):
        return Verdict.TRUE

    return Verdict.FALSE


# ============================================================================
# LLM helpers — shared _call_model dispatcher
# ============================================================================

async def _call_model(prompt: str, model_config: ModelConfig, system: str = "") -> str:
    """Dispatch to correct provider."""
    return await call_model(prompt, model_config, system)


def _parse_json_response(response: str) -> dict:
    """Strip markdown fences and parse JSON."""
    return parse_json_object(response)


# ============================================================================
# Clash Resolution (CR)
# ============================================================================

async def _resolve_single_clash(
    support_arg: ArgumentCard,
    attack_arg: ArgumentCard,
    support_idx: int,
    attack_idx: int,
    claim: Claim,
    config: PipelineConfig,
) -> float | None:
    """
    Call judge model to compare a (support_arg, attack_arg) clash pair.

    Returns:
        win_rate w ∈ [0, 1] from support perspective, or None on failure.
    """
    prompt = STAGE5_CR_JUDGE_TEMPLATE.format(
        claim_question=claim.question,
        claim_context=claim.context,
        tau_support=support_arg.intrinsic_strength,
        tau_attack=attack_arg.intrinsic_strength,
        text_support=support_arg.text,
        rationale_support=support_arg.rationale,
        text_attack=attack_arg.text,
        rationale_attack=attack_arg.rationale,
    )

    try:
        response = await _call_model(prompt, config.judge_model, STAGE5_CR_SYSTEM_PROMPT)
        result = _parse_json_response(response)
        win_rate = float(result.get("win_rate", 0.5))
        win_rate = max(0.0, min(1.0, win_rate))
        winner = result.get("winner", "?")
        reasoning = result.get("reasoning", "")
        print(
            f"  [CR] arg_{support_idx}(sup) vs arg_{attack_idx}(att) "
            f"→ win_rate={win_rate:.2f}, winner={winner} | {reasoning[:60]}..."
        )
        return win_rate
    except Exception as e:
        print(f"  [CR] Failed to resolve clash: {e}")
        return None


async def resolve_clashes(
    graph: AQBAFGraph,
    clash_pairs: list[tuple[ArgumentCard, ArgumentCard]],
    arguments: list[ArgumentCard],
    claim: Claim,
    config: PipelineConfig,
) -> AQBAFGraph:
    """
    Apply Selective Clash Resolution.

    For each (support, attack) pair:
      - Call judge model → win_rate w ∈ [0, 1]
      - Δτ = β · (2w − 1)
      - support_arg.intrinsic_strength += Δτ  (clamped)
      - attack_arg.intrinsic_strength  -= Δτ  (clamped)
    Returns updated graph with new base_strengths.
    """
    beta = config.cr_beta
    print(f"[Stage5] CR: resolving {len(clash_pairs)} clash pair(s), β={beta}")

    for support_arg, attack_arg in clash_pairs:
        # Find indices in the original argument list
        try:
            s_idx = arguments.index(support_arg)
            a_idx = arguments.index(attack_arg)
        except ValueError:
            continue

        win_rate = await _resolve_single_clash(
            support_arg, attack_arg, s_idx, a_idx, claim, config
        )
        if win_rate is None:
            continue

        delta_tau = beta * (2.0 * win_rate - 1.0)

        s_id = f"arg_{s_idx}"
        a_id = f"arg_{a_idx}"

        old_s = graph.base_strengths.get(s_id, support_arg.intrinsic_strength)
        old_a = graph.base_strengths.get(a_id, attack_arg.intrinsic_strength)

        graph.base_strengths[s_id] = max(0.0, min(1.0, old_s + delta_tau))
        graph.base_strengths[a_id] = max(0.0, min(1.0, old_a - delta_tau))

        print(
            f"  [CR] arg_{s_idx}: {old_s:.3f} → {graph.base_strengths[s_id]:.3f} | "
            f"arg_{a_idx}: {old_a:.3f} → {graph.base_strengths[a_id]:.3f}"
        )

    return graph


# ============================================================================
# Uncertainty-Aware Escalation (UAE)
# ============================================================================

async def _escalate_uncertain_claim(
    claim_score: ClaimScore,
    claim_arguments: ClaimArguments,
    config: PipelineConfig,
) -> ClaimScore:
    """
    Call a stronger escalation model to resolve an uncertain claim (σ ∈ [0.45, 0.55]).

    Returns updated ClaimScore with escalation_applied=True.
    """
    claim = claim_arguments.claim
    arguments = claim_arguments.arguments

    support_args = [a for a in arguments if a.stance == Stance.SUPPORT]
    attack_args  = [a for a in arguments if a.stance == Stance.ATTACK]

    def fmt_args(args: list[ArgumentCard]) -> str:
        return "\n".join(
            f"  - [τ={a.intrinsic_strength:.2f}] {a.text} | Rationale: {a.rationale}"
            for a in args[:5]
        ) or "  (none)"

    prompt = STAGE5_UAE_TEMPLATE.format(
        current_sigma=claim_score.sigma,
        claim_type=claim.claim_type.value,
        claim_question=claim.question,
        claim_context=claim.context,
        n_support=len(support_args),
        avg_support=(sum(a.intrinsic_strength for a in support_args) / len(support_args))
                    if support_args else 0.0,
        support_summary=fmt_args(support_args),
        n_attack=len(attack_args),
        avg_attack=(sum(a.intrinsic_strength for a in attack_args) / len(attack_args))
                   if attack_args else 0.0,
        attack_summary=fmt_args(attack_args),
    )

    try:
        response = await _call_model(prompt, config.escalation_model, STAGE5_UAE_SYSTEM_PROMPT)
        result = _parse_json_response(response)
        revised_sigma = float(result.get("revised_sigma", claim_score.sigma))
        revised_sigma = max(0.0, min(1.0, revised_sigma))
        reasoning = result.get("reasoning", "")
        print(
            f"  [UAE] {claim.claim_type.value}: σ {claim_score.sigma:.3f} → {revised_sigma:.3f} | "
            f"{reasoning[:80]}..."
        )
        return ClaimScore(
            claim=claim,
            sigma=revised_sigma,
            graph=claim_score.graph,
            is_uncertain=(config.uae_low <= revised_sigma <= config.uae_high),
            escalation_applied=True,
        )
    except Exception as e:
        print(f"  [UAE] Failed for {claim.claim_type.value}: {e} — keeping σ={claim_score.sigma:.3f}")
        return ClaimScore(
            claim=claim,
            sigma=claim_score.sigma,
            graph=claim_score.graph,
            is_uncertain=True,
            escalation_applied=False,
        )


# ============================================================================
# Main Stage 5 entry point
# ============================================================================

async def run_stage5(
    argument_result: ArgumentResult,
    config: PipelineConfig,
) -> ReasoningResult:
    """
    Stage 5: A-QBAF bipolar argumentation framework reasoning.

    Per claim:
      1. Analyze inter-argument semantic relations (SemanticRelationAnalyzer)
      2. Build A-QBAF micro-graph (arg→claim + arg→arg edges)
      3. Detect clash pairs (|τ_s − τ_t| < cr_delta)
      4. Resolve clashes via judge model (if any) → update base_strengths
      5. Propagate scores → σ(claim)
      6. UAE: if σ ∈ [uae_low, uae_high], call escalation model

    Args:
        argument_result: Arguments from Stage 4
        config: Pipeline configuration

    Returns:
        ReasoningResult with per-claim scores and overall verdict
    """
    claim_scores: list[ClaimScore] = []

    for claim_arguments in argument_result.claim_arguments:
        claim = claim_arguments.claim
        arguments = claim_arguments.arguments

        print(f"\n[Stage5] Processing claim: {claim.claim_type.value} — {claim.question[:60]}...")
        print(f"  Arguments: {len(arguments)} total "
              f"({sum(1 for a in arguments if a.stance == Stance.SUPPORT)} support, "
              f"{sum(1 for a in arguments if a.stance == Stance.ATTACK)} attack)")

        if not arguments:
            # No arguments → uncertain, σ = 0.5
            claim_scores.append(ClaimScore(
                claim=claim,
                sigma=0.5,
                graph=None,
                is_uncertain=True,
                escalation_applied=False,
            ))
            continue

        # Step 1: Semantic inter-argument relations
        claim_context = f"{claim.question} | {claim.context}"
        arg_arg_relations, used_heuristic = await analyze_argument_relations_semantic(
            arguments=arguments,
            claim_context=claim_context,
            model_config=config.judge_model,
            use_semantic=True,
        )

        # Step 2: Build graph
        graph = build_graph(claim, arguments, arg_arg_relations)

        # Step 3: Detect clash pairs
        clash_pairs = detect_clash_pairs(arguments, delta=config.cr_delta)
        print(f"  [CR] Found {len(clash_pairs)} clash pair(s) (δ={config.cr_delta})")

        # Step 4: Resolve clashes (updates graph.base_strengths)
        if clash_pairs:
            graph = await resolve_clashes(graph, clash_pairs, arguments, claim, config)

        # Step 5: Propagate scores
        sigma = propagate_scores(graph)
        print(f"  σ({claim.claim_type.value}) = {sigma:.4f}")

        is_uncertain = config.uae_low <= sigma <= config.uae_high

        claim_score = ClaimScore(
            claim=claim,
            sigma=sigma,
            graph=graph,
            is_uncertain=is_uncertain,
            escalation_applied=False,
        )

        # Step 6: UAE — escalate if uncertain
        if is_uncertain:
            print(f"  [UAE] σ={sigma:.3f} ∈ [{config.uae_low}, {config.uae_high}] — escalating...")
            claim_score = await _escalate_uncertain_claim(
                claim_score, claim_arguments, config
            )

        claim_scores.append(claim_score)

    # Overall verdict
    verdict = determine_verdict(claim_scores)
    print(f"\n[Stage5] Overall verdict: {verdict.value}")
    print("[Stage5] Claim scores:")
    for cs in claim_scores:
        uncertain_marker = " [UAE]" if cs.escalation_applied else (" [?]" if cs.is_uncertain else "")
        print(f"  {cs.claim.claim_type.value}: σ={cs.sigma:.4f}{uncertain_marker}")

    return ReasoningResult(
        case_id=argument_result.case_id,
        claim_scores=claim_scores,
        overall_verdict=verdict,
    )
