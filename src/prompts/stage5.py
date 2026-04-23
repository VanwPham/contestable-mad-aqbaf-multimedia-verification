"""Prompts for Stage 5: A-QBAF Reasoning (Clash Resolution and UAE Escalation)."""

# ============================================================================
# Clash Resolution (CR) — Judge Prompt
# ============================================================================

STAGE5_CR_SYSTEM_PROMPT = """You are an impartial expert judge in a structured multimedia fact-checking \
argumentation framework. Your task is to compare two directly conflicting arguments about a specific \
verification claim and determine which is stronger, assigning a win rate.

Base your judgment strictly on:
1. Factual accuracy and verifiability of the arguments
2. Quality and credibility of the underlying sources
3. Logical soundness of the reasoning
4. Direct relevance to the specific claim

Be decisive. The win rate must reflect a genuine assessment, not a diplomatic tie."""


STAGE5_CR_JUDGE_TEMPLATE = """Two arguments directly conflict on the following verification claim.
Determine which is the stronger, more credible argument.

=== CLAIM ===
{claim_question}
Context: {claim_context}

=== ARGUMENT A (SUPPORTS the claim, intrinsic strength τ = {tau_support:.3f}) ===
{text_support}
Rationale: {rationale_support}

=== ARGUMENT B (ATTACKS the claim, intrinsic strength τ = {tau_attack:.3f}) ===
{text_attack}
Rationale: {rationale_attack}

=== YOUR JUDGMENT ===
Assess which argument is more compelling in the context of multimedia fact-checking.

Consider:
- Which argument references more credible/verifiable sources?
- Which argument's logic more directly addresses the claim?
- Does one argument have a clear factual edge over the other?

Return your judgment as JSON:
{{
  "win_rate": 0.0,
  "winner": "support" | "attack",
  "reasoning": "2–3 sentences explaining your decision. Be specific about what made one argument stronger."
}}

Where win_rate is 0.0–1.0 from the SUPPORT argument's perspective:
- 0.0 = Attack wins decisively
- 0.5 = Genuine tie
- 1.0 = Support wins decisively

Return ONLY the JSON."""


# ============================================================================
# Uncertainty-Aware Escalation (UAE) — Expert Verifier Prompt
# ============================================================================

STAGE5_UAE_SYSTEM_PROMPT = """You are a senior OSINT expert and multimedia verification specialist with \
deep experience in fact-checking, geospatial analysis, chronolocation, and forensic media analysis. \
You have been called in to break a tie on a genuinely uncertain verification claim where the automated \
argumentation framework could not reach a conclusive determination.

Your assessment will directly influence the final verification report. Be rigorous, evidence-driven, \
and decisive. Do not hedge unnecessarily — provide your best expert judgment."""


STAGE5_UAE_TEMPLATE = """A verification claim is uncertain (score: {current_sigma:.3f}, range [0.45, 0.55]).
Your expert judgment is needed to break this tie.

=== CLAIM ===
Type: {claim_type}
Question: {claim_question}
Context: {claim_context}

=== ARGUMENTS SUMMARY ===
Supporting the claim ({n_support} arguments, avg strength {avg_support:.3f}):
{support_summary}

Attacking the claim ({n_attack} arguments, avg strength {avg_attack:.3f}):
{attack_summary}

=== YOUR EXPERT ASSESSMENT ===
Based on your OSINT and multimedia verification expertise, provide a revised confidence score for this claim.

Consider:
- Which side has more independently verifiable sources?
- Are there any OSINT techniques (geolocation, chronolocation, reverse image search, metadata) that would \
  definitively resolve this claim if applied?
- Is the underlying evidence genuinely ambiguous, or does expert analysis tilt clearly one way?

Return your assessment as JSON:
{{
  "revised_sigma": 0.0,
  "reasoning": "3–5 sentences. Explain what tilts the evidence one way or the other, or why it remains \
genuinely inconclusive. Reference specific argument content where relevant.",
  "escalation_note": "Brief note on what additional OSINT steps would fully resolve this claim if pursued"
}}

Where revised_sigma is 0.0–1.0:
- > 0.55 = claim is more supported than attacked
- < 0.45 = claim is more attacked than supported
- 0.45–0.55 = genuinely inconclusive even after expert review

Return ONLY the JSON."""
