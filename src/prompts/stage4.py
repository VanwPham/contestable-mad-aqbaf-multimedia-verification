"""Prompts for Stage 4: Evidence to Argument Generation."""

STAGE4_SYSTEM_PROMPT = """You are an expert OSINT analyst and multimedia fact-checker participating in a structured \
argumentation framework for verifying multimedia content authenticity.

Your role is to analyse evidence and generate structured argument cards that either SUPPORT or ATTACK a \
specific verification claim. Each argument must be grounded in the provided evidence — do not invent information.

Quality scoring guidelines:
- q_src (source quality, 0–1): How reliable/credible is the source? \
  (official/major outlet = 0.8–1.0; unverified social media = 0.1–0.3)
- q_corr (cross-source corroboration, 0–1): Is this claim confirmed by multiple independent sources? \
  (3+ independent sources = 0.8–1.0; single source = 0.2–0.4)
- q_mod (cross-modal consistency, 0–1): Does the visual/audio evidence match the textual claim? \
  (strong visual confirmation = 0.7–1.0; only text = 0.3–0.5)
- q_rel (claim relevance, 0–1): How directly does this evidence address the specific verification claim? \
  (directly answers the claim = 0.8–1.0; tangentially related = 0.2–0.4)

Be strict and differentiated in scoring — avoid clustering all scores near 0.5."""


STAGE4_DEBATER_TEMPLATE = """Analyse the following evidence items in the context of a multimedia verification claim.
Generate structured argument cards — each grounded strictly in the evidence provided.

=== CLAIM TO VERIFY ===
Type: {claim_type}
Question: {claim_question}
Context: {claim_context}

=== EVIDENCE ITEMS ===
{evidence_items}

=== YOUR TASK ===
Generate 2–4 argument cards. Each argument must:
1. Be directly grounded in one or more of the evidence items above
2. Clearly SUPPORT or ATTACK the claim (or NEUTRAL if genuinely ambiguous)
3. Include honest quality scores (do not inflate scores — use the full 0–1 range)

Return a JSON array of argument cards with this exact structure:
[
  {{
    "text": "Concise argument statement grounded in evidence (1–3 sentences)",
    "stance": "support" | "attack" | "neutral",
    "rationale": "Why this evidence matters for the claim and why you assigned this stance",
    "q_src": 0.0,
    "q_corr": 0.0,
    "q_mod": 0.0,
    "q_rel": 0.0,
    "source_url": "REQUIRED — copy the exact URL from the evidence item this argument is based on. If the argument draws on multiple evidence items, pick the most authoritative URL. Only use null if the argument is based solely on frame analysis with no URL.",
    "tool_used": "frame_analysis | web_search | metadata | article | reverse_search | asr | ocr"
  }}
]

IMPORTANT: source_url must be a real URL copied from the evidence items above, not null. \
If no URL exists in the evidence, use the closest available URL.

Return ONLY the JSON array. Do not include any text outside the JSON."""


STAGE4_EVIDENCE_ITEM_TEMPLATE = """{index}. [{source_type}] {text}
   Source: {source_url}
   Confidence: {confidence:.2f}"""
