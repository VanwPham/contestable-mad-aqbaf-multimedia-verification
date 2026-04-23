"""Stage 6: Verification Report Generation.

Assembles all claim scores and argument cards into a structured markdown
report following the competition format (docs/mannual_prompt.md).
"""

import json
import re
from pathlib import Path

from src.config import ModelConfig, PipelineConfig
from src.llm import call_model
from src.models import (
    ArgumentCard, ArgumentResult, CaseInput, ClaimArguments,
    ClaimScore, ClaimType, ReasoningResult, Stance, Verdict,
    VerificationReport,
)
from src.prompts.stage6 import STAGE6_SYSTEM_PROMPT, STAGE6_WRITER_TEMPLATE


# ============================================================================
# LLM dispatcher (same pattern as stages 2-5)
# ============================================================================

async def _call_model(prompt: str, model_config: ModelConfig, system: str = "") -> str:
    return await call_model(prompt, model_config, system)


# ============================================================================
# Context preparation helpers
# ============================================================================

def _fmt_verdict(verdict: Verdict) -> str:
    return verdict.value.replace("_", " ")


def _fmt_claim_scores_table(claim_scores: list[ClaimScore]) -> str:
    """Format claim scores as a markdown table."""
    lines = [
        "| Claim | σ (score) | Status |",
        "|-------|-----------|--------|",
    ]
    for cs in claim_scores:
        if cs.sigma > 0.7:
            status = "✅ Supported"
        elif cs.sigma < 0.3:
            status = "❌ Refuted"
        elif 0.45 <= cs.sigma <= 0.55:
            status = "⚠️  Uncertain"
        else:
            status = "➖ Partial"
        escalation = " [escalated]" if cs.escalation_applied else ""
        lines.append(
            f"| **{cs.claim.claim_type.value.upper()}** — {cs.claim.question[:60]} "
            f"| {cs.sigma:.3f}{escalation} | {status} |"
        )
    return "\n".join(lines)


def _map_claims_to_sections(
    claim_scores: list[ClaimScore],
    claim_arguments: list[ClaimArguments],
) -> dict[ClaimType, dict]:
    """
    Build a dict mapping ClaimType → {score, question, arguments}.
    """
    args_by_type: dict[ClaimType, list[ArgumentCard]] = {}
    for ca in claim_arguments:
        args_by_type[ca.claim.claim_type] = ca.arguments

    return {
        cs.claim.claim_type: {
            "score": cs.sigma,
            "question": cs.claim.question,
            "context": cs.claim.context,
            "is_uncertain": cs.is_uncertain,
            "escalation_applied": cs.escalation_applied,
            "arguments": args_by_type.get(cs.claim.claim_type, []),
        }
        for cs in claim_scores
    }


def _fmt_arguments_by_claim(
    section_map: dict[ClaimType, dict],
    max_args_per_claim: int = 4,
) -> str:
    """Render top arguments per claim for the writer prompt."""
    lines: list[str] = []

    for claim_type, data in section_map.items():
        arguments: list[ArgumentCard] = data["arguments"]
        if not arguments:
            continue

        verdict_note = ""
        if data["is_uncertain"]:
            verdict_note = " [UNCERTAIN — treat as Inconclusive]"
        elif data["score"] > 0.7:
            verdict_note = " [SUPPORTED]"
        elif data["score"] < 0.3:
            verdict_note = " [REFUTED]"

        lines.append(f"\n### {claim_type.value.upper()}{verdict_note}")
        lines.append(f"Question: {data['question']}")

        support_args = sorted(
            [a for a in arguments if a.stance == Stance.SUPPORT],
            key=lambda a: a.intrinsic_strength, reverse=True,
        )[:max_args_per_claim]
        attack_args = sorted(
            [a for a in arguments if a.stance == Stance.ATTACK],
            key=lambda a: a.intrinsic_strength, reverse=True,
        )[:max_args_per_claim]

        if support_args:
            lines.append("**Supporting:**")
            for a in support_args:
                src = f"\n    Source: {a.provenance.source_url}" if a.provenance.source_url else ""
                lines.append(f"  - {a.text}{src}")

        if attack_args:
            lines.append("**Attacking:**")
            for a in attack_args:
                src = f"\n    Source: {a.provenance.source_url}" if a.provenance.source_url else ""
                lines.append(f"  - {a.text}{src}")

    return "\n".join(lines)


def _fmt_sources_list(claim_arguments: list[ClaimArguments]) -> str:
    """Extract all unique source URLs from argument cards as a structured list."""
    seen: set[str] = set()
    lines: list[str] = ["Evidence sources collected during research:"]
    for ca in claim_arguments:
        for arg in ca.arguments:
            url = arg.provenance.source_url
            if url and url not in seen:
                seen.add(url)
                lines.append(f"  - [{ca.claim.claim_type.value.upper()}] {url} — {arg.text[:80]}...")
    if len(lines) == 1:
        lines.append("  (No source URLs were captured during automated research.)")
    return "\n".join(lines)


def _prepare_report_context(
    reasoning_result: ReasoningResult,
    argument_result: ArgumentResult,
    case_input: CaseInput,
) -> dict:
    """Build the full context dict for the writer prompt."""
    section_map = _map_claims_to_sections(
        reasoning_result.claim_scores,
        argument_result.claim_arguments,
    )
    return {
        "case_id": case_input.case_id,
        "title": case_input.metadata.title,
        "location": case_input.metadata.location,
        "category": case_input.metadata.category,
        "description": case_input.metadata.description,
        "social_media_link": case_input.metadata.social_media_link or "N/A",
        "external_clues": ", ".join(case_input.external_clues) or "None provided",
        "overall_verdict": _fmt_verdict(reasoning_result.overall_verdict),
        "claim_scores_table": _fmt_claim_scores_table(reasoning_result.claim_scores),
        "arguments_by_claim": _fmt_arguments_by_claim(section_map),
        "sources_list": _fmt_sources_list(argument_result.claim_arguments),
    }


# ============================================================================
# Report generation
# ============================================================================

_FOOTER = (
    "*Report compiled using open-source intelligence (OSINT) methods. "
    "All findings are based on publicly available information. "
    "This report does not constitute a legal or governmental determination.*"
)


def _ensure_footer(markdown: str) -> str:
    """Guarantee the fixed footer is the last non-empty line of the report."""
    stripped = markdown.rstrip()
    if stripped.endswith(_FOOTER):
        return stripped + "\n"
    return stripped + "\n\n" + _FOOTER + "\n"


async def _generate_report_markdown(
    context: dict,
    model_config: ModelConfig,
) -> str:
    """Call writer LLM to produce the markdown report."""
    prompt = STAGE6_WRITER_TEMPLATE.format(**context)
    try:
        markdown = await _call_model(prompt, model_config, STAGE6_SYSTEM_PROMPT)
        return _ensure_footer(markdown)
    except Exception as e:
        print(f"[Stage6] Writer LLM failed: {e}")
        return _fallback_report(context)


def _fallback_report(context: dict) -> str:
    """Generate a minimal structured report when the LLM call fails."""
    return f"""# Verification Report

**Case ID:** {context['case_id']}
**Verdict:** {context['overall_verdict']}

## Summary of Key Points

Automated analysis produced a verdict of **{context['overall_verdict']}** for case {context['case_id']}.
LLM report generation encountered an error — summary auto-generated from A-QBAF scores.

## Claim Scores

{context['claim_scores_table']}

## Key Arguments

{context['arguments_by_claim']}

---

*Report compiled using open-source intelligence (OSINT) methods. All findings are based on publicly available information. This report does not constitute a legal or governmental determination.*
"""


def _save_report(case_id: str, markdown: str, output_dir: Path) -> Path:
    """Save report to output/{case_id}_report.md."""
    output_dir.mkdir(parents=True, exist_ok=True)
    # Normalise case_id to numeric suffix if possible
    suffix = re.sub(r"[^0-9]", "", case_id)
    filename = f"report_{suffix.zfill(2)}.md" if suffix else f"report_{case_id}.md"
    report_path = output_dir / filename
    report_path.write_text(markdown, encoding="utf-8")
    print(f"[Stage6] Report saved: {report_path}")
    return report_path


# ============================================================================
# Main Stage 6 entry point
# ============================================================================

async def run_stage6(
    reasoning_result: ReasoningResult,
    argument_result: ArgumentResult,
    case_input: CaseInput,
    config: PipelineConfig,
) -> VerificationReport:
    """
    Stage 6: Generate final verification report in markdown.

    Sections produced:
      - Case Summary (verdict + what claim)
      - Content Classification
      - Verified Evidence (where, when, who, why)
      - Forensic Analysis (auth claim)
      - Other Evidence & Findings

    Args:
        reasoning_result: Claim scores from Stage 5
        argument_result: Arguments from Stage 4
        case_input: Original case
        config: Pipeline configuration

    Returns:
        VerificationReport: Final markdown report + structured data
    """
    print(f"\n[Stage6] Generating report for case {case_input.case_id}...")
    print(f"  Verdict: {reasoning_result.overall_verdict.value}")

    # Prepare context for writer
    context = _prepare_report_context(reasoning_result, argument_result, case_input)

    # Generate markdown
    markdown = await _generate_report_markdown(context, config.writer_model)

    # Save to disk
    _save_report(case_input.case_id, markdown, config.output_dir)

    return VerificationReport(
        case_id=case_input.case_id,
        verdict=reasoning_result.overall_verdict,
        markdown=markdown,
        claim_scores=reasoning_result.claim_scores,
    )
