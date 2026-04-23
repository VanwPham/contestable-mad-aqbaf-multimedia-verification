"""Pipeline orchestration for the six-stage MV2026 workflow."""

from src.config import PipelineConfig
from src.llm import configure_google_rate_limit
from src.models import CaseInput, PipelineState
from src.stages import (
    run_stage1,
    run_stage2,
    run_stage3,
    run_stage4,
    run_stage5,
    run_stage6,
)


async def run_pipeline(
    case_input: CaseInput,
    config: PipelineConfig,
    state: PipelineState | None = None,
) -> PipelineState:
    """Run the full six-stage pipeline and return the populated state."""
    configure_google_rate_limit(config.google_rpm, config.google_max_concurrent)

    state = state or PipelineState(case_input=case_input)
    state.case_input = case_input

    print(f"\n{'='*60}")
    print(f"Pipeline: case {case_input.case_id}")
    print(f"{'='*60}")

    if state.evidence_pool is None:
        print("\n[1/6] Multimedia analysis...")
        state.evidence_pool = await run_stage1(case_input, config)
        print(f"      {len(state.evidence_pool.evidences)} evidence items extracted")

    if state.claim_set is None:
        print("\n[2/6] Claim decomposition...")
        state.claim_set = await run_stage2(state.evidence_pool, case_input, config)
        print(f"      {len(state.claim_set.claims)} claims generated")

    if state.research_result is None:
        print(f"\n[3/6] Deep research ({len(state.claim_set.claims)} claims, concurrent)...")
        state.research_result = await run_stage3(
            state.claim_set,
            state.evidence_pool,
            case_input,
            config,
        )
        total_ev = sum(len(ce.evidences) for ce in state.research_result.claim_evidences)
        print(f"      {total_ev} evidence items gathered")

    if state.argument_result is None:
        print(f"\n[4/6] Argument generation ({len(state.research_result.claim_evidences)} claims)...")
        state.argument_result = await run_stage4(state.research_result, config)
        total_args = sum(len(ca.arguments) for ca in state.argument_result.claim_arguments)
        print(f"      {total_args} argument cards generated")

    if state.reasoning_result is None:
        print(f"\n[5/6] A-QBAF reasoning...")
        state.reasoning_result = await run_stage5(state.argument_result, config)
        print(f"      {len(state.reasoning_result.claim_scores)} claims scored")

    if state.report is None:
        print(f"\n[6/6] Report generation...")
        state.report = await run_stage6(
            state.reasoning_result,
            state.argument_result,
            case_input,
            config,
        )
        print(f"      Report ready: {len(state.report.markdown)} chars")

    print(f"\n{'='*60}")
    print(f"Pipeline complete — case {case_input.case_id}")
    print(f"{'='*60}\n")
    return state
