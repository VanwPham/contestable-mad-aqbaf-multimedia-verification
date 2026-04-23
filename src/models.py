"""Pydantic data models for all inter-stage boundaries."""

from enum import Enum
from pathlib import Path
from typing import Any, Optional
from pydantic import BaseModel, Field


# ============================================================================
# Enums
# ============================================================================

class SourceType(str, Enum):
    """Source type of evidence."""
    FRAME = "frame"
    METADATA = "metadata"
    OCR = "ocr"
    ASR = "asr"
    REVERSE_SEARCH = "reverse_search"
    ARTICLE = "article"
    WEB_SEARCH = "web_search"
    SOCIAL_MEDIA = "social_media"
    FACT_CHECK = "fact_check"
    GEOCODE = "geocode"
    FORENSIC = "forensic"


class ClaimType(str, Enum):
    """Type of verification claim."""
    WHAT = "what"
    WHERE = "where"
    WHEN = "when"
    WHO = "who"
    WHY = "why"
    AUTH = "auth"


class Stance(str, Enum):
    """Stance of an argument relative to a claim."""
    SUPPORT = "support"
    ATTACK = "attack"
    NEUTRAL = "neutral"


class Verdict(str, Enum):
    """Final verdict on a case."""
    TRUE = "TRUE"
    FALSE = "FALSE"


# ============================================================================
# Stage 1 Models
# ============================================================================

class CaseMetadata(BaseModel):
    """Metadata about a case."""
    title: str
    location: str
    category: str  # Combat | Protest | Disaster
    violence_level: Optional[int] = None  # 0-10
    description: str
    social_media_link: Optional[str] = None
    extra: dict = Field(default_factory=dict)


class CaseInput(BaseModel):
    """Input to the pipeline for a single case."""
    case_id: str
    media_path: Path
    metadata: CaseMetadata
    external_clues: list[str] = Field(default_factory=list)


class Evidence(BaseModel):
    """A single piece of evidence extracted from multimedia."""
    id: str
    text: str
    source_type: SourceType
    source_url: Optional[str] = None
    raw_data: dict = Field(default_factory=dict)
    confidence: float = 1.0


class EvidencePool(BaseModel):
    """Collection of all evidence extracted in Stage 1."""
    case_id: str
    evidences: list[Evidence] = Field(default_factory=list)


# ============================================================================
# Stage 2 Models
# ============================================================================

class Claim(BaseModel):
    """A single verification claim."""
    claim_type: ClaimType
    question: str
    context: str
    relevance_weight: float = Field(default=1.0, ge=0.0, le=1.0)

    def __str__(self) -> str:
        return f"{self.claim_type.value}: {self.question}"


class ClaimSet(BaseModel):
    """Set of claims for a case."""
    case_id: str
    claims: list[Claim] = Field(default_factory=list)

    def get_claim(self, claim_type: ClaimType) -> Optional[Claim]:
        """Get claim of specific type."""
        for claim in self.claims:
            if claim.claim_type == claim_type:
                return claim
        return None

    def __iter__(self):
        return iter(self.claims)


# ============================================================================
# Stage 3 Models
# ============================================================================

class ClaimEvidence(BaseModel):
    """Evidence items associated with a specific claim."""
    claim: Claim
    evidences: list[Evidence] = Field(default_factory=list)


class ResearchResult(BaseModel):
    """Result of Stage 3 (deep research per claim)."""
    case_id: str
    claim_evidences: list[ClaimEvidence] = Field(default_factory=list)


# ============================================================================
# Stage 4 Models
# ============================================================================

class Provenance(BaseModel):
    """Source information for an argument."""
    source_url: Optional[str] = None
    frame_number: Optional[int] = None
    tool_used: str = ""  # e.g. "tavily_search", "frame_analysis"
    timestamp: Optional[str] = None


class ArgumentCard(BaseModel):
    """Structured argument with quality scores."""
    id: str
    text: str
    stance: Stance
    provenance: Provenance
    rationale: str
    q_src: float = Field(default=0.5, ge=0.0, le=1.0)  # source quality
    q_corr: float = Field(default=0.5, ge=0.0, le=1.0)  # correctness
    q_mod: float = Field(default=0.5, ge=0.0, le=1.0)  # modality confidence
    q_rel: float = Field(default=0.5, ge=0.0, le=1.0)  # relevance
    intrinsic_strength: float = Field(default=0.5, ge=0.0, le=1.0)

    def compute_strength(self, lambda_weights: list[float]) -> float:
        """Compute intrinsic strength: τ = Σ λ_i * q_i"""
        return sum(w * q for w, q in zip(lambda_weights, [self.q_src, self.q_corr, self.q_mod, self.q_rel]))


class ClaimArguments(BaseModel):
    """Arguments generated for a specific claim."""
    claim: Claim
    arguments: list[ArgumentCard] = Field(default_factory=list)


class ArgumentResult(BaseModel):
    """Result of Stage 4 (argument generation)."""
    case_id: str
    claim_arguments: list[ClaimArguments] = Field(default_factory=list)


# ============================================================================
# Stage 5 Models
# ============================================================================

class AQBAFEdge(BaseModel):
    """Edge in A-QBAF graph."""
    source_id: str
    target_id: str
    edge_type: Stance


class AQBAFGraph(BaseModel):
    """Bipolar argumentation graph for a claim."""
    claim: Claim
    claim_node_id: str
    argument_nodes: list[str] = Field(default_factory=list)  # argument IDs
    support_edges: list[AQBAFEdge] = Field(default_factory=list)
    attack_edges: list[AQBAFEdge] = Field(default_factory=list)
    base_strengths: dict[str, float] = Field(default_factory=dict)  # node_id -> strength


class ClaimScore(BaseModel):
    """Score and reasoning for a single claim."""
    claim: Claim
    sigma: float = Field(default=0.5, ge=0.0, le=1.0)
    graph: Optional[AQBAFGraph] = None
    is_uncertain: bool = False
    escalation_applied: bool = False


class ReasoningResult(BaseModel):
    """Result of Stage 5 (A-QBAF reasoning)."""
    case_id: str
    claim_scores: list[ClaimScore] = Field(default_factory=list)
    overall_verdict: Verdict = Verdict.FALSE


# ============================================================================
# Stage 6 Models
# ============================================================================

class VerificationReport(BaseModel):
    """Final verification report."""
    case_id: str
    verdict: Verdict = Verdict.FALSE
    markdown: str = ""
    claim_scores: list[ClaimScore] = Field(default_factory=list)


# ============================================================================
# Pipeline State
# ============================================================================

class PipelineState(BaseModel):
    """State carried through the pipeline."""
    case_input: CaseInput
    evidence_pool: Optional[EvidencePool] = None
    claim_set: Optional[ClaimSet] = None
    research_result: Optional[ResearchResult] = None
    argument_result: Optional[ArgumentResult] = None
    reasoning_result: Optional[ReasoningResult] = None
    report: Optional[VerificationReport] = None
