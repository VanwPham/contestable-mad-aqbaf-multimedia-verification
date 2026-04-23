"""Pipeline configuration management."""

import os
from pathlib import Path
from typing import Optional

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    """Configuration for a single LLM model."""
    provider: str = "anthropic"  # anthropic | openai | google
    model: str = "claude-sonnet-4-20250514"
    temperature: float = 0.0
    max_tokens: int = 8192


class OCRConfig(BaseModel):
    enabled: bool = True
    backend: str = "paddleocr"  # paddleocr | cloud_vision | tesseract


class ASRConfig(BaseModel):
    enabled: bool = False
    backend: str = "whisper_local"  # whisper_local | whisper_api
    model_size: str = "base"


class ReverseImageConfig(BaseModel):
    enabled: bool = True
    backend: str = "serpapi_lens"  # serpapi_lens | tineye | bing


class SocialScraperConfig(BaseModel):
    enabled: bool = True
    backends: list[str] = Field(default_factory=lambda: ["yt_dlp", "snscrape"])


class FactCheckConfig(BaseModel):
    enabled: bool = True
    backend: str = "google_factcheck"


class GeocodeConfig(BaseModel):
    enabled: bool = True
    backend: str = "nominatim"  # nominatim | mapillary


class ForensicConfig(BaseModel):
    enabled: bool = False


class ToolsConfig(BaseModel):
    """Toggle flags and backend selection for Phase-2 external tools."""
    ffprobe: bool = True
    ocr: OCRConfig = Field(default_factory=OCRConfig)
    asr: ASRConfig = Field(default_factory=ASRConfig)
    reverse_image: ReverseImageConfig = Field(default_factory=ReverseImageConfig)
    social_scraper: SocialScraperConfig = Field(default_factory=SocialScraperConfig)
    factcheck: FactCheckConfig = Field(default_factory=FactCheckConfig)
    geocode: GeocodeConfig = Field(default_factory=GeocodeConfig)
    forensic: ForensicConfig = Field(default_factory=ForensicConfig)


class PipelineConfig(BaseModel):
    """Main pipeline configuration."""
    search_api: str = "tavily"
    top_k: int = 5

    planner_model: ModelConfig = Field(default_factory=lambda: ModelConfig(provider="anthropic"))
    researcher_model: ModelConfig = Field(default_factory=lambda: ModelConfig(provider="anthropic"))
    debater_models: list[ModelConfig] = Field(
        default_factory=lambda: [
            ModelConfig(provider="anthropic", model="claude-sonnet-4-20250514"),
            ModelConfig(provider="openai", model="gpt-4o"),
            ModelConfig(provider="google", model="gemini-2.0-flash"),
        ]
    )
    judge_model: ModelConfig = Field(default_factory=lambda: ModelConfig(provider="anthropic"))
    escalation_model: ModelConfig = Field(default_factory=lambda: ModelConfig(provider="anthropic", model="claude-opus-4-6"))
    writer_model: ModelConfig = Field(default_factory=lambda: ModelConfig(provider="anthropic"))
    multimedia_model: ModelConfig = Field(default_factory=lambda: ModelConfig(provider="google", model="gemini-2.0-flash"))

    lambda_weights: list[float] = Field(default=[0.25, 0.25, 0.25, 0.25], description="Quality score weights [q_src, q_corr, q_mod, q_rel]")
    cr_delta: float = 0.1  # Clash resolution trigger threshold
    cr_beta: float = 0.05  # Clash resolution strength adjustment coefficient
    uae_low: float = 0.45  # Uncertainty escalation lower bound
    uae_high: float = 0.55  # Uncertainty escalation upper bound

    tools: ToolsConfig = Field(default_factory=ToolsConfig)

    keyframe_method: str = "scene_detect"  # scene_detect | uniform
    max_keyframes: int = 10
    output_dir: Path = Field(default=Path("output"))

    # Google API rate limiting — tune to your account tier:
    #   Free tier  (AI Studio): google_rpm=12, google_max_concurrent=3
    #   Paid tier  (2000 RPM):  google_rpm=500, google_max_concurrent=10
    google_rpm: int = 60
    google_max_concurrent: int = 5

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PipelineConfig":
        """Load configuration from YAML file."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")

        with open(path) as f:
            data = yaml.safe_load(f) or {}

        # Recursively convert model dicts to ModelConfig
        if "planner_model" in data and isinstance(data["planner_model"], dict):
            data["planner_model"] = ModelConfig(**data["planner_model"])
        if "researcher_model" in data and isinstance(data["researcher_model"], dict):
            data["researcher_model"] = ModelConfig(**data["researcher_model"])
        if "debater_models" in data and isinstance(data["debater_models"], list):
            data["debater_models"] = [
                ModelConfig(**m) if isinstance(m, dict) else m
                for m in data["debater_models"]
            ]
        if "judge_model" in data and isinstance(data["judge_model"], dict):
            data["judge_model"] = ModelConfig(**data["judge_model"])
        if "escalation_model" in data and isinstance(data["escalation_model"], dict):
            data["escalation_model"] = ModelConfig(**data["escalation_model"])
        if "writer_model" in data and isinstance(data["writer_model"], dict):
            data["writer_model"] = ModelConfig(**data["writer_model"])
        if "multimedia_model" in data and isinstance(data["multimedia_model"], dict):
            data["multimedia_model"] = ModelConfig(**data["multimedia_model"])
        if "tools" in data and isinstance(data["tools"], dict):
            data["tools"] = ToolsConfig(**data["tools"])

        return cls(**data)

    def override(self, **kwargs) -> "PipelineConfig":
        """Create new config with overridden values."""
        current_data = self.model_dump()
        current_data.update(kwargs)
        return PipelineConfig(**current_data)


def load_config(
    config_path: Optional[str | Path] = None,
    env_file: Optional[str | Path] = None,
) -> PipelineConfig:
    """
    Load configuration from multiple sources (YAML, .env, defaults).
    Later sources override earlier ones.
    """
    # Load .env file if provided
    if env_file:
        load_dotenv(env_file)
    else:
        load_dotenv()

    # Load from YAML if provided
    if config_path:
        return PipelineConfig.from_yaml(config_path)

    return PipelineConfig()
