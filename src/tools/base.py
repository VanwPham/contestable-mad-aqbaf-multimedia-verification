"""Base interface for tools."""

from abc import ABC, abstractmethod
from typing import Any, Optional

from pydantic import BaseModel

from src.models import SourceType


class ToolResult(BaseModel):
    """Standard output shape for all Phase-2 tools."""
    tool: str
    ok: bool
    source_type: SourceType
    text: str
    source_url: Optional[str] = None
    raw: dict = {}
    confidence: float = 1.0


class BaseTool(ABC):
    """Abstract base class for all tools."""

    name: str

    @abstractmethod
    async def execute(self, *args, **kwargs) -> Any:
        """Execute the tool with given arguments."""
        pass
