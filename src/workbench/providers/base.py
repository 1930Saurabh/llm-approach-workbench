
from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class ModelParams(BaseModel):
    """Parameters controlling an LLM generation."""

    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=512, gt=0)


class LLMResponse(BaseModel):
    """Standardized response returned by every LLM provider."""

    model_config = ConfigDict(frozen=True)

    text: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0)
    raw_usage: dict[str, Any] = Field(default_factory=dict)


class LLMProvider(ABC):
    """Common interface for all LLM providers."""

    @abstractmethod
    def complete(
        self,
        messages: list[dict[str, str]],
        params: ModelParams,
    ) -> LLMResponse:
        """Generate a response from the supplied messages."""
        raise NotImplementedError
