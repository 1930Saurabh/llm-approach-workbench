
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


def utc_now() -> datetime:
    return datetime.now(UTC)


class Task(BaseModel):
    """A benchmark task from the dataset."""

    id: str
    category: str
    question: str
    reference_answer: str
    context_doc_ids: list[str] = Field(default_factory=list)


class RunResult(BaseModel):
    """Results and measurements for one benchmark execution."""

    model_config = ConfigDict(extra="forbid")

    run_id: str = Field(default_factory=lambda: str(uuid4()))
    sweep_id: str | None = None
    task_id: str

    approach: str
    provider: str
    model: str

    temperature: float = Field(ge=0, le=2)
    top_k: int | None = Field(default=None, gt=0)
    max_output_tokens: int = Field(gt=0)
    repeat_index: int = Field(default=1, ge=1)

    answer: str = ""

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_usd: float | None = Field(default=None, ge=0)

    latency_ms: float = Field(default=0, ge=0)
    ttft_ms: float | None = Field(default=None, ge=0)

    llm_calls: int = Field(default=0, ge=0)
    tool_calls: int = Field(default=0, ge=0)
    retries: int = Field(default=0, ge=0)
    error: str | None = None

    quality_score: float | None = Field(default=None, ge=0, le=1)
    exact_match: bool | None = None
    judge_notes: str | None = None

    judge_input_tokens: int = Field(default=0, ge=0)
    judge_output_tokens: int = Field(default=0, ge=0)
    judge_latency_ms: float = Field(default=0, ge=0)
    judge_cost_usd: float | None = Field(default=None, ge=0)
    

    created_at: datetime = Field(default_factory=utc_now)

    

class Sweep(BaseModel):
    """Configuration and lifecycle information for a benchmark sweep."""

    id: str = Field(default_factory=lambda: str(uuid4()))

    config_snapshot: dict[str, Any] = Field(default_factory=dict)
    started_at: datetime = Field(default_factory=utc_now)
    finished_at: datetime | None = None

    estimated_cost: float | None = Field(default=None, ge=0)
    actual_cost: float | None = Field(default=None, ge=0)
