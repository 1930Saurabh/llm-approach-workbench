
from dataclasses import dataclass, field
from time import perf_counter

from workbench.providers.base import (
    LLMProvider,
    LLMResponse,
    ModelParams,
)


@dataclass
class MetricsSnapshot:
    """Aggregated metrics for all calls made through the collector."""

    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    llm_calls: int = 0
    tool_calls: int = 0
    retries: int = 0
    failures: int = 0
    latency_ms: float = 0.0


@dataclass
class MetricsCollector(LLMProvider):
    """Wraps a provider and automatically collects its metrics."""

    provider: LLMProvider
    metrics: MetricsSnapshot = field(default_factory=MetricsSnapshot)

    def complete(
        self,
        messages: list[dict[str, str]],
        params: ModelParams,
    ) -> LLMResponse:

        start_time = perf_counter()
        self.metrics.llm_calls += 1

        try:
            response = self.provider.complete(messages, params)

        except Exception:
            self.metrics.failures += 1
            raise

        finally:
            elapsed_ms = (perf_counter() - start_time) * 1000
            self.metrics.latency_ms += elapsed_ms

        self.metrics.input_tokens += response.input_tokens
        self.metrics.output_tokens += response.output_tokens
        self.metrics.total_tokens = (
            self.metrics.input_tokens + self.metrics.output_tokens
        )

        return response

    def record_tool_call(self) -> None:
        """Record one tool invocation."""
        self.metrics.tool_calls += 1

    def record_retry(self) -> None:
        """Record one retry attempt."""
        self.metrics.retries += 1

    def snapshot(self) -> MetricsSnapshot:
        """Return a copy of the current metrics."""
        return MetricsSnapshot(**vars(self.metrics))
