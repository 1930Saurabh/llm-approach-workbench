
from abc import ABC, abstractmethod

from workbench.providers.base import LLMProvider, LLMResponse, ModelParams
from workbench.store.models import Task


class BaseApproach(ABC):
    """Common interface for all LLM approaches."""

    name: str = "base"

    @abstractmethod
    def build_messages(self, task: Task) -> list[dict[str, str]]:
        """Convert a benchmark task into provider messages."""
        raise NotImplementedError

    def run(
        self,
        task: Task,
        provider: LLMProvider,
        params: ModelParams,
    ) -> LLMResponse:
        """Execute this approach using the supplied LLM provider."""
        messages = self.build_messages(task)
        return provider.complete(messages, params)
