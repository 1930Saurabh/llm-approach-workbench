
from time import perf_counter

from workbench.providers.base import (
    LLMProvider,
    LLMResponse,
    ModelParams,
)


class MockProvider(LLMProvider):
    """Deterministic provider for offline testing."""

    def complete(
        self,
        messages: list[dict[str, str]],
        params: ModelParams,
    ) -> LLMResponse:
        start_time = perf_counter()

        # Generate a deterministic response from the last user message.
        user_messages = [
            message["content"]
            for message in messages
            if message["role"] == "user"
        ]

        text = (
            f"Mock response: {user_messages[-1]}"
            if user_messages
            else "Mock response: No user message provided."
        )

        latency_ms = (perf_counter() - start_time) * 1000

        # Fixed token counts make tests predictable.
        input_tokens = sum(
            max(1, len(message["content"].split()))
            for message in messages
        )
        output_tokens = max(1, len(text.split()))

        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_usage={
                "source": "mock",
                "estimated": False,
            },
        )
