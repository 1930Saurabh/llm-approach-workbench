import os
from time import perf_counter
from typing import Any

from dotenv import load_dotenv
from groq import Groq

from workbench.providers.base import LLMProvider, LLMResponse, ModelParams


class GroqProvider(LLMProvider):
    """Groq implementation of the common LLM provider interface."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        client: Any | None = None,
    ):
        self.model = model

        if client is not None:
            self.client = client
            return

        load_dotenv()
        resolved_api_key = api_key or os.getenv("GROQ_API_KEY")

        if not resolved_api_key:
            raise ValueError(
                "Groq API key not found. Set the GROQ_API_KEY environment variable."
            )

        self.client = Groq(api_key=resolved_api_key)

    def complete(
        self,
        messages: list[dict[str, Any]],
        params: ModelParams,
    ) -> LLMResponse:
        return self._complete(messages, params)

    def complete_with_tools(
        self,
        messages: list[dict[str, Any]],
        params: ModelParams,
        tools: list[dict[str, Any]],
    ) -> LLMResponse:
        """Generate a response with native function tools enabled."""
        return self._complete(messages, params, tools)

    def _complete(
        self,
        messages: list[dict[str, Any]],
        params: ModelParams,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        start_time = perf_counter()

        request: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": params.temperature,
            "max_completion_tokens": params.max_output_tokens,
        }

        if tools:
            request["tools"] = tools
            request["tool_choice"] = "auto"

        response = self.client.chat.completions.create(**request)
        latency_ms = (perf_counter() - start_time) * 1000

        usage = response.usage
        message = response.choices[0].message
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0

        native_tool_calls = [
            {
                "id": call.id,
                "name": call.function.name,
                "arguments": call.function.arguments,
            }
            for call in (getattr(message, "tool_calls", None) or [])
        ]

        return LLMResponse(
            text=message.content or "",
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_usage={
                "source": "groq",
                "model": self.model,
                "total_tokens": input_tokens + output_tokens,
                "tool_calls": native_tool_calls,
            },
        )
