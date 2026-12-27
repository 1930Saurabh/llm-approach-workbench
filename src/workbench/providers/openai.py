
import os
from time import perf_counter
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI

from workbench.providers.base import LLMProvider, LLMResponse, ModelParams


class OpenAIProvider(LLMProvider):
    """OpenAI implementation of the common LLM provider interface."""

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

        resolved_api_key = api_key or os.getenv("OPENAI_API_KEY")

        if not resolved_api_key:
            raise ValueError(
                "OpenAI API key not found. "
                "Set the OPENAI_API_KEY environment variable."
            )

        self.client = OpenAI(api_key=resolved_api_key)

    def complete(
        self,
        messages: list[dict[str, str]],
        params: ModelParams,
    ) -> LLMResponse:
        start_time = perf_counter()

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=params.temperature,
            max_completion_tokens=params.max_output_tokens,
        )

        latency_ms = (perf_counter() - start_time) * 1000
        usage = response.usage

        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0

        text = response.choices[0].message.content or ""

        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency_ms,
            raw_usage={
                "source": "openai",
                "model": self.model,
                "total_tokens": input_tokens + output_tokens,
            },
        )
