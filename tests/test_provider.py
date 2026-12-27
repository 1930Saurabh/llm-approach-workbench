
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from workbench.providers.base import LLMProvider, ModelParams
from workbench.providers.groq import GroqProvider
from workbench.providers.mock import MockProvider

# -------------------------
# Mock provider tests
# -------------------------

def test_mock_provider_returns_deterministic_response():
    provider = MockProvider()
    messages = [{"role": "user", "content": "What is Python?"}]

    first = provider.complete(messages, ModelParams())
    second = provider.complete(messages, ModelParams())

    assert first.text == second.text
    assert first.input_tokens == second.input_tokens
    assert first.output_tokens == second.output_tokens


def test_mock_provider_implements_interface():
    provider = MockProvider()

    assert isinstance(provider, LLMProvider)


def test_mock_provider_handles_empty_messages():
    provider = MockProvider()

    result = provider.complete([], ModelParams())

    assert result.text == "Mock response: No user message provided."
    assert result.input_tokens == 0


def test_model_params_reject_invalid_temperature():
    with pytest.raises(ValueError):
        ModelParams(temperature=3.0)


# -------------------------
# Groq provider tests
# -------------------------

def make_groq_response():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content="Python is a programming language."
                )
            )
        ],
        usage=SimpleNamespace(
            prompt_tokens=12,
            completion_tokens=8,
        ),
    )


def test_groq_provider_uses_api_response():
    client = MagicMock()
    client.chat.completions.create.return_value = make_groq_response()

    provider = GroqProvider(
        model="openai/gpt-oss-20b",
        client=client,
    )

    response = provider.complete(
        [{"role": "user", "content": "What is Python?"}],
        ModelParams(temperature=0.0, max_output_tokens=100),
    )

    assert response.text == "Python is a programming language."
    assert response.input_tokens == 12
    assert response.output_tokens == 8
    assert response.latency_ms >= 0
    assert response.raw_usage["source"] == "groq"

    client.chat.completions.create.assert_called_once()


def test_groq_provider_passes_generation_parameters():
    client = MagicMock()
    client.chat.completions.create.return_value = make_groq_response()

    provider = GroqProvider(
        model="openai/gpt-oss-20b",
        client=client,
    )

    messages = [{"role": "user", "content": "Hello"}]
    params = ModelParams(
        temperature=0.2,
        max_output_tokens=256,
    )

    provider.complete(messages, params)

    call_args = client.chat.completions.create.call_args.kwargs

    assert call_args["model"] == "openai/gpt-oss-20b"
    assert call_args["messages"] == messages
    assert call_args["temperature"] == 0.2
    assert call_args["max_completion_tokens"] == 256


def test_groq_provider_rejects_missing_api_key(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    # Prevent .env from supplying a key during this test.
    monkeypatch.setattr(
        "workbench.providers.groq.load_dotenv",
        lambda: None,
    )

    with pytest.raises(ValueError, match="Groq API key not found"):
        GroqProvider(model="openai/gpt-oss-20b")
