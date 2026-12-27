
from types import SimpleNamespace

import pytest

from workbench.providers.base import ModelParams
from workbench.providers.openai import OpenAIProvider


class FakeCompletions:
    def create(self, **kwargs):
        self.kwargs = kwargs

        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Test response")
                )
            ],
            usage=SimpleNamespace(
                prompt_tokens=20,
                completion_tokens=10,
            ),
        )


class FakeClient:
    def __init__(self):
        self.completions = FakeCompletions()
        self.chat = SimpleNamespace(completions=self.completions)


def test_openai_provider_complete():
    client = FakeClient()
    provider = OpenAIProvider(
        model="gpt-4.1-mini",
        client=client,
    )

    response = provider.complete(
        messages=[{"role": "user", "content": "Hello"}],
        params=ModelParams(temperature=0, max_output_tokens=100),
    )

    assert response.text == "Test response"
    assert response.input_tokens == 20
    assert response.output_tokens == 10
    assert response.latency_ms >= 0
    assert response.raw_usage["source"] == "openai"


def test_openai_provider_requires_api_key(monkeypatch):
    monkeypatch.setattr(
        "workbench.providers.openai.load_dotenv",
        lambda: None,
    )
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    with pytest.raises(ValueError, match="OpenAI API key not found"):
        OpenAIProvider(model="gpt-4.1-mini")
