
import pytest

from workbench.metrics.collector import MetricsCollector
from workbench.providers.base import ModelParams
from workbench.providers.mock import MockProvider


def test_collector_records_single_call():
    collector = MetricsCollector(provider=MockProvider())

    response = collector.complete(
        [{"role": "user", "content": "What is Python?"}],
        ModelParams(),
    )

    metrics = collector.snapshot()

    assert response.text == "Mock response: What is Python?"
    assert metrics.llm_calls == 1
    assert metrics.input_tokens == 3
    assert metrics.output_tokens == 5
    assert metrics.total_tokens == 8


def test_collector_sums_multiple_calls():
    collector = MetricsCollector(provider=MockProvider())

    messages = [{"role": "user", "content": "What is Python?"}]

    for _ in range(3):
        collector.complete(messages, ModelParams())

    metrics = collector.snapshot()

    assert metrics.llm_calls == 3
    assert metrics.input_tokens == 9
    assert metrics.output_tokens == 15
    assert metrics.total_tokens == 24


def test_collector_records_tool_calls_and_retries():
    collector = MetricsCollector(provider=MockProvider())

    collector.record_tool_call()
    collector.record_tool_call()
    collector.record_retry()

    metrics = collector.snapshot()

    assert metrics.tool_calls == 2
    assert metrics.retries == 1


def test_collector_records_failures():
    class FailingProvider(MockProvider):
        def complete(self, messages, params):
            raise RuntimeError("Provider unavailable")

    collector = MetricsCollector(provider=FailingProvider())

    with pytest.raises(RuntimeError):
        collector.complete(
            [{"role": "user", "content": "Test"}],
            ModelParams(),
        )

    metrics = collector.snapshot()

    assert metrics.llm_calls == 1
    assert metrics.failures == 1


def test_snapshot_does_not_modify_collector():
    collector = MetricsCollector(provider=MockProvider())

    collector.complete(
        [{"role": "user", "content": "Test"}],
        ModelParams(),
    )

    first_snapshot = collector.snapshot()
    first_snapshot.llm_calls = 100

    assert collector.snapshot().llm_calls == 1
