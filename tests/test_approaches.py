from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from workbench.approaches.cot import ChainOfThoughtApproach
from workbench.approaches.direct import DirectApproach
from workbench.approaches.few_shot import FewShotApproach
from workbench.approaches.plan_execute import PlanExecuteApproach
from workbench.approaches.rag import RAGApproach
from workbench.approaches.react import ReActApproach
from workbench.metrics.collector import MetricsCollector
from workbench.providers.base import LLMProvider, LLMResponse, ModelParams
from workbench.providers.groq import GroqProvider
from workbench.providers.mock import MockProvider
from workbench.store.models import Task


def make_task():
    return Task(
        id="task-001",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )


def test_direct_approach_name():
    approach = DirectApproach()

    assert approach.name == "direct"


def test_direct_approach_builds_messages():
    approach = DirectApproach()
    task = make_task()

    messages = approach.build_messages(task)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert messages[1]["role"] == "user"
    assert messages[1]["content"] == "What is Python?"


def test_direct_approach_runs_with_mock_provider():
    approach = DirectApproach()
    provider = MockProvider()
    params = ModelParams()

    response = approach.run(
        task=make_task(),
        provider=provider,
        params=params,
    )

    assert "What is Python?" in response.text
    assert response.input_tokens > 0
    assert response.output_tokens > 0


def test_cot_approach_name():
    approach = ChainOfThoughtApproach()

    assert approach.name == "cot"


def test_cot_approach_builds_messages():
    approach = ChainOfThoughtApproach()
    task = make_task()

    messages = approach.build_messages(task)

    assert len(messages) == 2
    assert messages[0]["role"] == "system"
    assert "systematically" in messages[0]["content"]
    assert messages[1]["content"] == task.question


def test_cot_approach_runs_with_mock_provider():
    approach = ChainOfThoughtApproach()

    response = approach.run(
        task=make_task(),
        provider=MockProvider(),
        params=ModelParams(),
    )

    assert response.text
    assert response.input_tokens > 0
    assert response.output_tokens > 0



class ScriptedProvider(LLMProvider):
    """Returns predefined responses for deterministic ReAct tests."""

    def __init__(self, responses):
        self.responses = responses
        self.received_messages = []

    def complete(self, messages, params):
        self.received_messages.append(messages)

        text = self.responses.pop(0)

        return LLMResponse(
            text=text,
            input_tokens=10,
            output_tokens=5,
            latency_ms=1.0,
        )


def test_react_uses_calculator_and_returns_final_answer():
    provider = ScriptedProvider(
        [
            "ACTION: calculator\nACTION_INPUT: 25 * 48",
            "FINAL: 1200",
        ]
    )

    approach = ReActApproach()

    response = approach.run(
        task=make_task(),
        provider=provider,
        params=ModelParams(),
    )

    assert response.text == "1200"
    assert len(provider.received_messages) == 2
    assert "Observation: 1200" in provider.received_messages[1][-1]["content"]


def test_react_records_tool_calls():
    scripted_provider = ScriptedProvider(
        [
            "ACTION: calculator\nACTION_INPUT: 10 + 5",
            "FINAL: 15",
        ]
    )

    collector = MetricsCollector(provider=scripted_provider)
    approach = ReActApproach()

    approach.run(
        task=make_task(),
        provider=collector,
        params=ModelParams(),
    )

    metrics = collector.snapshot()

    assert metrics.llm_calls == 2
    assert metrics.tool_calls == 1


def test_react_respects_tool_call_limit():
    provider = ScriptedProvider(
        ["ACTION: calculator\nACTION_INPUT: 10 + 5"]
    )

    approach = ReActApproach(max_tool_calls=0)

    response = approach.run(
        task=make_task(),
        provider=provider,
        params=ModelParams(),
    )

    assert "maximum tool-call limit" in response.text
    assert len(provider.received_messages) == 1




def make_groq_response():
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(content="Python is a programming language.")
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
        model="test-model",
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
        model="test-model",
        client=client,
    )

    messages = [{"role": "user", "content": "Hello"}]
    params = ModelParams(
        temperature=0.2,
        max_output_tokens=256,
    )

    provider.complete(messages, params)

    call_args = client.chat.completions.create.call_args.kwargs

    assert call_args["model"] == "test-model"
    assert call_args["messages"] == messages
    assert call_args["temperature"] == 0.2
    assert call_args["max_completion_tokens"] == 256



def test_few_shot_builds_messages_with_examples():
    approach = FewShotApproach()

    task = Task(
        id="few-shot-001",
        category="factual_qa",
        question="What is machine learning?",
        reference_answer="A field of artificial intelligence",
    )

    messages = approach.build_messages(task)

    assert approach.name == "few_shot"
    assert messages[0]["role"] == "system"

    # Two examples produce four messages.
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"
    assert messages[3]["role"] == "user"
    assert messages[4]["role"] == "assistant"

    # Actual question comes after the examples.
    assert messages[-1] == {
        "role": "user",
        "content": "What is machine learning?",
    }


def test_few_shot_supports_custom_examples():
    examples = [
        ("What is Python?", "A programming language."),
    ]

    approach = FewShotApproach(examples=examples)

    task = Task(
        id="few-shot-002",
        category="factual_qa",
        question="What is Java?",
        reference_answer="A programming language",
    )

    messages = approach.build_messages(task)

    assert len(messages) == 4
    assert messages[1]["content"] == "What is Python?"
    assert messages[2]["content"] == "A programming language."
    assert messages[-1]["content"] == "What is Java?"




def test_plan_execute_builds_planning_prompt():
    approach = PlanExecuteApproach()

    task = Task(
        id="plan-001",
        category="reasoning",
        question="Explain how a RAG pipeline works.",
        reference_answer="A retrieval-augmented generation pipeline.",
    )

    messages = approach.build_messages(task)

    assert approach.name == "plan_execute"
    assert "ordered steps" in messages[0]["content"]
    assert messages[-1]["content"] == task.question


def test_plan_execute_makes_two_llm_calls():
    from workbench.metrics.collector import MetricsCollector

    task = Task(
        id="plan-002",
        category="reasoning",
        question="What is 10 + 20?",
        reference_answer="30",
    )

    provider = MetricsCollector(MockProvider())
    approach = PlanExecuteApproach()

    result = approach.run(task, provider, ModelParams())
    metrics = provider.snapshot()

    assert result.text
    assert metrics.llm_calls == 2
    assert metrics.input_tokens > 0
    assert metrics.output_tokens > 0



def test_rag_retrieves_relevant_documents():
    documents = [
        "Python is a programming language.",
        "RAG combines retrieval with generation.",
        "SQL is used for relational databases.",
    ]

    approach = RAGApproach(documents, top_k=2)

    results = approach.retrieve("Explain RAG retrieval generation")

    assert results
    assert "RAG combines retrieval with generation." in results


def test_rag_builds_context_prompt():
    approach = RAGApproach(
        ["Python is a programming language."],
        top_k=1,
    )

    task = Task(
        id="rag-001",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )

    messages = approach.build_messages(task)

    assert "Python is a programming language." in messages[-1]["content"]
    assert task.question in messages[-1]["content"]


def test_rag_validates_documents_and_top_k():
    with pytest.raises(ValueError):
        RAGApproach([])

    with pytest.raises(ValueError):
        RAGApproach(["Python"], top_k=0)


def test_rag_executes_and_tracks_retrieval_metrics():
    from workbench.metrics.collector import MetricsCollector

    approach = RAGApproach(
        ["Python is a programming language."],
        top_k=1,
    )

    task = Task(
        id="rag-002",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )

    provider = MetricsCollector(MockProvider())
    result = approach.run(task, provider, ModelParams())

    assert result.text
    assert provider.snapshot().llm_calls == 1
    assert result.raw_usage["retrieved_chunks"] == 1
    assert result.raw_usage["retrieval_latency_ms"] >= 0






def test_groq_provider_passes_native_tools_and_parses_tool_calls():
    client = MagicMock()
    tool_call = SimpleNamespace(
        id="call-123",
        function=SimpleNamespace(
            name="calculator",
            arguments='{"input":"847 * 36"}',
        ),
    )
    message = SimpleNamespace(content=None, tool_calls=[tool_call])
    client.chat.completions.create.return_value = SimpleNamespace(
        choices=[SimpleNamespace(message=message)],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=10),
    )
    provider = GroqProvider(model="test-model", client=client)
    tools = [{
        "type": "function",
        "function": {"name": "calculator"},
    }]

    response = provider.complete_with_tools(
        [{"role": "user", "content": "847 * 36"}],
        ModelParams(),
        tools,
    )

    call_args = client.chat.completions.create.call_args.kwargs
    assert call_args["tools"] == tools
    assert call_args["tool_choice"] == "auto"
    assert response.raw_usage["tool_calls"][0]["id"] == "call-123"
    assert response.raw_usage["tool_calls"][0]["arguments"] == '{"input":"847 * 36"}'


def test_react_executes_native_tool_call_and_records_it():
    class NativeToolProvider(ScriptedProvider):
        def __init__(self):
            super().__init__([])
            self.calls = 0

        def complete_with_tools(self, messages, params, tools):
            self.received_messages.append(messages)
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    text="",
                    input_tokens=12,
                    output_tokens=4,
                    latency_ms=1.0,
                    raw_usage={
                        "tool_calls": [{
                            "id": "call-123",
                            "name": "calculator",
                            "arguments": '{"input":"847 * 36"}',
                        }]
                    },
                )
            assert messages[-1]["role"] == "tool"
            assert messages[-1]["content"] == "30492"
            return LLMResponse(
                text="30492",
                input_tokens=15,
                output_tokens=3,
                latency_ms=1.0,
            )

        def record_tool_call(self):
            self.tool_calls_recorded = getattr(self, "tool_calls_recorded", 0) + 1

    provider = NativeToolProvider()
    response = ReActApproach().run(make_task(), provider, ModelParams())

    assert response.text == "30492"
    assert provider.tool_calls_recorded == 1
    assert provider.calls == 2
