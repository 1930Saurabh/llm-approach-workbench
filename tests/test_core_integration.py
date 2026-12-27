import pytest

from workbench.approaches.cot import ChainOfThoughtApproach
from workbench.approaches.direct import DirectApproach
from workbench.approaches.react import ReActApproach
from workbench.metrics.collector import MetricsCollector
from workbench.metrics.pricing import PricingEngine
from workbench.providers.base import ModelParams
from workbench.providers.mock import MockProvider
from workbench.runner import BenchmarkRunner
from workbench.store.db import SQLiteStore
from workbench.store.models import RunResult, Sweep, Task


def test_mock_provider_metrics_pricing_and_storage_work_together(tmp_path):
    # 1. Configure a mock model with test-only pricing.
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    pricing = PricingEngine(config_path)

    # 2. Wrap the mock provider with the metrics collector.
    collector = MetricsCollector(provider=MockProvider())
    params = ModelParams(temperature=0.0, max_output_tokens=512)

    # 3. Make two LLM calls.
    first_response = collector.complete(
        [{"role": "user", "content": "What is Python?"}],
        params,
    )

    second_response = collector.complete(
        [{"role": "user", "content": "What is machine learning?"}],
        params,
    )

    # 4. Verify aggregated metrics.
    metrics = collector.snapshot()

    assert metrics.llm_calls == 2
    assert metrics.input_tokens == (
        first_response.input_tokens + second_response.input_tokens
    )
    assert metrics.output_tokens == (
        first_response.output_tokens + second_response.output_tokens
    )
    assert metrics.total_tokens == (
        metrics.input_tokens + metrics.output_tokens
    )

    # 5. Calculate cost using the test pricing configuration.
    cost = pricing.calculate_cost(
        model="mock-model",
        input_tokens=metrics.input_tokens,
        output_tokens=metrics.output_tokens,
    )

    assert cost is not None
    assert cost >= 0

    # 6. Persist the benchmark run.
    store = SQLiteStore(tmp_path / "workbench.db")

    sweep = Sweep(
        config_snapshot={
            "provider": "mock",
            "model": "mock-model",
            "approach": "direct",
        }
    )
    store.save_sweep(sweep)

    result = RunResult(
        sweep_id=sweep.id,
        task_id="task-001",
        approach="direct",
        provider="mock",
        model="mock-model",
        temperature=0.0,
        max_output_tokens=512,
        answer=second_response.text,
        input_tokens=metrics.input_tokens,
        output_tokens=metrics.output_tokens,
        cost_usd=cost,
        latency_ms=metrics.latency_ms,
        llm_calls=metrics.llm_calls,
    )

    store.save_run(result)

    # 7. Retrieve the stored result and verify persistence.
    retrieved = store.get_run(result.run_id)

    assert retrieved is not None
    assert retrieved.run_id == result.run_id
    assert retrieved.sweep_id == sweep.id
    assert retrieved.input_tokens == metrics.input_tokens
    assert retrieved.output_tokens == metrics.output_tokens
    assert retrieved.cost_usd == cost
    assert retrieved.llm_calls == 2


def test_benchmark_runner_executes_and_stores_task(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    pricing = PricingEngine(config_path)
    store = SQLiteStore(tmp_path / "workbench.db")
    runner = BenchmarkRunner(store=store, pricing=pricing)

    sweep = Sweep(
        config_snapshot={"approach": "direct", "model": "mock-model"}
    )
    store.save_sweep(sweep)

    task = Task(
        id="task-runner-001",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )

    result = runner.run_task(
        task=task,
        approach=DirectApproach(),
        provider=MockProvider(),
        provider_name="mock",
        model="mock-model",
        params=ModelParams(),
        sweep_id=sweep.id,
    )

    saved_result = store.get_run(result.run_id)

    assert saved_result is not None
    assert saved_result.task_id == task.id
    assert saved_result.approach == "direct"
    assert saved_result.provider == "mock"
    assert saved_result.input_tokens > 0
    assert saved_result.output_tokens > 0
    assert saved_result.cost_usd is not None
    assert saved_result.llm_calls == 1


def test_benchmark_runner_executes_repeated_runs(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    pricing = PricingEngine(config_path)
    store = SQLiteStore(tmp_path / "workbench.db")
    runner = BenchmarkRunner(store=store, pricing=pricing)

    sweep = Sweep(
        config_snapshot={"approach": "direct", "model": "mock-model"}
    )
    store.save_sweep(sweep)

    task = Task(
        id="task-repeat-001",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )

    summary = runner.run_repeated(
        task=task,
        approach=DirectApproach(),
        provider=MockProvider(),
        provider_name="mock",
        model="mock-model",
        params=ModelParams(),
        repeats=3,
        sweep_id=sweep.id,
    )

    assert len(summary.runs) == 3

    assert [run.repeat_index for run in summary.runs] == [1, 2, 3]

    assert all(run.task_id == task.id for run in summary.runs)

    assert all(
        store.get_run(run.run_id) is not None
        for run in summary.runs
    )

    assert summary.average_input_tokens > 0
    assert summary.average_output_tokens > 0
    assert summary.average_total_tokens > 0
    assert summary.average_cost_usd is not None
    assert summary.average_latency_ms >= 0
    assert summary.average_llm_calls == 1


def test_benchmark_runner_rejects_zero_repeats(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    runner = BenchmarkRunner(
        store=SQLiteStore(tmp_path / "workbench.db"),
        pricing=PricingEngine(config_path),
    )

    task = Task(
        id="task-repeat-002",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )

    with pytest.raises(ValueError, match="at least 1"):
        runner.run_repeated(
            task=task,
            approach=DirectApproach(),
            provider=MockProvider(),
            provider_name="mock",
            model="mock-model",
            params=ModelParams(),
            repeats=0,
        )



def test_benchmark_runner_compares_multiple_approaches(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    pricing = PricingEngine(config_path)
    store = SQLiteStore(tmp_path / "workbench.db")
    runner = BenchmarkRunner(store=store, pricing=pricing)

    sweep = Sweep(
        config_snapshot={
            "model": "mock-model",
            "approaches": ["direct", "cot", "react"],
            "repeats": 2,
        }
    )
    store.save_sweep(sweep)

    tasks = [
        Task(
            id="sweep-task-001",
            category="factual_qa",
            question="What is Python?",
            reference_answer="A programming language",
        ),
        Task(
            id="sweep-task-002",
            category="factual_qa",
            question="What is machine learning?",
            reference_answer="A field of artificial intelligence",
        ),
    ]

    approaches = [
        DirectApproach(),
        ChainOfThoughtApproach(),
        ReActApproach(),
    ]

    summary = runner.run_sweep(
        tasks=tasks,
        approaches=approaches,
        provider=MockProvider(),
        provider_name="mock",
        model="mock-model",
        params=ModelParams(),
        repeats=2,
        sweep_id=sweep.id,
    )

    # 2 tasks x 3 approaches x 2 repetitions = 12 runs.
    assert len(summary.runs) == 12

    assert set(summary.approach_summaries.keys()) == {
        "direct",
        "cot",
        "react",
    }

    for approach_name, approach_summary in (
        summary.approach_summaries.items()
    ):
        assert len(approach_summary.runs) == 4
        assert approach_summary.average_input_tokens > 0
        assert approach_summary.average_output_tokens > 0
        assert approach_summary.average_latency_ms >= 0
        assert approach_summary.average_cost_usd is not None

        assert all(
            run.approach == approach_name
            for run in approach_summary.runs
        )

    # Verify all executions were persisted.
    for run in summary.runs:
        assert store.get_run(run.run_id) is not None
        assert run.sweep_id == sweep.id




def test_sweep_rejects_budget_exceeded_without_confirmation(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    store = SQLiteStore(tmp_path / "workbench.db")
    runner = BenchmarkRunner(store, PricingEngine(config_path))

    sweep = Sweep()
    store.save_sweep(sweep)

    task = Task(
        id="budget-001",
        category="factual_qa",
        question="Explain Python",
        reference_answer="A programming language",
    )

    with pytest.raises(ValueError, match="exceeds budget"):
        runner.run_sweep(
            tasks=[task],
            approaches=[DirectApproach()],
            provider=MockProvider(),
            provider_name="mock",
            model="mock-model",
            params=ModelParams(),
            repeats=1,
            sweep_id=sweep.id,
            max_budget_usd=0.000000001,
        )

    assert store.list_runs(sweep_id=sweep.id) == []


def test_sweep_stops_after_actual_budget_is_reached(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    store = SQLiteStore(tmp_path / "workbench.db")
    runner = BenchmarkRunner(store, PricingEngine(config_path))

    sweep = Sweep()
    store.save_sweep(sweep)

    task = Task(
        id="budget-002",
        category="factual_qa",
        question="Explain Python",
        reference_answer="A programming language",
    )

    summary = runner.run_sweep(
        tasks=[task],
        approaches=[DirectApproach()],
        provider=MockProvider(),
        provider_name="mock",
        model="mock-model",
        params=ModelParams(),
        repeats=3,
        sweep_id=sweep.id,
        max_budget_usd=0.000000001,
        confirm_over_budget=True,
    )

    assert len(summary.runs) == 1
    assert summary.stopped_early is True
    assert summary.actual_cost_usd > 0

    saved_sweep = store.get_sweep(sweep.id)
    assert saved_sweep.actual_cost == summary.actual_cost_usd


def test_sweep_estimates_cost_before_execution(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    runner = BenchmarkRunner(
        SQLiteStore(tmp_path / "workbench.db"),
        PricingEngine(config_path),
    )

    task = Task(
        id="budget-003",
        category="factual_qa",
        question="Explain Python",
        reference_answer="A programming language",
    )

    estimate = runner.estimate_sweep_cost(
        tasks=[task],
        approaches=[DirectApproach()],
        model="mock-model",
        params=ModelParams(),
        repeats=3,
    )

    assert estimate is not None
    assert estimate > 0


def test_runner_records_exact_match(tmp_path):
    config_path = tmp_path / "models.yaml"
    config_path.write_text(
        """
models:
  mock-model:
    provider: mock
    model_name: mock-model
    price_input_per_1m: 1.0
    price_output_per_1m: 2.0
""",
        encoding="utf-8",
    )

    store = SQLiteStore(tmp_path / "workbench.db")
    runner = BenchmarkRunner(store, PricingEngine(config_path))

    task = Task(
        id="quality-001",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )

    result = runner.run_task(
        task=task,
        approach=DirectApproach(),
        provider=MockProvider(),
        provider_name="mock",
        model="mock-model",
        params=ModelParams(),
    )

    assert result.exact_match is not None
    assert result.quality_score is None
    assert result.judge_input_tokens == 0




