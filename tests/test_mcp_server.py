
import json

import pytest

from workbench.mcp_server import (
    create_mcp_server,
    get_sweep_results,
    list_approaches,
    run_benchmark,
)
from workbench.store.models import RunResult, Sweep


class FakeApproach:
    name = "direct"

    def build_messages(self, task):
        return [{"role": "user", "content": task.question}]


class FakeProvider:
    def complete(self, messages, params):
        raise NotImplementedError


class FakeStore:
    def __init__(self):
        self.sweep = Sweep(id="sweep-1")
        self.runs = [
            RunResult(
                sweep_id="sweep-1",
                task_id="task-1",
                approach="direct",
                provider="groq",
                model="test-model",
                temperature=0,
                max_output_tokens=100,
                answer="Test answer",
            )
        ]

    def get_sweep(self, sweep_id):
        return self.sweep if sweep_id == "sweep-1" else None

    def list_runs(self, sweep_id=None):
        return [
            run for run in self.runs
            if run.sweep_id == sweep_id
        ]


class FakeRunner:
    def __init__(self):
        self.store = FakeStore()
        self.called = False

    def run_sweep(self, **kwargs):
        self.called = True
        return type(
            "Summary",
            (),
            {
                "runs": [],
                "approach_summaries": {},
                "estimated_cost_usd": None,
                "actual_cost_usd": 0,
                "actual_judge_cost_usd": 0,
                "stopped_early": False,
            },
        )()


@pytest.fixture
def setup():
    runner = FakeRunner()
    provider = FakeProvider()
    providers = {"groq": (provider, "test-model")}
    approaches = {"direct": FakeApproach()}

    return runner, providers, approaches


def test_list_approaches(setup):
    _, _, approaches = setup

    result = json.loads(list_approaches(approaches))

    assert result[0]["name"] == "direct"


def test_run_benchmark_uses_existing_runner(setup):
    runner, providers, approaches = setup

    run_benchmark(
        runner=runner,
        providers=providers,
        approaches=approaches,
        tasks=[
            {
                "id": "task-1",
                "category": "factual_qa",
                "question": "What is Python?",
                "reference_answer": "A programming language.",
            }
        ],
        approach_names=["direct"],
    )

    assert runner.called is True

    
def test_run_benchmark_rejects_unknown_provider(setup):
    runner, providers, approaches = setup

    with pytest.raises(ValueError, match="Provider is not configured"):
        run_benchmark(
            runner,
            providers,
            approaches,
            tasks=[],
            approach_names=["direct"],
            provider_name="missing",
        )


def test_run_benchmark_rejects_unknown_approach(setup):
    runner, providers, approaches = setup

    with pytest.raises(ValueError, match="Unknown approaches"):
        run_benchmark(
            runner,
            providers,
            approaches,
            tasks=[],
            approach_names=["missing"],
        )


def test_get_sweep_results(setup):
    runner, _, _ = setup

    result = json.loads(
        get_sweep_results(runner, "sweep-1")
    )

    assert result["sweep"]["id"] == "sweep-1"
    assert len(result["runs"]) == 1


def test_get_sweep_results_rejects_unknown_id(setup):
    runner, _, _ = setup

    with pytest.raises(ValueError, match="Sweep not found"):
        get_sweep_results(runner, "missing")


def test_create_mcp_server(setup):
    runner, providers, approaches = setup

    server = create_mcp_server(
        runner=runner,
        providers=providers,
        approaches=approaches,
    )

    assert server is not None
