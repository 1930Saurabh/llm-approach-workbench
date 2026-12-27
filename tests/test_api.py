
from fastapi.testclient import TestClient

from workbench.api import create_app
from workbench.approaches.direct import DirectApproach
from workbench.runner import SweepSummary
from workbench.store.models import Sweep


class FakeStore:
    def __init__(self):
        self.sweeps = {}
        self.runs = {}

    def save_sweep(self, sweep):
        self.sweeps[sweep.id] = sweep

    def get_sweep(self, sweep_id):
        return self.sweeps.get(sweep_id)

    def list_runs(self, sweep_id=None):
        return self.runs.get(sweep_id, [])

    def update_sweep(self, sweep):
        self.sweeps[sweep.id] = sweep


class FakeRunner:
    def __init__(self):
        self.store = FakeStore()
        self.received_kwargs = None

    def run_sweep(self, **kwargs):
        self.received_kwargs = kwargs
        return SweepSummary(
            runs=[],
            approach_summaries={},
            estimated_cost_usd=0.0,
            actual_cost_usd=0.0,
        )


def create_test_client(judge_provider=None, judge_model=None):
    runner = FakeRunner()

    app = create_app(
        runner=runner,
        providers={
            "groq": (object(), "mock-model"),
        },
        approaches={
            "direct": DirectApproach(),
        },
        judge_provider=judge_provider,
        judge_model=judge_model,
    )

    return TestClient(app), runner


def test_health_endpoint():
    client, _ = create_test_client()

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_create_sweep():
    client, runner = create_test_client()

    payload = {
        "tasks": [
            {
                "id": "task-1",
                "category": "factual",
                "question": "What is Python?",
                "reference_answer": "A programming language",
            }
        ],
        "approaches": ["direct"],
        "params": {
            "temperature": 0.0,
            "max_output_tokens": 100,
        },
        "repeats": 1,
    }

    response = client.post("/sweeps", json=payload)

    assert response.status_code == 200

    data = response.json()

    assert "sweep" in data
    assert "summary" in data
    assert data["sweep"]["id"] in runner.store.sweeps
    assert runner.received_kwargs["provider_name"] == "groq"
    assert runner.received_kwargs["model"] == "mock-model"


def test_create_sweep_rejects_unconfigured_provider():
    client, _ = create_test_client()

    payload = {
        "tasks": [
            {
                "id": "task-1",
                "category": "factual",
                "question": "What is Python?",
                "reference_answer": "A programming language",
            }
        ],
        "approaches": ["direct"],
        "provider": "openai",
    }

    response = client.post("/sweeps", json=payload)

    assert response.status_code == 503



def test_create_sweep_rejects_judge_when_not_configured():
    client, _ = create_test_client()

    payload = {
        "tasks": [
            {
                "id": "task-judge-missing",
                "category": "factual",
                "question": "What is Python?",
                "reference_answer": "A programming language",
            }
        ],
        "approaches": ["direct"],
        "use_judge": True,
    }

    response = client.post("/sweeps", json=payload)

    assert response.status_code == 503
    assert response.json()["detail"] == "Judge provider is not configured."


def test_create_sweep_forwards_judge_configuration():
    judge_provider = object()
    client, runner = create_test_client(
        judge_provider=judge_provider,
        judge_model="openai/gpt-oss-120b",
    )

    payload = {
        "tasks": [
            {
                "id": "task-judge-enabled",
                "category": "factual",
                "question": "What is Python?",
                "reference_answer": "A programming language",
            }
        ],
        "approaches": ["direct"],
        "use_judge": True,
    }

    response = client.post("/sweeps", json=payload)

    assert response.status_code == 200
    assert runner.received_kwargs["judge_provider"] is judge_provider
    assert runner.received_kwargs["judge_model"] == "openai/gpt-oss-120b"


def test_create_sweep_rejects_unknown_approach():
    client, _ = create_test_client()

    payload = {
        "tasks": [
            {
                "id": "task-1",
                "category": "factual",
                "question": "What is Python?",
                "reference_answer": "A programming language",
            }
        ],
        "approaches": ["unknown"],
    }

    response = client.post("/sweeps", json=payload)

    assert response.status_code == 400


def test_get_sweep():
    client, runner = create_test_client()

    sweep = Sweep(config_snapshot={"model": "mock-model"})
    runner.store.save_sweep(sweep)

    response = client.get(f"/sweeps/{sweep.id}")

    assert response.status_code == 200
    assert response.json()["sweep"]["id"] == sweep.id
    assert response.json()["runs"] == []


def test_get_unknown_sweep():
    client, _ = create_test_client()

    response = client.get("/sweeps/unknown-id")

    assert response.status_code == 404


def test_get_sweep_runs():
    client, runner = create_test_client()

    sweep = Sweep()
    runner.store.save_sweep(sweep)

    response = client.get(f"/sweeps/{sweep.id}/runs")

    assert response.status_code == 200
    assert response.json() == []
