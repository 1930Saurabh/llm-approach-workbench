
import json
from collections import Counter
from pathlib import Path

from workbench.store.models import Task

DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "benchmark"
    / "tasks.json"
)


def load_tasks() -> list[Task]:
    with DATASET_PATH.open(encoding="utf-8") as file:
        raw_tasks = json.load(file)

    return [Task.model_validate(item) for item in raw_tasks]


def test_dataset_contains_30_tasks():
    tasks = load_tasks()

    assert len(tasks) == 30


def test_dataset_has_balanced_categories():
    tasks = load_tasks()
    counts = Counter(task.category for task in tasks)

    assert counts == {
        "factual_qa": 10,
        "reasoning": 10,
        "tool_needed": 10,
    }


def test_task_ids_are_unique():
    tasks = load_tasks()
    task_ids = [task.id for task in tasks]

    assert len(task_ids) == len(set(task_ids))


def test_all_tasks_have_questions_and_reference_answers():
    tasks = load_tasks()

    for task in tasks:
        assert task.question.strip()
        assert task.reference_answer.strip()


def test_all_tasks_match_task_schema():
    tasks = load_tasks()

    assert all(isinstance(task, Task) for task in tasks)


def test_dataset_contains_only_supported_categories():
    tasks = load_tasks()
    supported = {"factual_qa", "reasoning", "tool_needed"}

    assert all(task.category in supported for task in tasks)


def test_dataset_file_is_valid_json():
    with DATASET_PATH.open(encoding="utf-8") as file:
        data = json.load(file)

    assert isinstance(data, list)
