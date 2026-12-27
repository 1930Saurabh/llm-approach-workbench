
import sqlite3

import pytest
from pydantic import ValidationError

from workbench.store.db import SQLiteStore
from workbench.store.models import RunResult, Sweep, Task

# -------------------------
# Pydantic model tests
# -------------------------

def test_task_creation():
    task = Task(
        id="task-001",
        category="factual_qa",
        question="What is Python?",
        reference_answer="A programming language",
    )

    assert task.id == "task-001"
    assert task.context_doc_ids == []


def test_run_result_creation():
    result = RunResult(
        task_id="task-001",
        approach="direct",
        provider="mock",
        model="mock-model",
        temperature=0.0,
        max_output_tokens=512,
    )

    assert result.input_tokens == 0
    assert result.output_tokens == 0
    assert result.cost_usd is None
    assert result.run_id


def test_run_result_rejects_invalid_quality():
    with pytest.raises(ValidationError):
        RunResult(
            task_id="task-001",
            approach="direct",
            provider="mock",
            model="mock-model",
            temperature=0.0,
            max_output_tokens=512,
            quality_score=1.5,
        )


def test_run_result_rejects_negative_tokens():
    with pytest.raises(ValidationError):
        RunResult(
            task_id="task-001",
            approach="direct",
            provider="mock",
            model="mock-model",
            temperature=0.0,
            max_output_tokens=512,
            input_tokens=-10,
        )


def test_sweep_creation():
    sweep = Sweep(
        config_snapshot={"approach": "direct"},
    )

    assert sweep.id
    assert sweep.actual_cost is None


def test_run_ids_are_unique():
    common = {
        "task_id": "task-001",
        "approach": "direct",
        "provider": "mock",
        "model": "mock-model",
        "temperature": 0.0,
        "max_output_tokens": 512,
    }

    first = RunResult(**common)
    second = RunResult(**common)

    assert first.run_id != second.run_id


# -------------------------
# SQLite store tests
# -------------------------

def make_run(sweep_id=None):
    return RunResult(
        sweep_id=sweep_id,
        task_id="task-001",
        approach="direct",
        provider="mock",
        model="mock-model",
        temperature=0.0,
        max_output_tokens=512,
        input_tokens=10,
        output_tokens=20,
    )


def test_database_initialization(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")

    assert store.db_path.exists()

    with sqlite3.connect(store.db_path) as connection:
        tables = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table'"
        ).fetchall()

    table_names = {row[0] for row in tables}

    assert "sweeps" in table_names
    assert "runs" in table_names


def test_save_and_retrieve_sweep(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")

    sweep = Sweep(
        config_snapshot={"approach": "direct"}
    )

    store.save_sweep(sweep)

    retrieved = store.get_sweep(sweep.id)

    assert retrieved is not None
    assert retrieved.id == sweep.id
    assert retrieved.config_snapshot == {"approach": "direct"}


def test_save_and_retrieve_run(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")

    result = make_run()

    store.save_run(result)

    retrieved = store.get_run(result.run_id)

    assert retrieved is not None
    assert retrieved.run_id == result.run_id
    assert retrieved.input_tokens == 10
    assert retrieved.output_tokens == 20


def test_multiple_runs_are_preserved(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")

    sweep = Sweep()
    store.save_sweep(sweep)

    first = make_run(sweep.id)
    second = make_run(sweep.id)

    store.save_run(first)
    store.save_run(second)

    results = store.list_runs(sweep.id)

    assert len(results) == 2
    assert len({run.run_id for run in results}) == 2


def test_duplicate_run_does_not_overwrite(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")

    result = make_run()
    store.save_run(result)

    modified = result.model_copy(
        update={"answer": "Modified answer"}
    )

    with pytest.raises(sqlite3.IntegrityError):
        store.save_run(modified)

    retrieved = store.get_run(result.run_id)

    assert retrieved is not None
    assert retrieved.answer == ""


def test_missing_records_return_none(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")

    assert store.get_sweep("missing") is None
    assert store.get_run("missing") is None


def test_run_requires_existing_sweep(tmp_path):
    store = SQLiteStore(tmp_path / "test.db")

    result = make_run("nonexistent-sweep")

    with pytest.raises(sqlite3.IntegrityError):
        store.save_run(result)
