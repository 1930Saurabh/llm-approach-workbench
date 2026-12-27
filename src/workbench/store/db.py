
import sqlite3
from pathlib import Path

from workbench.store.models import RunResult, Sweep


class SQLiteStore:
    """Persistent storage for benchmark sweeps and run results."""

    def __init__(self, db_path: str | Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        """Create database tables if they do not exist."""

        with self._connect() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS sweeps (
                    id TEXT PRIMARY KEY,
                    data_json TEXT NOT NULL
                )
                """
            )

            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    sweep_id TEXT,
                    task_id TEXT NOT NULL,
                    approach TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    model TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    data_json TEXT NOT NULL,
                    FOREIGN KEY (sweep_id) REFERENCES sweeps(id)
                )
                """
            )

            connection.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_runs_sweep_id
                ON runs(sweep_id)
                """
            )

    def save_sweep(self, sweep: Sweep) -> None:
        """Insert a new sweep. Never overwrite an existing sweep."""

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO sweeps (id, data_json)
                VALUES (?, ?)
                """,
                (sweep.id, sweep.model_dump_json()),
            )

    def save_run(self, result: RunResult) -> None:
        """Insert one run result without overwriting previous records."""

        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO runs (
                    run_id,
                    sweep_id,
                    task_id,
                    approach,
                    provider,
                    model,
                    created_at,
                    data_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    result.run_id,
                    result.sweep_id,
                    result.task_id,
                    result.approach,
                    result.provider,
                    result.model,
                    result.created_at.isoformat(),
                    result.model_dump_json(),
                ),
            )

    def get_sweep(self, sweep_id: str) -> Sweep | None:
        """Retrieve a sweep by its ID."""

        with self._connect() as connection:
            row = connection.execute(
                "SELECT data_json FROM sweeps WHERE id = ?",
                (sweep_id,),
            ).fetchone()

        if row is None:
            return None

        return Sweep.model_validate_json(row["data_json"])

    def get_run(self, run_id: str) -> RunResult | None:
        """Retrieve one run by its ID."""

        with self._connect() as connection:
            row = connection.execute(
                "SELECT data_json FROM runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()

        if row is None:
            return None

        return RunResult.model_validate_json(row["data_json"])

    def list_runs(self, sweep_id: str | None = None) -> list[RunResult]:
        """Retrieve all runs or only runs belonging to one sweep."""

        with self._connect() as connection:
            if sweep_id is None:
                rows = connection.execute(
                    "SELECT data_json FROM runs ORDER BY created_at"
                ).fetchall()
            else:
                rows = connection.execute(
                    """
                    SELECT data_json FROM runs
                    WHERE sweep_id = ?
                    ORDER BY created_at
                    """,
                    (sweep_id,),
                ).fetchall()

        return [
            RunResult.model_validate_json(row["data_json"])
            for row in rows
        ]
  
    

    def update_sweep(self, sweep: Sweep) -> None:
        """Update an existing sweep."""

        with self._connect() as connection:
            cursor = connection.execute(
                """
                UPDATE sweeps
                SET data_json = ?
                WHERE id = ?
                """,
                (sweep.model_dump_json(), sweep.id),
            )

            if cursor.rowcount == 0:
                raise KeyError(f"Sweep not found: {sweep.id}")


