"""SQLite history of benchmark runs."""

import hashlib
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from benchmark.evaluator import TaskResult
from benchmark.models import BenchmarkTask

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id         INTEGER PRIMARY KEY,
    agent      TEXT NOT NULL,
    task_hash  TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS results (
    run_id         INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    task_id        TEXT NOT NULL,
    category       TEXT NOT NULL,
    held_out       INTEGER NOT NULL,
    answer_correct INTEGER NOT NULL,
    tools_correct  INTEGER NOT NULL,
    passed         INTEGER NOT NULL,
    answer         TEXT,
    error          TEXT,
    tool_calls     INTEGER NOT NULL,
    duration_ms    REAL NOT NULL,
    PRIMARY KEY (run_id, task_id)
);
"""
COLUMNS = tuple(TaskResult.model_fields)  # fixed names from code, never user input


def hash_tasks(tasks: Iterable[BenchmarkTask]) -> str:
    """Fingerprint the task content, unaffected by file formatting or line endings."""
    digest = hashlib.sha256()
    for task in tasks:
        digest.update(task.model_dump_json().encode("utf-8"))
    return digest.hexdigest()[:12]


class RunStore:
    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as db:
            db.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        # sqlite3's own "with" commits but does not close, which locks files on Windows.
        with closing(sqlite3.connect(self._path, timeout=10)) as db:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA foreign_keys = ON")
            with db:  # commit on success, roll back on error
                yield db

    def save_run(self, agent: str, task_hash: str, results: list[TaskResult]) -> int:
        """Store a whole run in one transaction, or nothing at all."""
        if not results:
            raise ValueError("refusing to save an empty run")
        with self._connect() as db:
            run_id = db.execute(
                "INSERT INTO runs (agent, task_hash, created_at) VALUES (?, ?, ?)",
                (agent, task_hash, datetime.now(UTC).isoformat(timespec="seconds")),
            ).lastrowid
            marks = ", ".join("?" * (len(COLUMNS) + 1))
            db.executemany(
                f"INSERT INTO results (run_id, {', '.join(COLUMNS)}) VALUES ({marks})",
                [(run_id, *(getattr(r, c) for c in COLUMNS)) for r in results],
            )
        return run_id

    def list_runs(self) -> list[dict[str, Any]]:
        """Newest first, with totals calculated from the stored rows."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT runs.*, COUNT(*) AS total, SUM(passed) AS passed, "
                "SUM(answer_correct) AS answers_correct "
                "FROM runs JOIN results ON results.run_id = runs.id "
                "GROUP BY runs.id ORDER BY runs.id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_results(self, run_id: int) -> list[TaskResult]:
        with self._connect() as db:
            rows = db.execute(
                f"SELECT {', '.join(COLUMNS)} FROM results "
                "WHERE run_id = ? ORDER BY task_id",
                (run_id,),
            ).fetchall()
        return [TaskResult.model_validate(dict(row)) for row in rows]
