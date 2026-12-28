import sqlite3
from pathlib import Path

import pytest

from benchmark.evaluator import TaskResult
from storage.database import RunStore


def result(task_id: str, passed: bool) -> TaskResult:
    return TaskResult(
        task_id=task_id, category="math", held_out=False, answer_correct=passed,
        tools_correct=True, passed=passed, answer=None, error=None,
        tool_calls=1, duration_ms=1.5,
    )


@pytest.fixture
def store(tmp_path: Path) -> RunStore:
    return RunStore(tmp_path / "nested" / "history.db")


def test_round_trip_and_totals(store: RunStore) -> None:
    saved = [result("math-001", True), result("math-002", False)]
    run_id = store.save_run("rules", "abc", saved)
    assert store.get_results(run_id) == saved
    (run,) = store.list_runs()
    assert (run["agent"], run["passed"], run["total"]) == ("rules", 1, 2)


def test_newest_run_comes_first(store: RunStore) -> None:
    first = store.save_run("baseline", "abc", [result("math-001", False)])
    second = store.save_run("rules", "abc", [result("math-001", True)])
    assert [r["id"] for r in store.list_runs()] == [second, first]


def test_failed_save_leaves_nothing_behind(store: RunStore) -> None:
    duplicate = [result("math-001", True)] * 2
    with pytest.raises(sqlite3.IntegrityError):
        store.save_run("rules", "abc", duplicate)
    assert store.list_runs() == []


def test_empty_run_is_rejected(store: RunStore) -> None:
    with pytest.raises(ValueError):
        store.save_run("rules", "abc", [])
