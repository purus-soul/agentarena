from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from benchmark.evaluator import TaskResult
from storage.database import RunStore

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def test_empty_then_populated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    database = tmp_path / "history.db"
    monkeypatch.setenv("AGENTARENA_DB", str(database))
    app = AppTest.from_file(APP, default_timeout=30).run()
    assert not app.exception and app.info

    RunStore(database).save_run("rules", "abc", [TaskResult(
        task_id="math-001", category="math", held_out=False, answer_correct=False,
        tools_correct=True, passed=False, answer=None, error=None,
        tool_calls=0, duration_ms=1.0,
    )])
    app.run()
    assert not app.exception and app.metric[0].value == "0/1 passed"
