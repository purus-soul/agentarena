"""Load the task file and refuse to run if it is inconsistent."""

from pathlib import Path

from pydantic import TypeAdapter

from benchmark.models import BenchmarkTask

KNOWN_TOOLS = frozenset({"calculator", "document_search", "csv_analyzer"})
_TASKS = TypeAdapter(tuple[BenchmarkTask, ...])


def load_tasks(path: Path) -> tuple[BenchmarkTask, ...]:
    tasks = _TASKS.validate_json(path.read_bytes())
    if not tasks:
        raise ValueError(f"no tasks in: {path}")
    seen: set[str] = set()
    for task in tasks:
        if task.task_id in seen:
            raise ValueError(f"duplicate task id: {task.task_id}")
        seen.add(task.task_id)
        unknown = set(task.tools.required + task.tools.optional) - KNOWN_TOOLS
        if unknown:
            raise ValueError(f"{task.task_id} names unknown tools: {sorted(unknown)}")
    return tasks
