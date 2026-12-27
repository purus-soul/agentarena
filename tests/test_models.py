import pytest
from pydantic import ValidationError

from benchmark.models import BenchmarkTask, ToolPolicy
from core.models import TaskInput, ToolCallRecord


def make_task(**changes: object) -> BenchmarkTask:
    data: dict[str, object] = {
        "task_id": "math-001",
        "category": "math",
        "difficulty": "easy",
        "prompt": "What is 2 + 3?",
        "expected": {"kind": "number", "value": 5},
        "tools": {"optional": ["calculator"]},
    }
    return BenchmarkTask.model_validate(data | changes)


def test_agent_sees_only_the_prompt() -> None:
    assert make_task().to_task_input().model_dump() == {"prompt": "What is 2 + 3?"}


def test_task_input_rejects_answer_key() -> None:
    with pytest.raises(ValidationError):
        TaskInput.model_validate({"prompt": "hi", "expected": 5})


def test_blank_prompt_is_rejected() -> None:
    with pytest.raises(ValidationError):
        TaskInput(prompt="   ")


@pytest.mark.parametrize(
    "changes",
    [
        {"task_id": "Math 1"},
        {"expected": {"kind": "guess"}},
        {"expected": {"kind": "number", "value": float("nan")}},
        {"expected_arguments": [{"tool_name": "csv_analyzer", "arguments": {}}]},
    ],
)
def test_invalid_tasks_are_rejected(changes: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        make_task(**changes)


def test_tool_cannot_be_required_and_optional() -> None:
    with pytest.raises(ValidationError):
        ToolPolicy(required=("calculator",), optional=("calculator",))


@pytest.mark.parametrize("success, error", [(True, "boom"), (False, None)])
def test_record_success_and_error_must_agree(success: bool, error: str | None) -> None:
    with pytest.raises(ValidationError):
        ToolCallRecord(
            tool_name="calculator",
            arguments={},
            success=success,
            error=error,
            duration_ms=1.0,
        )
