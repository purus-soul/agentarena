"""Deterministic grading of one execution against its answer key."""

import re

from benchmark.models import BenchmarkTask, ExpectedAnswer, TaskExecution
from core.models import StrictModel

NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?!\w|\.\d)")
THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}\b)")


class TaskResult(StrictModel):
    task_id: str
    category: str
    held_out: bool
    answer_correct: bool
    tools_correct: bool
    passed: bool
    answer: str | None
    error: str | None
    tool_calls: int
    duration_ms: float


def is_correct(expected: ExpectedAnswer, answer: str | None) -> bool:
    if expected.kind == "abstain":
        return answer is None
    if answer is None:
        return False
    if expected.kind == "number":
        # Exactly one distinct number, so listing many candidates cannot pass.
        found = {float(n) for n in NUMBER.findall(THOUSANDS.sub("", answer))}
        return len(found) == 1 and abs(found.pop() - expected.value) <= (
            expected.tolerance + 1e-9
        )
    text = answer.casefold()
    if expected.kind == "keywords":
        return all(word.casefold() in text for word in expected.all_of)
    return any(
        re.search(rf"\b{re.escape(option.casefold())}\b", text)
        for option in expected.accepted
    )


def evaluate(task: BenchmarkTask, execution: TaskExecution) -> TaskResult:
    called = {record.tool_name for record in execution.trace}
    succeeded = {record.tool_name for record in execution.trace if record.success}
    allowed = set(task.tools.required) | set(task.tools.optional)
    # Required tools must have worked, and nothing outside the policy was tried.
    tools_correct = set(task.tools.required) <= succeeded and called <= allowed
    # A crash is never a correct "I don't know".
    answer_correct = execution.error is None and is_correct(
        task.expected, execution.answer
    )
    # A refused lookup (unknown column, say) is still the right tool to have used.
    if task.expected.kind == "abstain":
        tools_correct = set(task.tools.required) <= called and called <= allowed
    return TaskResult(
        task_id=task.task_id,
        category=task.category,
        held_out=task.held_out,
        answer_correct=answer_correct,
        tools_correct=tools_correct,
        passed=answer_correct and tools_correct,
        answer=execution.answer,
        error=execution.error,
        tool_calls=len(execution.trace),
        duration_ms=execution.duration_ms,
    )
