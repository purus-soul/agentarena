import pytest

from agents.base import Agent
from benchmark.evaluator import evaluate, is_correct
from benchmark.models import BenchmarkTask, TaskExecution
from benchmark.runner import run_task
from core.models import AgentResponse, TaskInput
from tools.calculator import Calculator
from tools.registry import ToolRegistry, ToolSession


def make_task(expected: dict, **changes: object) -> BenchmarkTask:
    data = {"task_id": "math-001", "category": "math", "difficulty": "easy",
            "prompt": "q", "expected": expected}
    return BenchmarkTask.model_validate(data | changes)


NUMBER = {"kind": "number", "value": 1200}


@pytest.mark.parametrize(
    "answer, correct",
    [("1200", True), ("It is 1,200.", True), ("1200 or 1300", False),
     ("12000", False), ("", False), (None, False)],
)
def test_number_grading(answer: str | None, correct: bool) -> None:
    assert is_correct(make_task(NUMBER).expected, answer) is correct


def test_text_needs_a_whole_word() -> None:
    expected = make_task({"kind": "text", "accepted": ["south"]}).expected
    assert is_correct(expected, "The South region")
    assert not is_correct(expected, "southern")


def test_required_tool_must_be_used() -> None:
    task = make_task(NUMBER, tools={"required": ["calculator"]})
    execution = TaskExecution(task_id="math-001", answer="1200", duration_ms=1)
    result = evaluate(task, execution)
    assert result.answer_correct and not result.tools_correct and not result.passed


class Crashing(Agent):
    name = "crashing"

    def run(self, task: TaskInput, tools: ToolSession) -> AgentResponse:
        raise RuntimeError("boom")


class Looping(Agent):
    name = "looping"

    def run(self, task: TaskInput, tools: ToolSession) -> AgentResponse:
        while True:
            tools.call("calculator", {"expression": "1"})


@pytest.mark.parametrize("agent", [Crashing(), Looping()], ids=lambda a: a.name)
def test_broken_agents_fail_the_task_not_the_run(agent: Agent) -> None:
    registry = ToolRegistry()
    registry.register(Calculator())
    task = make_task({"kind": "abstain"})
    result = evaluate(task, run_task(agent, registry, task))
    assert result.error and not result.passed
