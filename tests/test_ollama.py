import json

import pytest

from agents.ollama import OllamaAgent
from core.models import TaskInput
from tools.calculator import Calculator
from tools.registry import ToolRegistry


def scripted(*replies: str):
    queue = iter(replies)
    return lambda path, body: {"message": {"content": next(queue)}}


def run(*replies: str):
    registry = ToolRegistry()
    registry.register(Calculator())
    agent = OllamaAgent("fake", [], scripted(*replies))
    return agent.run(TaskInput(prompt="What is 2 + 2?"), registry.session())


CALL = json.dumps(
    {"action": "tool", "tool": "calculator", "arguments": {"expression": "2+2"}}
)
DONE = json.dumps({"action": "answer", "answer": "4"})


def test_uses_a_tool_then_answers() -> None:
    assert run(CALL, DONE).answer == "4"


def test_recovers_from_a_malformed_reply() -> None:
    assert run("not json", DONE).answer == "4"


def test_stops_at_the_step_limit() -> None:
    with pytest.raises(RuntimeError):
        run(*[CALL] * 6)


def test_missing_model_is_reported() -> None:
    agent = OllamaAgent("absent", [], lambda path, body: {"models": []})
    with pytest.raises(RuntimeError, match="not installed"):
        agent.check()


def test_answer_step_requires_answer_field():
    import pytest
    from pydantic import ValidationError

    from agents.ollama import Step

    with pytest.raises(ValidationError):
        Step.model_validate_json('{"action": "answer"}')


def test_answer_step_requires_answer_field():
    import pytest
    from pydantic import ValidationError

    from agents.ollama import Step

    with pytest.raises(ValidationError):
        Step.model_validate_json('{"action": "answer"}')
