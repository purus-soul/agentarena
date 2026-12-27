import pytest

from tools.calculator import Calculator
from tools.registry import ToolLimitExceeded, ToolRegistry


@pytest.fixture
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Calculator())
    return registry


@pytest.mark.parametrize(
    "expression, expected",
    [("2 + 3 * 4", 14), ("(10 - 4) / 3", 2), ("-2 ** 2", -4), ("17 % 5", 2)],
)
def test_valid_expressions(registry: ToolRegistry, expression: str, expected: float) -> None:
    record = registry.session().call("calculator", {"expression": expression})
    assert record.success
    assert record.output["result"] == pytest.approx(expected)


@pytest.mark.parametrize(
    "expression",
    [
        "__import__('os').system('dir')",
        "(1).__class__",
        "True + 1",
        "1/0",
        "9**9**9",
        "(-8) ** (1/3)",
        "1e999",
        "2 +",
        "1" * 201,
    ],
)
def test_bad_expressions_fail_safely(registry: ToolRegistry, expression: str) -> None:
    record = registry.session().call("calculator", {"expression": expression})
    assert not record.success
    assert record.error


@pytest.mark.parametrize("arguments", [{}, {"expression": 5}, {"expression": "1", "x": 1}, None])
def test_invalid_arguments_are_recorded(registry: ToolRegistry, arguments: object) -> None:
    session = registry.session()
    assert not session.call("calculator", arguments).success  # type: ignore[arg-type]
    assert len(session.trace) == 1


def test_unknown_tool_is_recorded(registry: ToolRegistry) -> None:
    assert registry.session().call("shell", {}).error == "unknown tool: shell"


def test_duplicate_registration_is_rejected(registry: ToolRegistry) -> None:
    with pytest.raises(ValueError):
        registry.register(Calculator())


def test_call_limit(registry: ToolRegistry) -> None:
    session = registry.session(max_calls=1)
    session.call("calculator", {"expression": "1"})
    with pytest.raises(ToolLimitExceeded):
        session.call("calculator", {"expression": "2"})


def test_sessions_and_arguments_are_isolated(registry: ToolRegistry) -> None:
    first, second = registry.session(), registry.session()
    arguments = {"expression": "1 + 1"}
    first.call("calculator", arguments)
    arguments["expression"] = "changed"
    assert first.trace[0].arguments == {"expression": "1 + 1"}
    assert second.trace == ()
