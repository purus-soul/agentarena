"""Prove every answer key by deriving it from the data with the real tools."""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from benchmark.loader import load_tasks
from tools.calculator import Calculator
from tools.csv_analyzer import CsvAnalyzer
from tools.document_search import DocumentSearch
from tools.registry import ToolRegistry

DATA = Path(__file__).resolve().parents[1] / "data"
TASKS = load_tasks(DATA / "tasks.json")


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Calculator())
    registry.register(DocumentSearch(DATA / "documents"))
    registry.register(CsvAnalyzer(DATA / "datasets"))
    return registry


def calc(call: Callable, expression: str) -> float:
    return call("calculator", expression=expression).output["result"]


def table(call: Callable, dataset: str, operation: str, **extra: Any) -> Any:
    output = call("csv_analyzer", dataset=dataset, operation=operation, **extra).output
    return output["groups"] if "group_by" in extra else output["value"]


def sales(call: Callable, operation: str = "sum", **extra: Any) -> Any:
    if operation != "count":
        extra.setdefault("column", "units")
    return table(call, "sales", operation, **extra)


def where(column: str, value: str) -> dict[str, str]:
    return {"where_column": column, "where_equals": value}


def passage(query: str) -> Callable:
    """The best passage for a query, or None when nothing matches."""

    def solve(call: Callable) -> str | None:
        matches = call("document_search", query=query).output["matches"]
        return matches[0]["text"] if matches else None

    return solve


def router_revenue(call: Callable) -> float:
    units = sales(call, **where("product", "Router"))
    prices = sales(call, "max", column="unit_price", **where("product", "Router"))
    return calc(call, f"{units} * {prices}")


def failed(call: Callable, name: str, **arguments: Any) -> None:
    assert not call(name, **arguments).success


SOLUTIONS: dict[str, Callable] = {
    "math-001": lambda c: calc(c, "47 + 68"),
    "math-002": lambda c: calc(c, "144 / 12"),
    "math-003": lambda c: calc(c, "(23 + 19) * 7 - 5"),
    "math-004": lambda c: calc(c, "2480 * 15 / 100"),
    "math-005": lambda c: calc(c, "9876 % 37"),
    "math-006": lambda c: calc(c, "1.08 ** 5"),
    "retrieval-001": passage("annual leave days per year"),
    "retrieval-002": passage("minimum password length characters"),
    "retrieval-003": passage("flights booked class"),
    "retrieval-004": passage("monitor request approval"),
    "retrieval-005": passage("lost device reported hours"),
    "retrieval-006": passage("remote access"),
    "data_analysis-001": lambda c: sales(c, "count"),
    "data_analysis-002": lambda c: sales(c),
    "data_analysis-003": lambda c: sales(c, **where("region", "South")),
    "data_analysis-004": lambda c: sales(c, "max"),
    "data_analysis-005": lambda c: table(c, "employees", "count", **where("team", "Data")),
    "data_analysis-006": lambda c: max(
        (g := sales(c, group_by="region")), key=g.get
    ),
    "tool_selection-001": passage("sick leave days"),
    "tool_selection-002": lambda c: table(c, "employees", "max", column="years"),
    "tool_selection-003": passage("meal allowance"),
    "tool_selection-004": lambda c: table(
        c, "employees", "sum", column="laptop_budget", **where("team", "Platform")
    ),
    "tool_selection-005": passage("laptops replaced years"),
    "tool_selection-006": lambda c: calc(c, "312 * 47"),
    "multi_step-001": lambda c: calc(c, "600 * 4"),
    "multi_step-002": lambda c: calc(
        c, f"{sales(c, **where('month', 'Feb'))} - {sales(c, **where('month', 'Jan'))}"
    ),
    "multi_step-003": lambda c: calc(c, "18 + 10"),
    "multi_step-004": lambda c: calc(
        c, f"100 * {sales(c, **where('product', 'Sensor'))} / {sales(c)}"
    ),
    "multi_step-005": router_revenue,
    "multi_step-006": lambda c: calc(c, "18 + 5"),
    "error_handling-001": lambda c: failed(c, "calculator", expression="10 / 0"),
    "error_handling-002": passage("parental"),
    "error_handling-003": lambda c: failed(
        c, "csv_analyzer", dataset="sales", operation="sum", column="profit"
    ),
    "error_handling-004": lambda c: sales(c, **where("region", "Central")),
    "error_handling-005": lambda c: failed(
        c, "csv_analyzer", dataset="inventory", operation="describe"
    ),
    "error_handling-006": passage("chief executive"),
}


def test_every_task_has_a_reference_solution() -> None:
    assert {t.task_id for t in TASKS} == set(SOLUTIONS)
    assert len(TASKS) >= 30


@pytest.mark.parametrize("task", TASKS, ids=lambda t: t.task_id)
def test_answer_key_matches_data(registry: ToolRegistry, task: Any) -> None:
    session = registry.session()
    answer = SOLUTIONS[task.task_id](
        lambda name, **arguments: session.call(name, arguments)
    )
    expected = task.expected
    if expected.kind == "abstain":
        assert answer is None
    elif expected.kind == "keywords":
        assert all(word.lower() in answer.lower() for word in expected.all_of)
    elif expected.kind == "text":
        assert any(word.lower() in answer.lower() for word in expected.accepted)
    elif isinstance(answer, str):  # a number stated inside a passage
        assert f"{expected.value:g}" in answer.split()
    else:
        assert answer == pytest.approx(expected.value, abs=expected.tolerance)


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    first = json.loads((DATA / "tasks.json").read_text(encoding="utf-8"))[0]
    path = tmp_path / "tasks.json"
    path.write_text(json.dumps([first, first]), encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_tasks(path)
