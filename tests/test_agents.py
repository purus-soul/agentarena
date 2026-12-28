from pathlib import Path

import pytest

from agents.base import BaselineAgent
from agents.rules import RuleAgent, read_catalog, to_expression
from core.models import TaskInput
from tools.calculator import Calculator
from tools.csv_analyzer import CsvAnalyzer
from tools.document_search import DocumentSearch
from tools.registry import ToolRegistry

DATA = Path(__file__).resolve().parents[1] / "data"


@pytest.fixture(scope="module")
def registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(Calculator())
    registry.register(DocumentSearch(DATA / "documents"))
    registry.register(CsvAnalyzer(DATA / "datasets"))
    return registry


def ask(registry: ToolRegistry, prompt: str) -> str | None:
    agent = RuleAgent(read_catalog(registry.session(), ("employees", "sales")))
    return agent.run(TaskInput(prompt=prompt), registry.session()).answer


@pytest.mark.parametrize(
    "prompt, expression",
    [
        ("What is 6 plus 7?", "6 + 7"),
        ("What is 20% of 50?", "50 * 20 / 100"),
        ("Plan a 4-day trip", None),
    ],
)
def test_expression_extraction(prompt: str, expression: str | None) -> None:
    assert to_expression(prompt) == expression


@pytest.mark.parametrize(
    "prompt, answer",
    [
        ("What is 8 times 9?", "72"),
        ("What is the total units for the North region in sales?", "70"),
        ("What is the average years in the employee data for the Data team?", "3.3333"),
    ],
)
def test_answers(registry: ToolRegistry, prompt: str, answer: str) -> None:
    assert ask(registry, prompt) == answer


@pytest.mark.parametrize(
    "prompt",
    [
        "What is 5 divided by 0?",
        "What is the total units for the Moon region in sales?",
        "What is the total discount in the sales dataset?",
        "Who painted the office ceiling?",
    ],
)
def test_declines_when_unsure(registry: ToolRegistry, prompt: str) -> None:
    assert ask(registry, prompt) is None


def test_finds_a_document_passage(registry: ToolRegistry) -> None:
    assert "14 characters" in (ask(registry, "How long must passwords be?") or "")


def test_baseline_uses_no_tools(registry: ToolRegistry) -> None:
    session = registry.session()
    response = BaselineAgent().run(TaskInput(prompt="What is 1 + 1?"), session)
    assert response.answer is None and session.trace == ()
