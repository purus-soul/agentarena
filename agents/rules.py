"""A keyword-routing agent: predictable, free, and deliberately limited."""

import re
from typing import Any

from agents.base import Agent
from core.models import AgentResponse, TaskInput
from tools.document_search import tokenize
from tools.registry import ToolSession

NUMBER = r"(\d+(?:\.\d+)?)"
REWRITES = (
    (rf"remainder when {NUMBER} is divided by {NUMBER}", r"\1 % \2"),
    (rf"{NUMBER}% of {NUMBER}", r"\2 * \1 / 100"),
    (r"to the power of", "**"),
    (r"divided by", "/"),
    (r"multiplied by|\btimes\b", "*"),
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
)
HAS_OPERATION = re.compile(r"\d\s*\)?\s*(\*\*|[-+*/%])\s*\(?\s*\d")
EXPRESSION = re.compile(r"[\d(][\d\s.()+\-*/%]*[\d)]")
# Questions that need several steps. This agent declines instead of guessing.
UNSUPPORTED = re.compile(r"\b(more|than|percentage|revenue|which|average of)\b")
OPERATIONS = (
    (r"\b(total|sum)\b", "sum"),
    (r"\b(largest|highest|maximum)\b", "max"),
    (r"\b(smallest|lowest|minimum)\b", "min"),
    (r"\b(average|mean)\b", "mean"),
)
FILLER = {"the", "a", "each", "per", "which", "what", "one"}
MIN_COVERAGE = 0.4  # share of question words a passage must contain


def format_number(value: float) -> str:
    return str(int(value)) if value.is_integer() else str(round(value, 4))


def to_expression(prompt: str) -> str | None:
    text = prompt.lower().rstrip("?. ")
    for pattern, replacement in REWRITES:
        text = re.sub(pattern, replacement, text)
    for match in EXPRESSION.finditer(text):
        if HAS_OPERATION.search(match.group()):
            return match.group()
    return None


def _mentions(text: str, name: str) -> bool:
    return re.search(rf"\b{re.escape(name.replace('_', ' '))}\b", text) is not None


def read_catalog(
    tools: ToolSession, datasets: tuple[str, ...]
) -> dict[str, tuple[str, ...]]:
    """Read column names once, in a setup session that no task is scored on."""
    catalog = {}
    for name in datasets:
        record = tools.call("csv_analyzer", {"dataset": name, "operation": "describe"})
        if not record.success:
            raise ValueError(f"cannot describe dataset {name}: {record.error}")
        catalog[name] = tuple(record.output["columns"])
    return catalog


class RuleAgent(Agent):
    name = "rules"

    def __init__(self, catalog: dict[str, tuple[str, ...]]) -> None:
        self._catalog = catalog  # dataset name -> column names

    def run(self, task: TaskInput, tools: ToolSession) -> AgentResponse:
        expression = to_expression(task.prompt)
        if expression is not None:
            record = tools.call("calculator", {"expression": expression})
            value = record.output["result"] if record.success else None
            return AgentResponse(answer=None if value is None else format_number(value))

        text = task.prompt.lower()
        found = self._pick_dataset(text)
        if found is not None:
            return AgentResponse(answer=self._analyze(text, *found, tools))
        return AgentResponse(answer=self._search(task.prompt, tools))

    def _pick_dataset(self, text: str) -> tuple[str, tuple[str, ...]] | None:
        """A dataset is chosen only if its name, or two columns, are mentioned."""
        for name, columns in self._catalog.items():
            score = sum(_mentions(text, c) for c in columns)
            if re.search(rf"\b{name.rstrip('s')}s?\b", text):
                score += 2
            if score >= 2:
                return name, columns
        return None

    def _analyze(
        self, text: str, dataset: str, columns: tuple[str, ...], tools: ToolSession
    ) -> str | None:
        if UNSUPPORTED.search(text):
            return None
        request: dict[str, Any] = {"dataset": dataset}

        # "south region" means: keep rows where region equals South.
        for column in columns:
            match = re.search(rf"\b(\w+) {re.escape(column)}\b", text)
            if not match or match.group(1) in FILLER:
                continue
            values = tools.call(
                "csv_analyzer",
                {"dataset": dataset, "operation": "count", "group_by": column},
            )
            if not values.success:
                continue
            known = {v.lower(): v for v in values.output["groups"]}
            if match.group(1) not in known:
                return None  # asks about a value the data does not contain
            request |= {"where_column": column, "where_equals": known[match.group(1)]}
            break

        operation = next((op for p, op in OPERATIONS if re.search(p, text)), None)
        column = next((c for c in columns if _mentions(text, c)
                       and c != request.get("where_column")), None)
        counted = re.search(r"how many (\w+)", text)
        if counted and counted.group(1) in {"rows", dataset}:
            request["operation"] = "count"
        elif column and (operation or counted):
            request |= {"operation": operation or "sum", "column": column}
        else:
            return None

        record = tools.call("csv_analyzer", request)
        if not record.success or record.output["value"] is None:
            return None
        return format_number(record.output["value"])

    def _search(self, prompt: str, tools: ToolSession) -> str | None:
        record = tools.call("document_search", {"query": prompt, "top_k": 1})
        if not record.success or not record.output["matches"]:
            return None
        passage = record.output["matches"][0]["text"]
        words = set(tokenize(prompt))
        coverage = len(words & set(tokenize(passage))) / len(words)
        return passage if coverage >= MIN_COVERAGE else None
