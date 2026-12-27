"""Tool interface, registry and per-task call tracing."""

import copy
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, ClassVar

from pydantic import BaseModel, ValidationError

from core.models import ToolCallRecord

logger = logging.getLogger("agentarena.tools")


class ToolError(Exception):
    """An expected failure, such as bad input. Its message is shown to agents."""


class ToolLimitExceeded(Exception):
    """The agent made more tool calls than one task allows."""


class Tool(ABC):
    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[BaseModel]]

    @abstractmethod
    def run(self, args: Any) -> BaseModel:
        """Execute with arguments already validated against input_model."""


class ToolSession:
    """The tools as seen during one task, with that task's own trace."""

    def __init__(self, tools: dict[str, Tool], max_calls: int) -> None:
        self._tools = tools
        self._max_calls = max_calls
        self._trace: list[ToolCallRecord] = []

    @property
    def trace(self) -> tuple[ToolCallRecord, ...]:
        return tuple(self._trace)

    def call(self, name: str, arguments: dict[str, Any]) -> ToolCallRecord:
        """Run a tool. Tool failures are returned as records, not raised."""
        if len(self._trace) >= self._max_calls:
            raise ToolLimitExceeded(f"limit of {self._max_calls} tool calls reached")

        start = time.perf_counter()
        output: Any = None
        error: str | None = None
        try:
            tool = self._tools.get(name)
            if tool is None:
                raise ToolError(f"unknown tool: {name}")
            args = tool.input_model.model_validate(arguments)
            output = tool.run(args).model_dump(mode="json")
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(map(str, e['loc'])) or 'input'}: {e['msg']}"
                for e in exc.errors()
            )
            error = f"invalid arguments: {problems}"
        except ToolError as exc:
            error = str(exc)
        except Exception:
            logger.exception("tool %r crashed", name)
            error = "internal tool error"

        record = ToolCallRecord(
            tool_name=name or "<empty>",
            arguments=copy.deepcopy(arguments) if isinstance(arguments, dict) else {},
            success=error is None,
            output=output,
            error=error,
            duration_ms=(time.perf_counter() - start) * 1000,
        )
        self._trace.append(record)
        logger.info("tool=%s success=%s error=%s", name, record.success, error)
        return record


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"tool already registered: {tool.name}")
        self._tools[tool.name] = tool

    def describe(self) -> list[dict[str, Any]]:
        """Names, descriptions and input schemas, for agents to read."""
        return [
            {
                "name": t.name,
                "description": t.description,
                "parameters": t.input_model.model_json_schema(),
            }
            for t in self._tools.values()
        ]

    def session(self, max_calls: int = 10) -> ToolSession:
        return ToolSession(dict(self._tools), max_calls)
