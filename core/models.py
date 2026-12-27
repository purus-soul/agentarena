"""Data types shared by agents, tools and the benchmark."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base class: reject unknown fields and block attribute reassignment."""

    model_config = ConfigDict(extra="forbid", frozen=True)


class TaskInput(StrictModel):
    """Everything an agent is allowed to see about a task.

    There is deliberately no task ID: an agent could use it to look up
    a memorised answer.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    prompt: str = Field(min_length=1)


class AgentResponse(StrictModel):
    """What an agent returns. ``None`` means it declined to answer."""

    answer: str | None


class ToolCallRecord(StrictModel):
    """One tool call, as observed by the tool registry."""

    tool_name: str = Field(min_length=1)
    arguments: dict[str, Any]
    success: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = Field(ge=0)

    @model_validator(mode="after")
    def _error_matches_success(self) -> "ToolCallRecord":
        if self.success and self.error is not None:
            raise ValueError("a successful call cannot carry an error")
        if not self.success and not self.error:
            raise ValueError("a failed call must explain the error")
        return self
