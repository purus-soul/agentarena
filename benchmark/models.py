"""Benchmark task definitions and execution records."""

from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from core.models import StrictModel, TaskInput, ToolCallRecord


class Category(StrEnum):
    MATH = "math"
    RETRIEVAL = "retrieval"
    DATA_ANALYSIS = "data_analysis"
    TOOL_SELECTION = "tool_selection"
    MULTI_STEP = "multi_step"
    ERROR_HANDLING = "error_handling"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class NumberAnswer(StrictModel):
    kind: Literal["number"]
    value: float = Field(allow_inf_nan=False)
    tolerance: float = Field(default=1e-6, ge=0, allow_inf_nan=False)


class TextAnswer(StrictModel):
    kind: Literal["text"]
    accepted: tuple[str, ...] = Field(min_length=1)


class KeywordAnswer(StrictModel):
    kind: Literal["keywords"]
    all_of: tuple[str, ...] = Field(min_length=1)


class AbstainAnswer(StrictModel):
    """The correct behaviour is to give no answer."""

    kind: Literal["abstain"]


ExpectedAnswer = Annotated[
    NumberAnswer | TextAnswer | KeywordAnswer | AbstainAnswer,
    Field(discriminator="kind"),
]


class ToolPolicy(StrictModel):
    """Tools a task needs or tolerates. Any other tool is unnecessary."""

    required: tuple[str, ...] = ()
    optional: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _no_overlap(self) -> "ToolPolicy":
        overlap = set(self.required) & set(self.optional)
        if overlap:
            raise ValueError(f"tools both required and optional: {sorted(overlap)}")
        return self


class ArgumentExpectation(StrictModel):
    tool_name: str
    arguments: dict[str, Any]


class BenchmarkTask(StrictModel):
    """A full task, including the answer key. Agents never receive this."""

    task_id: str = Field(pattern=r"^[a-z_]+-\d{3}$")
    category: Category
    difficulty: Difficulty
    prompt: str = Field(min_length=1)
    expected: ExpectedAnswer
    tools: ToolPolicy = ToolPolicy()
    expected_arguments: tuple[ArgumentExpectation, ...] = ()
    held_out: bool = False

    @model_validator(mode="after")
    def _arguments_refer_to_listed_tools(self) -> "BenchmarkTask":
        listed = set(self.tools.required) | set(self.tools.optional)
        for item in self.expected_arguments:
            if item.tool_name not in listed:
                raise ValueError(f"arguments given for unlisted tool: {item.tool_name}")
        return self

    def to_task_input(self) -> TaskInput:
        """Strip the answer key before handing the task to an agent."""
        return TaskInput(prompt=self.prompt)


class TaskExecution(StrictModel):
    """What happened when one agent ran one task. Built by the runner."""

    task_id: str
    answer: str | None
    trace: tuple[ToolCallRecord, ...] = ()
    duration_ms: float = Field(ge=0)
    error: str | None = None
