"""The interface every benchmarked agent implements."""

from abc import ABC, abstractmethod
from typing import ClassVar

from core.models import AgentResponse, TaskInput
from tools.registry import ToolSession


class Agent(ABC):
    name: ClassVar[str]

    @abstractmethod
    def run(self, task: TaskInput, tools: ToolSession) -> AgentResponse:
        """Answer one task. Only the prompt and the tools are visible."""


class BaselineAgent(Agent):
    """Always declines. The score floor that any real agent has to beat."""

    name = "baseline"

    def run(self, task: TaskInput, tools: ToolSession) -> AgentResponse:
        return AgentResponse(answer=None)
