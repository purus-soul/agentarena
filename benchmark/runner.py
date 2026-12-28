"""Run an agent over tasks. One failing task never stops the run."""

import logging
import time
from collections.abc import Iterable

from agents.base import Agent
from benchmark.evaluator import TaskResult, evaluate
from benchmark.models import BenchmarkTask, TaskExecution
from tools.registry import ToolLimitExceeded, ToolRegistry

logger = logging.getLogger("agentarena.runner")


def run_task(agent: Agent, registry: ToolRegistry, task: BenchmarkTask) -> TaskExecution:
    session = registry.session()
    answer: str | None = None
    error: str | None = None
    start = time.perf_counter()
    try:
        answer = agent.run(task.to_task_input(), session).answer
    except ToolLimitExceeded as exc:
        error = str(exc)
    except Exception as exc:
        logger.exception("agent %r crashed on %s", agent.name, task.task_id)
        error = f"agent crashed: {type(exc).__name__}"
    return TaskExecution(
        task_id=task.task_id,
        answer=answer,
        trace=session.trace,
        duration_ms=(time.perf_counter() - start) * 1000,
        error=error,
    )


def run_benchmark(
    agent: Agent, registry: ToolRegistry, tasks: Iterable[BenchmarkTask]
) -> list[TaskResult]:
    return [evaluate(task, run_task(agent, registry, task)) for task in tasks]
