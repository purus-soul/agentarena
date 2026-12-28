"""Command line entry point: python -m benchmark.run"""

from pathlib import Path

from agents.base import BaselineAgent
from agents.rules import RuleAgent, read_catalog
from benchmark.evaluator import TaskResult
from benchmark.loader import load_tasks
from benchmark.runner import run_benchmark
from tools.calculator import Calculator
from tools.csv_analyzer import CsvAnalyzer
from tools.document_search import DocumentSearch
from tools.registry import ToolRegistry

DATA = Path(__file__).resolve().parents[1] / "data"


def rate(results: list[TaskResult], field: str) -> str:
    return f"{sum(getattr(r, field) for r in results)}/{len(results)}"


def main() -> None:
    registry = ToolRegistry()
    registry.register(Calculator())
    registry.register(DocumentSearch(DATA / "documents"))
    registry.register(CsvAnalyzer(DATA / "datasets"))
    names = tuple(sorted(p.stem for p in (DATA / "datasets").glob("*.csv")))
    agents = [BaselineAgent(), RuleAgent(read_catalog(registry.session(), names))]
    tasks = load_tasks(DATA / "tasks.json")

    for agent in agents:
        results = run_benchmark(agent, registry, tasks)
        print(f"\n{agent.name}: passed {rate(results, 'passed')}, "
              f"answers {rate(results, 'answer_correct')}")
        for category in sorted({r.category for r in results}):
            group = [r for r in results if r.category == category]
            print(f"  {category:<16} {rate(group, 'passed')}")
        held = [r for r in results if r.held_out]
        print(f"  {'held out':<16} {rate(held, 'passed')}")


if __name__ == "__main__":
    main()
