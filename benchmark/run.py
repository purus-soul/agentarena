"""Command line entry point: python -m benchmark.run"""

import argparse
from pathlib import Path

from agents.base import BaselineAgent
from agents.ollama import OllamaAgent
from agents.rules import RuleAgent, read_catalog
from benchmark.evaluator import TaskResult
from benchmark.loader import load_tasks
from benchmark.runner import run_benchmark
from storage.database import RunStore, hash_tasks
from tools.calculator import Calculator
from tools.csv_analyzer import CsvAnalyzer
from tools.document_search import DocumentSearch
from tools.registry import ToolRegistry

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
DATABASE = ROOT / "reports" / "history.db"


def rate(results: list[TaskResult], field: str) -> str:
    return f"{sum(getattr(r, field) for r in results)}/{len(results)}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", help="also run this local Ollama model")
    model = parser.parse_args().model
    registry = ToolRegistry()
    registry.register(Calculator())
    registry.register(DocumentSearch(DATA / "documents"))
    registry.register(CsvAnalyzer(DATA / "datasets"))
    names = tuple(sorted(p.stem for p in (DATA / "datasets").glob("*.csv")))
    agents = [BaselineAgent(), RuleAgent(read_catalog(registry.session(), names))]
    if model:
        llm = OllamaAgent(model, registry.describe())
        llm.check()
        agents.append(llm)
    tasks = load_tasks(DATA / "tasks.json")
    store, task_hash = RunStore(DATABASE), hash_tasks(tasks)

    for agent in agents:
        results = run_benchmark(agent, registry, tasks)
        run_id = store.save_run(agent.name, task_hash, results)
        print(f"\n{agent.name}: passed {rate(results, 'passed')}, "
              f"answers {rate(results, 'answer_correct')} (saved as run {run_id})")
        for category in sorted({r.category for r in results}):
            group = [r for r in results if r.category == category]
            print(f"  {category:<16} {rate(group, 'passed')}")
        held = [r for r in results if r.held_out]
        print(f"  {'held out':<16} {rate(held, 'passed')}")


if __name__ == "__main__":
    main()
