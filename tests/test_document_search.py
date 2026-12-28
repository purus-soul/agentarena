from pathlib import Path

import pytest

from tools.document_search import DocumentSearch
from tools.registry import ToolRegistry


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "leave.md").write_text(
        "Annual leave is 20 days.\n\nSick leave is 10 days.", encoding="utf-8"
    )
    (tmp_path / "travel.txt").write_text(
        "Travel claims are due within 30 days.", encoding="utf-8"
    )
    (tmp_path / "notes.log").write_text("zebra", encoding="utf-8")
    return tmp_path


def search(folder: Path, **arguments: object):
    registry = ToolRegistry()
    registry.register(DocumentSearch(folder))
    return registry.session().call("document_search", arguments)


def test_best_passage_comes_first(folder: Path) -> None:
    record = search(folder, query="How many sick leave days?")
    assert record.success
    top = record.output["matches"][0]
    assert (top["source"], top["text"]) == ("leave.md", "Sick leave is 10 days.")


def test_top_k_limits_results(folder: Path) -> None:
    assert len(search(folder, query="days", top_k=2).output["matches"]) == 2


@pytest.mark.parametrize("query", ["pension", "zebra", "what is the policy"])
def test_no_match_is_a_successful_empty_result(folder: Path, query: str) -> None:
    record = search(folder, query=query)
    assert record.success
    assert record.output["matches"] == []


@pytest.mark.parametrize(
    "arguments",
    [{"query": ""}, {"query": "the of"}, {"query": "days", "top_k": 99},
     {"query": "days", "path": "../secrets"}],
)
def test_bad_arguments_fail_safely(folder: Path, arguments: dict[str, object]) -> None:
    assert not search(folder, **arguments).success


def test_missing_or_empty_folder_fails_at_startup(tmp_path: Path) -> None:
    for folder in (tmp_path / "missing", tmp_path):
        with pytest.raises(ValueError):
            DocumentSearch(folder)
