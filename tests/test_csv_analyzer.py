from pathlib import Path

import pytest

from tools.csv_analyzer import CsvAnalyzer
from tools.registry import ToolRegistry


@pytest.fixture
def folder(tmp_path: Path) -> Path:
    (tmp_path / "sales.csv").write_text(
        "region, units, note\nNorth, 10, a\nSouth, 5, b\nnorth, , c\n, 7, d\n",
        encoding="utf-8",
    )
    return tmp_path


def analyze(folder: Path, **arguments: object):
    registry = ToolRegistry()
    registry.register(CsvAnalyzer(folder))
    return registry.session().call("csv_analyzer", {"dataset": "sales"} | arguments)


def test_describe(folder: Path) -> None:
    output = analyze(folder, operation="describe").output
    assert output["columns"] == ["region", "units", "note"]
    assert output["rows_matched"] == 4


def test_sum_skips_missing_values(folder: Path) -> None:
    assert analyze(folder, operation="sum", column="units").output["value"] == 22


def test_filter_ignores_case(folder: Path) -> None:
    record = analyze(
        folder, operation="mean", column="units",
        where_column="region", where_equals="NORTH",
    )
    assert (record.output["rows_matched"], record.output["value"]) == (2, 10)


def test_grouping_keeps_missing_keys(folder: Path) -> None:
    groups = analyze(folder, operation="count", group_by="region").output["groups"]
    assert groups == {"(missing)": 1, "North": 1, "South": 1, "north": 1}


def test_no_matching_rows_is_not_zero(folder: Path) -> None:
    record = analyze(
        folder, operation="sum", column="units",
        where_column="region", where_equals="East",
    )
    assert record.success
    assert (record.output["rows_matched"], record.output["value"]) == (0, None)


@pytest.mark.parametrize(
    "arguments",
    [
        {"operation": "eval"},
        {"operation": "sum"},
        {"operation": "sum", "column": "note"},
        {"operation": "sum", "column": "price"},
        {"operation": "count", "where_column": "region"},
        {"operation": "count", "where_column": "units", "where_equals": "ten"},
        {"operation": "describe", "dataset": "../secrets"},
    ],
)
def test_bad_requests_fail_safely(folder: Path, arguments: dict[str, object]) -> None:
    record = analyze(folder, **arguments)
    assert not record.success
    assert record.error


def test_folder_without_csv_fails_at_startup(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        CsvAnalyzer(tmp_path)
