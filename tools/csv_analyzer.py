"""Fixed, read-only calculations over the CSV files in one folder."""

import math
from enum import StrEnum
from pathlib import Path

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator

from core.models import StrictModel
from tools.registry import Tool, ToolError

MAX_FILE_BYTES = 1_000_000
MAX_GROUPS = 50


class Operation(StrEnum):
    DESCRIBE = "describe"
    COUNT = "count"
    SUM = "sum"
    MEAN = "mean"
    MIN = "min"
    MAX = "max"


class CsvInput(StrictModel):
    dataset: str = Field(min_length=1, description="Dataset name, without .csv")
    operation: Operation
    column: str | None = Field(default=None, description="Needed for sum, mean, min, max")
    group_by: str | None = None
    where_column: str | None = Field(default=None, description="Keep rows where this column")
    where_equals: str | None = Field(default=None, description="equals this value")

    @model_validator(mode="after")
    def _arguments_fit_together(self) -> "CsvInput":
        if (self.where_column is None) != (self.where_equals is None):
            raise ValueError("where_column and where_equals must be given together")
        if self.operation not in (Operation.COUNT, Operation.DESCRIBE) and not self.column:
            raise ValueError(f"{self.operation} needs a column")
        if self.operation is Operation.DESCRIBE and (
            self.column or self.group_by or self.where_column
        ):
            raise ValueError("describe takes only a dataset")
        if self.operation is Operation.COUNT and self.column:
            raise ValueError("count counts rows and takes no column")
        return self


class CsvOutput(StrictModel):
    rows_matched: int
    columns: tuple[str, ...] = ()
    value: float | None = None
    groups: dict[str, float | None] | None = None


def load_datasets(root: Path) -> dict[str, pd.DataFrame]:
    """Read every CSV once. Bad data fails here, not halfway through a run."""
    if not root.is_dir():
        raise ValueError(f"data folder not found: {root}")
    base = root.resolve()
    datasets: dict[str, pd.DataFrame] = {}
    for path in sorted(base.glob("*.csv")):
        if not path.resolve().is_relative_to(base):  # link pointing elsewhere
            continue
        if path.stat().st_size > MAX_FILE_BYTES:
            raise ValueError(f"dataset too large: {path.name}")
        frame = pd.read_csv(path, encoding="utf-8-sig", skipinitialspace=True)
        frame.columns = frame.columns.str.strip()
        if np.isinf(frame.select_dtypes("number").to_numpy(dtype=float)).any():
            raise ValueError(f"infinite value in: {path.name}")
        datasets[path.stem] = frame
    if not datasets:
        raise ValueError(f"no CSV files in: {root}")
    return datasets


def _column(frame: pd.DataFrame, name: str) -> pd.Series:
    if name not in frame.columns:
        raise ToolError(f"unknown column: {name}. Available: {', '.join(frame.columns)}")
    return frame[name]


def _filter(frame: pd.DataFrame, name: str, wanted: str) -> pd.DataFrame:
    column = _column(frame, name)
    if pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column):
        try:
            return frame[column == float(wanted)]
        except ValueError:
            raise ToolError(f"column {name} is numeric, got: {wanted}") from None
    text = column.astype(str).str.strip().str.casefold()
    return frame[column.notna() & (text == wanted.strip().casefold())]


def _calculate(frame: pd.DataFrame, args: CsvInput) -> float | None:
    """Return None when there is nothing to calculate, never a misleading 0."""
    if args.operation is Operation.COUNT:
        return float(len(frame))
    values = frame[args.column].dropna()
    if values.empty:
        return None
    result = float(values.agg(args.operation.value))
    if not math.isfinite(result):
        raise ToolError("result is too large")
    return result


class CsvAnalyzer(Tool):
    name = "csv_analyzer"
    input_model = CsvInput

    def __init__(self, root: Path) -> None:
        self._datasets = load_datasets(root)
        self.description = (
            "Summarise a local CSV dataset. Use operation 'describe' to see its "
            f"columns. Datasets: {', '.join(self._datasets)}."
        )

    def run(self, args: CsvInput) -> BaseModel:
        frame = self._datasets.get(args.dataset)
        if frame is None:
            raise ToolError(f"unknown dataset: {args.dataset}")
        if args.operation is Operation.DESCRIBE:
            return CsvOutput(rows_matched=len(frame), columns=tuple(frame.columns))

        if args.where_column is not None:
            frame = _filter(frame, args.where_column, args.where_equals)
        if args.column is not None:
            column = _column(frame, args.column)
            numeric = pd.api.types.is_numeric_dtype(column)
            if not numeric or pd.api.types.is_bool_dtype(column):
                raise ToolError(f"column is not numeric: {args.column}")

        if args.group_by is None:
            return CsvOutput(rows_matched=len(frame), value=_calculate(frame, args))

        keys = _column(frame, args.group_by).astype(object).fillna("(missing)").astype(str)
        if keys.nunique() > MAX_GROUPS:
            raise ToolError(f"too many groups (limit {MAX_GROUPS})")
        groups = {str(k): _calculate(part, args) for k, part in frame.groupby(keys)}
        return CsvOutput(rows_matched=len(frame), groups=groups)
