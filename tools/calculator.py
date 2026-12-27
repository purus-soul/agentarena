"""Arithmetic evaluator that walks the syntax tree instead of using eval()."""

import ast
import math
import operator
from collections.abc import Callable

from pydantic import BaseModel, Field

from core.models import StrictModel
from tools.registry import Tool, ToolError

BINARY: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


class CalculatorInput(StrictModel):
    expression: str = Field(
        min_length=1,
        max_length=200,
        description="Arithmetic using numbers, + - * / // % ** and parentheses",
    )


class CalculatorOutput(StrictModel):
    result: float


def _evaluate(node: ast.expr) -> float:
    # Every number becomes a float, so huge powers overflow at once
    # instead of building an enormous integer that freezes the machine.
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        value = float(node.value)
    elif isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        value = BINARY[type(node.op)](_evaluate(node.left), _evaluate(node.right))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        value = UNARY[type(node.op)](_evaluate(node.operand))
    else:
        raise ToolError("only numbers and arithmetic operators are allowed")

    if isinstance(value, complex) or not math.isfinite(value):
        raise ToolError("result is not a finite real number")
    return value


class Calculator(Tool):
    name = "calculator"
    description = "Evaluate one arithmetic expression."
    input_model = CalculatorInput

    def run(self, args: CalculatorInput) -> BaseModel:
        try:
            tree = ast.parse(args.expression.strip(), mode="eval")
            return CalculatorOutput(result=_evaluate(tree.body))
        except (SyntaxError, ValueError):
            raise ToolError("invalid expression") from None
        except ZeroDivisionError:
            raise ToolError("division by zero") from None
        except OverflowError:
            raise ToolError("number too large") from None
