"""Part B — three Python tools + their JSON schemas for the agent.

Each tool is a plain Python function plus an OpenAI-style schema describing it to
the model. The agent (see agent.py) reads a tool call from the model, dispatches to
the matching function here, and feeds the result back.
"""

from __future__ import annotations

import ast
import datetime as dt
import operator
from typing import Any, Callable

# ---------------------------------------------------------------------------
# calculator — SAFE arithmetic via AST, never raw eval().
# WHY not eval(): eval() executes ARBITRARY Python. A model (or a prompt-injected
# input) could run `__import__('os').system(...)`. We instead parse the expression
# to an AST and walk only a whitelist of numeric operations, so nothing else runs.
# ---------------------------------------------------------------------------
_ALLOWED_OPS: dict[type, Callable[..., Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.left), _eval_node(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPS:
        return _ALLOWED_OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("unsupported or unsafe expression")


def calculator(expression: str) -> float:
    """Evaluate a basic arithmetic expression safely (+, -, *, /, **, %)."""
    tree = ast.parse(expression, mode="eval")
    return round(_eval_node(tree.body), 6)


# ---------------------------------------------------------------------------
# unit_converter — a small factor table (everything via a common base unit).
# ---------------------------------------------------------------------------
# Each unit maps to (base_unit, factor_to_base).
_UNITS: dict[str, tuple[str, float]] = {
    "m": ("length", 1.0), "km": ("length", 1000.0), "mile": ("length", 1609.344),
    "miles": ("length", 1609.344), "ft": ("length", 0.3048), "cm": ("length", 0.01),
    "kg": ("mass", 1.0), "g": ("mass", 0.001), "lb": ("mass", 0.453592),
    "l": ("volume", 1.0), "ml": ("volume", 0.001), "gal": ("volume", 3.78541),
}


def unit_converter(value: float, from_unit: str, to_unit: str) -> float:
    """Convert a value between two units of the same dimension."""
    f, t = from_unit.lower(), to_unit.lower()
    if f not in _UNITS or t not in _UNITS:
        raise ValueError(f"unknown unit: {from_unit} or {to_unit}")
    if _UNITS[f][0] != _UNITS[t][0]:
        raise ValueError(f"incompatible dimensions: {from_unit} vs {to_unit}")
    return round(value * _UNITS[f][1] / _UNITS[t][1], 6)


# ---------------------------------------------------------------------------
# todays_date — grounds the model in the real current date (it has no clock).
# ---------------------------------------------------------------------------
def todays_date() -> str:
    """Return today's date as an ISO string (YYYY-MM-DD)."""
    return dt.date.today().isoformat()


# Dispatch table used by the agent loop.
REGISTRY: dict[str, Callable[..., Any]] = {
    "calculator": calculator,
    "unit_converter": unit_converter,
    "todays_date": todays_date,
}

# OpenAI-style tool schemas advertised to the model.
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "calculator",
            "description": "Evaluate a basic arithmetic expression, e.g. '0.175 * 2340'.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "arithmetic expression"}
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "unit_converter",
            "description": "Convert a value between units (length/mass/volume). "
                           "Units: m, km, mile(s), ft, cm, kg, g, lb, l, ml, gal.",
            "parameters": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "from_unit": {"type": "string"},
                    "to_unit": {"type": "string"},
                },
                "required": ["value", "from_unit", "to_unit"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "todays_date",
            "description": "Get today's date as YYYY-MM-DD. Takes no arguments.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
]
