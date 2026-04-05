from __future__ import annotations

import ast
from collections import Counter
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Any

from src.parsing.equation import NormalizedEquation, extract_equation


ALLOWED_BINOPS = {
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
}


@dataclass
class VerificationResult:
    valid: bool
    failure_code: str | None
    normalized_equation: str
    used_numbers: list[int] = field(default_factory=list)
    value: str | None = None
    details: dict[str, Any] = field(default_factory=dict)
    normalization: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _eval_node(node: ast.AST) -> tuple[Fraction, list[int]]:
    if isinstance(node, ast.Expression):
        return _eval_node(node.body)
    if isinstance(node, ast.BinOp):
        if type(node.op) not in ALLOWED_BINOPS:
            raise ValueError("unsupported_operator")
        left_value, left_numbers = _eval_node(node.left)
        right_value, right_numbers = _eval_node(node.right)
        if isinstance(node.op, ast.Add):
            return left_value + right_value, left_numbers + right_numbers
        if isinstance(node.op, ast.Sub):
            return left_value - right_value, left_numbers + right_numbers
        if isinstance(node.op, ast.Mult):
            return left_value * right_value, left_numbers + right_numbers
        if right_value == 0:
            raise ZeroDivisionError("division_by_zero")
        return left_value / right_value, left_numbers + right_numbers
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, int):
            raise ValueError("invalid_literal")
        return Fraction(int(node.value)), [int(node.value)]
    raise ValueError("unsupported_syntax")


def _parse_expression(expression: str) -> tuple[Fraction, list[int]]:
    parsed = ast.parse(expression, mode="eval")
    return _eval_node(parsed)


def verify_equation(
    output_text: str,
    nums: list[int],
    target: int,
    policy: str = "competition",
) -> VerificationResult:
    normalization = extract_equation(output_text)
    equation_text = normalization.equation_text
    result = VerificationResult(
        valid=False,
        failure_code=None,
        normalized_equation=equation_text,
        normalization={
            "had_answer_tag": normalization.had_answer_tag,
            "normalized_text": normalization.normalized_text,
        },
    )

    if not equation_text:
        result.failure_code = "no_expression"
        return result

    if any(ord(char) < 32 and char not in ("\n", "\t") for char in equation_text):
        result.failure_code = "hidden_character"
        return result

    lhs_text = equation_text
    rhs_text = None
    if "=" in equation_text:
        parts = equation_text.split("=")
        if len(parts) != 2:
            result.failure_code = "invalid_equation_format"
            return result
        lhs_text, rhs_text = (part.strip() for part in parts)

    try:
        lhs_value, used_numbers = _parse_expression(lhs_text)
    except SyntaxError:
        result.failure_code = "invalid_syntax"
        return result
    except ZeroDivisionError:
        result.failure_code = "division_by_zero"
        return result
    except ValueError as exc:
        result.failure_code = str(exc)
        return result

    expected_counts = Counter(int(num) for num in nums)
    used_counts = Counter(int(num) for num in used_numbers)
    for value, count in used_counts.items():
        if value not in expected_counts:
            result.failure_code = "illegal_number"
            result.used_numbers = used_numbers
            result.details = {"illegal_value": value}
            return result
        if count > expected_counts[value]:
            result.failure_code = "duplicate_number_usage"
            result.used_numbers = used_numbers
            result.details = {"illegal_value": value, "count": count}
            return result

    if policy == "strict_prompt" and used_counts != expected_counts:
        result.failure_code = "missing_number_usage"
        result.used_numbers = used_numbers
        result.details = {
            "expected_counts": dict(expected_counts),
            "used_counts": dict(used_counts),
        }
        return result

    if rhs_text:
        try:
            rhs_value, _ = _parse_expression(rhs_text)
        except Exception:
            result.failure_code = "rhs_invalid"
            return result
        if rhs_value != Fraction(target):
            result.failure_code = "rhs_mismatch"
            result.value = str(lhs_value)
            result.used_numbers = used_numbers
            result.details = {"rhs_value": str(rhs_value), "target": target}
            return result

    if lhs_value != Fraction(target):
        result.failure_code = "wrong_result"
        result.value = str(lhs_value)
        result.used_numbers = used_numbers
        result.details = {"target": target}
        return result

    result.valid = True
    result.value = str(lhs_value)
    result.used_numbers = used_numbers
    return result


def normalize_to_expression(output_text: str) -> NormalizedEquation:
    return extract_equation(output_text)
