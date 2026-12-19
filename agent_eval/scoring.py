"""Criterion evaluation and weighted task scores."""

from __future__ import annotations

import math
import re
from typing import Any

from agent_eval.dataset import json_path_value
from agent_eval.models import Criterion, CriterionResult, Task


def _criterion_actual(output: Any, criterion: Criterion) -> Any:
    if criterion.type == "json_path":
        if not criterion.path:
            raise KeyError("json_path criterion is missing its path")
        return json_path_value(output, criterion.path)
    return output


def _json_equal(actual: Any, expected: Any) -> bool:
    if isinstance(actual, bool) or isinstance(expected, bool):
        return type(actual) is type(expected) and actual == expected
    if isinstance(actual, (int, float)) and isinstance(expected, (int, float)):
        return actual == expected
    if isinstance(actual, list) and isinstance(expected, list):
        return len(actual) == len(expected) and all(
            _json_equal(left, right) for left, right in zip(actual, expected)
        )
    if isinstance(actual, dict) and isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(
            _json_equal(actual[key], expected[key]) for key in actual
        )
    return type(actual) is type(expected) and actual == expected


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return isinstance(value, int) or math.isfinite(value)


def evaluate_criterion(output: Any, criterion: Criterion) -> CriterionResult:
    actual: Any = output
    detail = ""
    try:
        actual = _criterion_actual(output, criterion)
        if criterion.type == "exact":
            passed = _json_equal(actual, criterion.expected)
        elif criterion.type == "contains":
            passed = criterion.expected in actual
        elif criterion.type == "regex":
            passed = re.search(str(criterion.expected), str(actual)) is not None
        elif criterion.type == "json_path":
            passed = _json_equal(actual, criterion.expected)
        elif criterion.type == "numeric":
            passed = (
                _is_finite_number(actual)
                and abs(actual - criterion.expected) <= criterion.tolerance
            )
        else:
            passed = False
            detail = f"Unsupported criterion type: {criterion.type}"
    except (AttributeError, OverflowError, TypeError, ValueError, re.error, KeyError) as exc:
        passed = False
        detail = str(exc)

    if not passed and not detail:
        detail = "Output did not satisfy the expected value"
    return CriterionResult(
        name=criterion.name,
        type=criterion.type,
        expected=criterion.expected,
        actual=actual,
        passed=passed,
        weight=criterion.weight,
        detail=detail,
    )


def score_task(output: Any, task: Task) -> tuple[float, bool, list[CriterionResult]]:
    results = [evaluate_criterion(output, item) for item in task.criteria]
    total_weight = sum(item.weight for item in task.criteria)
    earned_weight = sum(item.weight for item in results if item.passed)
    score = 100.0 * earned_weight / total_weight
    return round(score, 2), all(item.passed for item in results), results
