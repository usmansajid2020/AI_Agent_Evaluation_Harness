"""Loading and validation for the JSON Lines benchmark format."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from agent_eval.models import Criterion, Task

CRITERION_TYPES = {"exact", "contains", "regex", "json_path", "numeric"}


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-standard JSON number {value!r}")


def _parse_finite_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError(f"JSON number {value!r} is outside the finite range")
    return parsed


def strict_json_loads(value: str) -> Any:
    """Parse JSON while rejecting non-standard and non-finite numeric values."""
    return json.loads(
        value,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )


class DatasetError(ValueError):
    """Raised when a benchmark dataset is malformed."""


def _validate_criterion(value: Any, task_id: str, line_number: int) -> Criterion:
    location = f"line {line_number}, task {task_id!r}"
    if not isinstance(value, dict):
        raise DatasetError(f"{location}: each criterion must be an object")

    name = value.get("name")
    criterion_type = value.get("type")
    if not isinstance(name, str) or not name.strip():
        raise DatasetError(f"{location}: criterion name must be a non-empty string")
    if not isinstance(criterion_type, str) or criterion_type not in CRITERION_TYPES:
        expected = ", ".join(sorted(CRITERION_TYPES))
        raise DatasetError(f"{location}: criterion type must be one of: {expected}")
    if "expected" not in value:
        raise DatasetError(f"{location}: criterion {name!r} is missing expected")

    weight = value.get("weight", 1.0)
    tolerance = value.get("tolerance", 0.0)
    if isinstance(weight, bool) or not isinstance(weight, (int, float)):
        raise DatasetError(f"{location}: criterion weight must be a number")
    try:
        normalized_weight = float(weight)
    except OverflowError as exc:
        raise DatasetError(f"{location}: criterion weight is outside the finite range") from exc
    if not math.isfinite(normalized_weight) or normalized_weight <= 0:
        raise DatasetError(f"{location}: criterion weight must be finite and greater than 0")
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise DatasetError(f"{location}: criterion tolerance must be a number")
    try:
        normalized_tolerance = float(tolerance)
    except OverflowError as exc:
        raise DatasetError(f"{location}: criterion tolerance is outside the finite range") from exc
    if not math.isfinite(normalized_tolerance) or normalized_tolerance < 0:
        raise DatasetError(f"{location}: criterion tolerance must be finite and non-negative")
    if criterion_type == "numeric" and (
        isinstance(value["expected"], bool) or not isinstance(value["expected"], (int, float))
    ):
        raise DatasetError(f"{location}: numeric criterion expected value must be a number")
    if criterion_type == "numeric" and isinstance(value["expected"], float) and not math.isfinite(
        value["expected"]
    ):
        raise DatasetError(f"{location}: numeric criterion expected value must be finite")
    if criterion_type == "json_path" and (
        not isinstance(value.get("path"), str) or not value["path"]
    ):
        raise DatasetError(f"{location}: json_path criterion requires a non-empty string path")

    return Criterion(
        name=name.strip(),
        type=criterion_type,
        expected=value["expected"],
        weight=normalized_weight,
        tolerance=normalized_tolerance,
        path=value.get("path"),
    )


def load_dataset(path: str | Path) -> list[Task]:
    """Load tasks from JSONL, reporting malformed lines with precise locations."""
    dataset_path = Path(path)
    tasks: list[Task] = []
    seen_ids: set[str] = set()

    try:
        stream = dataset_path.open("r", encoding="utf-8")
    except OSError as exc:
        raise DatasetError(f"cannot read dataset {dataset_path}: {exc}") from exc

    with stream:
        for line_number, raw_line in enumerate(stream, start=1):
            if not raw_line.strip() or raw_line.lstrip().startswith("#"):
                continue
            try:
                data = strict_json_loads(raw_line)
            except json.JSONDecodeError as exc:
                raise DatasetError(
                    f"line {line_number}: invalid JSON at column {exc.colno}: {exc.msg}"
                ) from exc
            except ValueError as exc:
                raise DatasetError(f"line {line_number}: invalid JSON: {exc}") from exc
            if not isinstance(data, dict):
                raise DatasetError(f"line {line_number}: task must be a JSON object")

            task_id = data.get("id")
            category = data.get("category")
            if not isinstance(task_id, str) or not task_id.strip():
                raise DatasetError(f"line {line_number}: id must be a non-empty string")
            if task_id in seen_ids:
                raise DatasetError(f"line {line_number}: duplicate task id {task_id!r}")
            if not isinstance(category, str) or not category.strip():
                raise DatasetError(f"line {line_number}, task {task_id!r}: category is required")
            if "input" not in data:
                raise DatasetError(f"line {line_number}, task {task_id!r}: input is required")
            raw_criteria = data.get("criteria")
            if not isinstance(raw_criteria, list) or not raw_criteria:
                raise DatasetError(
                    f"line {line_number}, task {task_id!r}: criteria must be a non-empty list"
                )

            criteria = tuple(
                _validate_criterion(item, task_id, line_number) for item in raw_criteria
            )
            criterion_names = [item.name for item in criteria]
            if len(criterion_names) != len(set(criterion_names)):
                raise DatasetError(
                    f"line {line_number}, task {task_id!r}: criterion names must be unique"
                )
            tasks.append(
                Task(
                    id=task_id,
                    category=category.strip(),
                    input=data["input"],
                    context=data.get("context"),
                    criteria=criteria,
                )
            )
            seen_ids.add(task_id)

    if not tasks:
        raise DatasetError(f"dataset {dataset_path} contains no tasks")
    return tasks


def json_path_value(value: Any, path: str) -> Any:
    """Resolve a simple dot path with optional numeric list indexes."""
    current = value
    for part in path.split("."):
        if isinstance(current, dict) and part in current:
            current = current[part]
        elif isinstance(current, list) and part.isdigit() and int(part) < len(current):
            current = current[int(part)]
        else:
            raise KeyError(f"path {path!r} could not be resolved at {part!r}")
    return current


