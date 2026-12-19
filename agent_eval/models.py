"""Shared data structures for benchmark tasks and evaluation results."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class Criterion:
    name: str
    type: str
    expected: Any
    weight: float = 1.0
    tolerance: float = 0.0
    path: str | None = None


@dataclass(frozen=True)
class Task:
    id: str
    category: str
    input: Any
    criteria: tuple[Criterion, ...]
    context: Any = None


@dataclass
class CriterionResult:
    name: str
    type: str
    expected: Any
    actual: Any
    passed: bool
    weight: float
    detail: str = ""


@dataclass
class AttemptResult:
    task_id: str
    category: str
    attempt: int
    score: float
    passed: bool
    latency_ms: float
    output: Any = None
    error: str | None = None
    error_type: str | None = None
    criteria: list[CriterionResult] = field(default_factory=list)
    agent_metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    agent_command: list[str]
    dataset: str
    started_at: str
    duration_seconds: float
    attempts_per_task: int
    attempts: list[AttemptResult]
    recommendations: list[dict[str, Any]]
    baseline_comparison: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
