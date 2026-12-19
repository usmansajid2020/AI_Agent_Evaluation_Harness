"""Turn evaluation results into prioritized, evidence-based improvements."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean, pstdev
from typing import Iterable

from agent_eval.models import AttemptResult


def build_recommendations(attempts: Iterable[AttemptResult]) -> list[dict[str, object]]:
    rows = list(attempts)
    recommendations: list[dict[str, object]] = []
    total = len(rows)
    if not total:
        return recommendations

    errors = [row for row in rows if row.error_type]
    if errors:
        timeout_rate = sum(row.error_type == "timeout" for row in errors) / total
        protocol_errors = sum(
            row.error_type in {"invalid_json", "invalid_response", "nonzero_exit", "launch_error"}
            for row in errors
        )
        if timeout_rate >= 0.05:
            recommendations.append(
                {
                    "priority": "high" if timeout_rate >= 0.2 else "medium",
                    "area": "latency and reliability",
                    "evidence": f"{timeout_rate:.0%} of attempts timed out",
                    "recommendation": (
                        "Profile slow task categories, add bounded tool-call deadlines, and "
                        "return partial progress before the evaluation timeout."
                    ),
                }
            )
        if protocol_errors:
            recommendations.append(
                {
                    "priority": "high",
                    "area": "execution reliability",
                    "evidence": f"{protocol_errors} attempt(s) failed to produce a valid response",
                    "recommendation": (
                        "Enforce the JSON request/response contract and keep logs on stderr; "
                        "validate response structure before returning."
                    ),
                }
            )

    criterion_stats: dict[str, dict[str, object]] = defaultdict(
        lambda: {"passed": 0, "total": 0, "category_counts": defaultdict(lambda: [0, 0])}
    )
    for row in rows:
        for criterion in row.criteria:
            stats = criterion_stats[criterion.name]
            stats["total"] = int(stats["total"]) + 1
            stats["passed"] = int(stats["passed"]) + int(criterion.passed)
            category_counts = stats["category_counts"]
            category_counts[row.category][0] += int(criterion.passed)
            category_counts[row.category][1] += 1

    for name, stats in criterion_stats.items():
        criterion_total = int(stats["total"])
        success_rate = int(stats["passed"]) / criterion_total
        if success_rate >= 0.8:
            continue
        category_counts = stats["category_counts"]
        weakest = min(
            category_counts.items(),
            key=lambda item: item[1][0] / item[1][1],
        )
        recommendations.append(
            {
                "priority": "high" if success_rate < 0.5 else "medium",
                "area": name,
                "evidence": (
                    f"{success_rate:.0%} pass rate "
                    f"({int(stats['passed'])}/{criterion_total}); weakest in "
                    f"{weakest[0]} ({weakest[1][0]}/{weakest[1][1]})"
                ),
                "recommendation": (
                    f"Improve {name.lower()} by adding focused examples and a response "
                    f"self-check for the {weakest[0]} task category."
                ),
            }
        )

    average_score = mean(row.score for row in rows)
    if average_score < 80:
        recommendations.append(
            {
                "priority": "high" if average_score < 50 else "medium",
                "area": "overall task quality",
                "evidence": f"Weighted average score is {average_score:.1f}/100",
                "recommendation": (
                    "Inspect the lowest-scoring task and criterion results, then improve "
                    "planning, instruction following, and final-answer verification."
                ),
            }
        )

    scores_by_task: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        scores_by_task[row.task_id].append(row.score)
    unstable = {
        task_id: pstdev(scores)
        for task_id, scores in scores_by_task.items()
        if len(scores) >= 3 and pstdev(scores) >= 15
    }
    if unstable:
        recommendations.append(
            {
                "priority": "medium",
                "area": "run-to-run consistency",
                "evidence": "; ".join(
                    f"{task_id} score standard deviation {deviation:.1f}"
                    for task_id, deviation in sorted(unstable.items())
                ),
                "recommendation": (
                    "Reduce variance on repeated tasks by making tool selection and answer "
                    "verification more consistent; inspect the divergent attempt outputs."
                ),
            }
        )

    average_latency = mean(row.latency_ms for row in rows)
    if average_latency > 5000:
        recommendations.append(
            {
                "priority": "low",
                "area": "latency",
                "evidence": f"Mean response time is {average_latency / 1000:.1f}s",
                "recommendation": (
                    "Reduce unnecessary reasoning or tool calls and cache stable intermediate "
                    "results for repeated work."
                ),
            }
        )

    priority_order = {"high": 0, "medium": 1, "low": 2}
    return sorted(
        recommendations,
        key=lambda item: (priority_order[str(item["priority"])], str(item["area"])),
    )
