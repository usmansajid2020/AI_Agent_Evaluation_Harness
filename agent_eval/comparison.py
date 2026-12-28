"""Side-by-side comparison of two or more evaluation reports.

Reports produced by ``agent-eval run`` (the JSON files with a ``summary``
object) can be compared to choose between models, agent versions, prompts or
datasets. Scores are only ever compared over the task IDs present in *every*
report, so a report that ran extra tasks cannot win or lose on tasks the
others never attempted. The first report is the baseline: every other report
gets per-task, per-category and per-criterion deltas against it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

from agent_eval.dataset import strict_json_loads

COMPARISON_SCHEMA_VERSION = 1


class ComparisonError(ValueError):
    """Raised when a report cannot be loaded or reports cannot be compared."""


@dataclass
class LoadedReport:
    """A validated evaluation report summary, ready to compare."""

    label: str
    path: str
    average_score: float
    task_metrics: dict[str, dict[str, Any]]
    pass_rate: float | None = None
    reliability_rate: float | None = None
    mean_latency_ms: float | None = None
    median_latency_ms: float | None = None
    p95_latency_ms: float | None = None
    agent_command: list[str] = field(default_factory=list)
    dataset: str | None = None
    started_at: str | None = None
    attempts_per_task: int | None = None
    category_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)
    criterion_metrics: dict[str, dict[str, Any]] = field(default_factory=dict)

    def task_score(self, task_id: str) -> float:
        return self.task_metrics[task_id]["average_score"]


def _number(
    value: Any, location: str, *, minimum: float, maximum: float | None = None
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ComparisonError(f"{location} must be a number")
    try:
        number = float(value)
    except OverflowError as exc:
        raise ComparisonError(f"{location} is outside the finite range") from exc
    if not math.isfinite(number) or number < minimum:
        raise ComparisonError(f"{location} must be finite and at least {minimum:g}")
    if maximum is not None and number > maximum:
        raise ComparisonError(f"{location} must be at most {maximum:g}")
    return number


def _optional_number(
    summary: dict[str, Any], key: str, location: str, *, maximum: float | None = None
) -> float | None:
    if summary.get(key) is None:
        return None
    return _number(summary[key], f"{location}.{key}", minimum=0, maximum=maximum)


def load_report(path: str | Path, label: str | None = None) -> LoadedReport:
    """Load and validate one ``evaluation.json`` report.

    Only ``summary.average_score`` and ``summary.task_metrics`` are required,
    so minimal or older reports still compare; pass rate, reliability,
    latency, category and criterion metrics are used when present and shown
    as missing when they are not.
    """
    report_path = Path(path)
    if label is not None and not label.strip():
        raise ComparisonError("report labels must be non-empty")
    try:
        raw = report_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ComparisonError(f"cannot read report {report_path}: {exc}") from exc
    try:
        data = strict_json_loads(raw)
    except ValueError as exc:
        raise ComparisonError(f"invalid report {report_path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("summary"), dict):
        raise ComparisonError(
            f"invalid report {report_path}: expected a JSON object with a summary object"
        )
    summary = data["summary"]
    location = f"{report_path} summary"
    if "average_score" not in summary:
        raise ComparisonError(f"invalid report {report_path}: summary.average_score is required")
    average_score = _number(
        summary["average_score"], f"{location}.average_score", minimum=0, maximum=100
    )

    raw_tasks = summary.get("task_metrics")
    if not isinstance(raw_tasks, dict) or not raw_tasks:
        raise ComparisonError(
            f"invalid report {report_path}: summary.task_metrics must be a non-empty object"
        )
    task_metrics: dict[str, dict[str, Any]] = {}
    for task_id, metrics in raw_tasks.items():
        if not isinstance(task_id, str) or not task_id.strip():
            raise ComparisonError(f"invalid report {report_path}: task IDs must be non-empty")
        if not isinstance(metrics, dict) or "average_score" not in metrics:
            raise ComparisonError(
                f"invalid report {report_path}: task {task_id!r} needs an average_score"
            )
        task_location = f"{location}.task_metrics.{task_id}"
        category = metrics.get("category", "unknown")
        if not isinstance(category, str) or not category.strip():
            raise ComparisonError(f"{task_location}.category must be a non-empty string")
        attempts = metrics.get("attempts")
        if attempts is not None and (
            isinstance(attempts, bool) or not isinstance(attempts, int) or attempts <= 0
        ):
            raise ComparisonError(f"{task_location}.attempts must be a positive integer")
        task_metrics[task_id] = {
            "category": category,
            "average_score": _number(
                metrics["average_score"],
                f"{task_location}.average_score",
                minimum=0,
                maximum=100,
            ),
            "pass_rate": _optional_number(metrics, "pass_rate", task_location, maximum=100),
            "attempts": attempts,
        }

    def metric_map(key: str, value_key: str) -> dict[str, dict[str, Any]]:
        raw_map = summary.get(key)
        if raw_map is None:
            return {}
        if not isinstance(raw_map, dict):
            raise ComparisonError(f"{location}.{key} must be an object")
        result: dict[str, dict[str, Any]] = {}
        for name, metrics in raw_map.items():
            if not isinstance(name, str) or not name.strip() or not isinstance(metrics, dict):
                raise ComparisonError(f"{location}.{key} entries must be named objects")
            result[name] = {
                value_key: _optional_number(
                    metrics, value_key, f"{location}.{key}.{name}", maximum=100
                )
            }
        return result

    agent_command = summary.get("agent_command") or []
    if not isinstance(agent_command, list) or any(
        not isinstance(part, str) for part in agent_command
    ):
        raise ComparisonError(f"{location}.agent_command must be a list of strings")
    dataset = summary.get("dataset")
    if dataset is not None and not isinstance(dataset, str):
        raise ComparisonError(f"{location}.dataset must be a string")
    started_at = summary.get("started_at")
    if started_at is not None and not isinstance(started_at, str):
        raise ComparisonError(f"{location}.started_at must be a string")
    attempts_per_task = summary.get("attempts_per_task")
    if attempts_per_task is not None and (
        isinstance(attempts_per_task, bool)
        or not isinstance(attempts_per_task, int)
        or attempts_per_task <= 0
    ):
        raise ComparisonError(f"{location}.attempts_per_task must be a positive integer")

    return LoadedReport(
        label=label.strip() if label else report_path.stem or "report",
        path=str(report_path),
        average_score=average_score,
        task_metrics=task_metrics,
        pass_rate=_optional_number(summary, "pass_rate", location, maximum=100),
        reliability_rate=_optional_number(summary, "reliability_rate", location, maximum=100),
        mean_latency_ms=_optional_number(summary, "mean_latency_ms", location),
        median_latency_ms=_optional_number(summary, "median_latency_ms", location),
        p95_latency_ms=_optional_number(summary, "p95_latency_ms", location),
        agent_command=agent_command,
        dataset=dataset,
        started_at=started_at,
        attempts_per_task=attempts_per_task,
        category_metrics=metric_map("category_metrics", "average_score"),
        criterion_metrics=metric_map("criterion_metrics", "pass_rate"),
    )


def _rounded(value: float) -> float:
    return round(value, 2)


def compare_reports(
    reports: list[LoadedReport], *, threshold: float = 5.0
) -> dict[str, Any]:
    """Compare reports side by side; the first report is the baseline.

    ``threshold`` is the per-task score movement (points) counted as a
    meaningful improvement or regression versus the baseline. Comparable
    scores, ranking and verdict use only task IDs shared by every report.
    """
    if len(reports) < 2:
        raise ComparisonError("compare needs at least two reports")
    if isinstance(threshold, bool) or not math.isfinite(threshold) or threshold < 0:
        raise ComparisonError("threshold must be finite and non-negative")
    labels = [report.label for report in reports]
    if len(set(labels)) != len(labels):
        raise ComparisonError("report labels must be unique; pass distinct --label values")

    shared_task_ids = sorted(
        set.intersection(*(set(report.task_metrics) for report in reports))
    )
    if not shared_task_ids:
        raise ComparisonError(
            "reports have no task IDs in common, so their scores are not comparable; "
            "run them against the same dataset (or an overlapping one) first"
        )
    baseline = reports[0]

    comparable = {
        report.label: mean(report.task_score(task_id) for task_id in shared_task_ids)
        for report in reports
    }
    # A task "win" is a sole highest score; joint-best tasks count for nobody.
    wins = {report.label: 0 for report in reports}
    joint_best = 0
    task_rows = []
    for task_id in shared_task_ids:
        scores = {report.label: report.task_score(task_id) for report in reports}
        best_score = max(scores.values())
        best_labels = [label for label, score in scores.items() if score == best_score]
        if len(best_labels) == 1:
            wins[best_labels[0]] += 1
        else:
            joint_best += 1
        task_rows.append(
            {
                "task_id": task_id,
                "category": baseline.task_metrics[task_id]["category"],
                "scores": {label: _rounded(score) for label, score in scores.items()},
                "pass_rates": {
                    report.label: report.task_metrics[task_id]["pass_rate"]
                    for report in reports
                },
                "best": best_labels,
                "spread": _rounded(best_score - min(scores.values())),
                "delta_vs_baseline": {
                    report.label: _rounded(scores[report.label] - scores[baseline.label])
                    for report in reports[1:]
                },
            }
        )
    # Biggest disagreement first: those are the tasks worth inspecting.
    task_rows.sort(key=lambda row: (-row["spread"], row["task_id"]))

    ranking = sorted(labels, key=lambda label: (-comparable[label], label))
    report_summaries = []
    for report in reports:
        rank = 1 + sum(
            1 for other in reports if comparable[other.label] > comparable[report.label]
        )
        report_summaries.append(
            {
                "label": report.label,
                "path": report.path,
                "agent_command": report.agent_command,
                "dataset": report.dataset,
                "started_at": report.started_at,
                "attempts_per_task": report.attempts_per_task,
                "task_count": len(report.task_metrics),
                "overall_average_score": _rounded(report.average_score),
                "comparable_score": _rounded(comparable[report.label]),
                "delta_vs_baseline": _rounded(
                    comparable[report.label] - comparable[baseline.label]
                ),
                "rank": rank,
                "task_wins": wins[report.label],
                "pass_rate": report.pass_rate,
                "reliability_rate": report.reliability_rate,
                "mean_latency_ms": report.mean_latency_ms,
                "median_latency_ms": report.median_latency_ms,
                "p95_latency_ms": report.p95_latency_ms,
            }
        )

    versus_baseline = []
    for report in reports[1:]:
        deltas = {
            task_id: report.task_score(task_id) - baseline.task_score(task_id)
            for task_id in shared_task_ids
        }
        regressions = {
            task_id: _rounded(delta)
            for task_id, delta in sorted(deltas.items(), key=lambda item: item[1])
            if delta < 0 and delta <= -threshold
        }
        improvements = {
            task_id: _rounded(delta)
            for task_id, delta in sorted(deltas.items(), key=lambda item: -item[1])
            if delta > 0 and delta >= threshold
        }
        versus_baseline.append(
            {
                "label": report.label,
                "baseline_label": baseline.label,
                "comparable_score_delta": _rounded(
                    comparable[report.label] - comparable[baseline.label]
                ),
                "improved_tasks": len(improvements),
                "regressed_tasks": len(regressions),
                "unchanged_tasks": len(shared_task_ids)
                - len(improvements)
                - len(regressions),
                "improvements": improvements,
                "regressions": regressions,
            }
        )

    # Category scores are recomputed from the shared tasks (grouped by the
    # baseline's categories) so they stay comparable even when reports ran
    # different extra tasks; criterion pass rates come from the summaries.
    categories = sorted(
        {baseline.task_metrics[task_id]["category"] for task_id in shared_task_ids}
    )
    category_rows = []
    for category in categories:
        task_ids = [
            task_id
            for task_id in shared_task_ids
            if baseline.task_metrics[task_id]["category"] == category
        ]
        scores = {
            report.label: mean(report.task_score(task_id) for task_id in task_ids)
            for report in reports
        }
        category_rows.append(
            {
                "category": category,
                "shared_tasks": len(task_ids),
                "scores": {label: _rounded(score) for label, score in scores.items()},
                "delta_vs_baseline": {
                    report.label: _rounded(scores[report.label] - scores[baseline.label])
                    for report in reports[1:]
                },
            }
        )

    shared_criteria = sorted(
        set.intersection(*(set(report.criterion_metrics) for report in reports))
    )
    criterion_rows = []
    for name in shared_criteria:
        pass_rates = {
            report.label: report.criterion_metrics[name]["pass_rate"] for report in reports
        }
        if any(rate is None for rate in pass_rates.values()):
            continue
        criterion_rows.append(
            {
                "criterion": name,
                "pass_rates": pass_rates,
                "delta_vs_baseline": {
                    report.label: _rounded(
                        pass_rates[report.label] - pass_rates[baseline.label]  # type: ignore[operator]
                    )
                    for report in reports[1:]
                },
            }
        )

    warnings = []
    datasets = {report.dataset for report in reports if report.dataset}
    if len(datasets) > 1:
        warnings.append(
            "Reports used different datasets ("
            + ", ".join(sorted(datasets))
            + f"); comparable scores use only the {len(shared_task_ids)} shared task(s)."
        )
    task_counts = {len(report.task_metrics) for report in reports}
    if len(task_counts) > 1:
        warnings.append(
            "Reports cover different numbers of tasks ("
            + ", ".join(
                f"{report.label}: {len(report.task_metrics)}" for report in reports
            )
            + f"); ranking uses the {len(shared_task_ids)} shared task(s) only."
        )
    attempts = {report.attempts_per_task for report in reports if report.attempts_per_task}
    if len(attempts) > 1:
        warnings.append(
            "Reports used different attempts per task ("
            + ", ".join(
                f"{report.label}: {report.attempts_per_task}"
                for report in reports
                if report.attempts_per_task
            )
            + "); scores with more attempts are steadier estimates."
        )

    best_score = max(comparable.values())
    leaders = [label for label in ranking if comparable[label] == best_score]
    if len(leaders) == 1:
        leader = leaders[0]
        margin = comparable[leader] - comparable[baseline.label]
        verdict_text = (
            f"{leader} leads on the {len(shared_task_ids)} shared task(s) "
            f"at {comparable[leader]:.1f}/100"
        )
        if leader != baseline.label:
            verdict_text += f" ({margin:+.1f} vs baseline {baseline.label})."
        else:
            verdict_text += " (the baseline itself)."
    else:
        verdict_text = (
            f"Tie on the {len(shared_task_ids)} shared task(s): "
            + " and ".join(leaders)
            + f" at {best_score:.1f}/100."
        )

    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "threshold": threshold,
        "baseline_label": baseline.label,
        "shared_task_count": len(shared_task_ids),
        "shared_task_ids": shared_task_ids,
        "joint_best_tasks": joint_best,
        "reports": report_summaries,
        "ranking": ranking,
        "versus_baseline": versus_baseline,
        "categories": category_rows,
        "criteria": criterion_rows,
        "tasks": task_rows,
        "tasks_not_shared": {
            report.label: sorted(set(report.task_metrics) - set(shared_task_ids))
            for report in reports
        },
        "warnings": warnings,
        "verdict": {
            "leaders": leaders,
            "comparable_score": _rounded(best_score),
            "summary": verdict_text,
        },
    }


def _fmt(value: float | None, *, suffix: str = "", signed: bool = False) -> str:
    if value is None:
        return "—"
    return f"{value:+.1f}{suffix}" if signed else f"{value:.1f}{suffix}"


def _short(label: str, width: int = 28) -> str:
    return label if len(label) <= width else label[: width - 1] + "…"


def _text_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in rows)) if rows else len(headers[index])
        for index in range(len(headers))
    ]

    def render(cells: list[str]) -> str:
        return "  ".join(
            cells[index].ljust(widths[index]) if index == 0 else cells[index].rjust(widths[index])
            for index in range(len(cells))
        ).rstrip()

    return [render(headers), render(["-" * width for width in widths]), *(render(row) for row in rows)]


def _limited_tasks(comparison: dict[str, Any], task_limit: int | None) -> tuple[list[dict[str, Any]], int]:
    tasks = comparison["tasks"]
    if task_limit is None or task_limit <= 0 or len(tasks) <= task_limit:
        return tasks, 0
    return tasks[:task_limit], len(tasks) - task_limit


def render_text(comparison: dict[str, Any], *, task_limit: int | None = None) -> str:
    """Render a plain-text side-by-side comparison for a terminal."""
    reports = comparison["reports"]
    labels = [report["label"] for report in reports]
    lines = ["Agent evaluation comparison", "", comparison["verdict"]["summary"]]
    for warning in comparison["warnings"]:
        lines.append(f"Note: {warning}")
    lines.append("")
    metric_rows = [
        ["Comparable score (shared tasks)"] + [_fmt(r["comparable_score"]) for r in reports],
        ["Delta vs baseline"] + [_fmt(r["delta_vs_baseline"], signed=True) for r in reports],
        ["Overall average score"] + [_fmt(r["overall_average_score"]) for r in reports],
        ["Pass rate"] + [_fmt(r["pass_rate"], suffix="%") for r in reports],
        ["Reliability"] + [_fmt(r["reliability_rate"], suffix="%") for r in reports],
        ["Median latency"] + [_fmt(r["median_latency_ms"], suffix=" ms") for r in reports],
        ["p95 latency"] + [_fmt(r["p95_latency_ms"], suffix=" ms") for r in reports],
        ["Tasks in report"] + [str(r["task_count"]) for r in reports],
        ["Sole-best shared tasks"] + [str(r["task_wins"]) for r in reports],
        ["Rank"] + [str(r["rank"]) for r in reports],
    ]
    lines.extend(_text_table(["Metric", *(_short(label) for label in labels)], metric_rows))
    lines.append("")
    lines.append(
        f"Versus baseline {comparison['baseline_label']} "
        f"(threshold {comparison['threshold']:g} points):"
    )
    for entry in comparison["versus_baseline"]:
        lines.append(
            f"- {entry['label']}: {entry['comparable_score_delta']:+.1f} comparable, "
            f"{entry['improved_tasks']} improved, {entry['regressed_tasks']} regressed, "
            f"{entry['unchanged_tasks']} unchanged"
        )
        for task_id, delta in entry["regressions"].items():
            lines.append(f"    regressed: {task_id} {delta:+.1f}")
        for task_id, delta in entry["improvements"].items():
            lines.append(f"    improved:  {task_id} {delta:+.1f}")

    if comparison["categories"]:
        lines.extend(["", "Category scores (shared tasks):"])
        rows = [
            [row["category"], str(row["shared_tasks"])]
            + [_fmt(row["scores"][label]) for label in labels]
            for row in comparison["categories"]
        ]
        lines.extend(
            _text_table(
                ["Category", "Tasks", *(_short(label) for label in labels)], rows
            )
        )

    tasks, omitted = _limited_tasks(comparison, task_limit)
    lines.extend(["", "Shared tasks (biggest spread first):"])
    rows = [
        [row["task_id"], row["category"]]
        + [_fmt(row["scores"][label]) for label in labels]
        + [_fmt(row["spread"]), ", ".join(row["best"])]
        for row in tasks
    ]
    lines.extend(
        _text_table(
            ["Task", "Category", *(_short(label) for label in labels), "Spread", "Best"],
            rows,
        )
    )
    if omitted:
        lines.append(f"… and {omitted} more shared task(s); use --task-limit 0 for all.")

    not_shared = {
        label: task_ids
        for label, task_ids in comparison["tasks_not_shared"].items()
        if task_ids
    }
    if not_shared:
        lines.append("")
        for label, task_ids in not_shared.items():
            lines.append(f"Not shared, only in {label}: {', '.join(task_ids)}")
    return "\n".join(lines) + "\n"


def _md_cell(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(comparison: dict[str, Any], *, task_limit: int | None = None) -> str:
    """Render a Markdown side-by-side comparison for docs and pull requests."""
    reports = comparison["reports"]
    labels = [report["label"] for report in reports]
    header = "| Metric | " + " | ".join(_md_cell(label) for label in labels) + " |"
    divider = "| --- | " + " | ".join("---:" for _ in labels) + " |"
    lines = [
        "# Agent evaluation comparison",
        "",
        f"**Verdict:** {_md_cell(comparison['verdict']['summary'])}",
        "",
    ]
    for warning in comparison["warnings"]:
        lines.append(f"> Note: {_md_cell(warning)}")
    if comparison["warnings"]:
        lines.append("")
    lines.extend([header, divider])
    metric_rows = [
        ("Comparable score (shared tasks)", [_fmt(r["comparable_score"]) for r in reports]),
        ("Delta vs baseline", [_fmt(r["delta_vs_baseline"], signed=True) for r in reports]),
        ("Overall average score", [_fmt(r["overall_average_score"]) for r in reports]),
        ("Pass rate", [_fmt(r["pass_rate"], suffix="%") for r in reports]),
        ("Reliability", [_fmt(r["reliability_rate"], suffix="%") for r in reports]),
        ("Median latency", [_fmt(r["median_latency_ms"], suffix=" ms") for r in reports]),
        ("p95 latency", [_fmt(r["p95_latency_ms"], suffix=" ms") for r in reports]),
        ("Tasks in report", [str(r["task_count"]) for r in reports]),
        ("Sole-best shared tasks", [str(r["task_wins"]) for r in reports]),
        ("Rank", [str(r["rank"]) for r in reports]),
    ]
    for name, values in metric_rows:
        lines.append(f"| {name} | " + " | ".join(values) + " |")

    lines.extend(
        [
            "",
            f"## Versus baseline {_md_cell(comparison['baseline_label'])}",
            "",
            f"Threshold: {comparison['threshold']:g} points per task.",
            "",
            "| Report | Comparable delta | Improved | Regressed | Unchanged |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
    )
    for entry in comparison["versus_baseline"]:
        lines.append(
            f"| {_md_cell(entry['label'])} | {entry['comparable_score_delta']:+.1f} | "
            f"{entry['improved_tasks']} | {entry['regressed_tasks']} | "
            f"{entry['unchanged_tasks']} |"
        )
        for task_id, delta in entry["regressions"].items():
            lines.append(f"- Regressed in {_md_cell(entry['label'])}: `{_md_cell(task_id)}` {delta:+.1f}")
        for task_id, delta in entry["improvements"].items():
            lines.append(f"- Improved in {_md_cell(entry['label'])}: `{_md_cell(task_id)}` {delta:+.1f}")

    if comparison["categories"]:
        lines.extend(
            [
                "",
                "## Category scores (shared tasks)",
                "",
                "| Category | Tasks | " + " | ".join(_md_cell(label) for label in labels) + " |",
                "| --- | ---: | " + " | ".join("---:" for _ in labels) + " |",
            ]
        )
        for row in comparison["categories"]:
            lines.append(
                f"| {_md_cell(row['category'])} | {row['shared_tasks']} | "
                + " | ".join(_fmt(row["scores"][label]) for label in labels)
                + " |"
            )

    if comparison["criteria"]:
        lines.extend(
            [
                "",
                "## Criterion pass rates",
                "",
                "| Criterion | " + " | ".join(_md_cell(label) for label in labels) + " |",
                "| --- | " + " | ".join("---:" for _ in labels) + " |",
            ]
        )
        for row in comparison["criteria"]:
            lines.append(
                f"| {_md_cell(row['criterion'])} | "
                + " | ".join(_fmt(row["pass_rates"][label], suffix="%") for label in labels)
                + " |"
            )

    tasks, omitted = _limited_tasks(comparison, task_limit)
    lines.extend(
        [
            "",
            "## Shared tasks (biggest spread first)",
            "",
            "| Task | Category | "
            + " | ".join(_md_cell(label) for label in labels)
            + " | Spread | Best |",
            "| --- | --- | " + " | ".join("---:" for _ in labels) + " | ---: | --- |",
        ]
    )
    for row in tasks:
        lines.append(
            f"| {_md_cell(row['task_id'])} | {_md_cell(row['category'])} | "
            + " | ".join(_fmt(row["scores"][label]) for label in labels)
            + f" | {_fmt(row['spread'])} | {_md_cell(', '.join(row['best']))} |"
        )
    if omitted:
        lines.append(f"\n_… and {omitted} more shared task(s); use `--task-limit 0` for all._")

    not_shared = {
        label: task_ids
        for label, task_ids in comparison["tasks_not_shared"].items()
        if task_ids
    }
    if not_shared:
        lines.extend(["", "## Tasks not shared by every report", ""])
        for label, task_ids in not_shared.items():
            lines.append(
                f"- Only in {_md_cell(label)}: "
                + ", ".join(f"`{_md_cell(task_id)}`" for task_id in task_ids)
            )
    return "\n".join(lines) + "\n"
