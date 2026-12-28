"""Command-line entry point for evaluating command-line agents."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent_eval.comparison import (
    ComparisonError,
    compare_reports,
    load_report,
    render_markdown as render_comparison_markdown,
    render_text as render_comparison_text,
)
from agent_eval.dataset import DatasetError, load_dataset, strict_json_loads
from agent_eval.models import EvaluationResult
from agent_eval.recommendations import build_recommendations
from agent_eval.reporting import (
    summarize,
    write_html,
    write_json,
    write_junit_xml,
    write_markdown,
)
from agent_eval.runner import run_attempt


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agent-eval",
        description="Evaluate a JSON-over-stdin command-line agent against a JSONL benchmark.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    run_parser = subparsers.add_parser("run", help="run an evaluation")
    run_parser.add_argument("--dataset", required=True, help="path to a JSONL task dataset")
    agent_group = run_parser.add_mutually_exclusive_group(required=True)
    agent_group.add_argument(
        "--agent-command",
        nargs="+",
        help="agent command and arguments, for example: python examples/echo_agent.py",
    )
    agent_group.add_argument(
        "--agent-command-json",
        help='JSON string containing the command and arguments, for example: ["python", "-u", "agent.py"]',
    )
    run_parser.add_argument("--timeout", type=float, default=30.0, help="per-task timeout in seconds")
    run_parser.add_argument("--repeat", type=int, default=1, help="attempt each task this many times")
    run_parser.add_argument("--workers", type=int, default=1, help="maximum concurrent agent processes")
    run_parser.add_argument("--output-dir", default="evaluation-results", help="report output directory")
    run_parser.add_argument("--name", default="evaluation", help="report filename prefix")
    run_parser.add_argument("--baseline", help="previous evaluation JSON to compare against")
    run_parser.add_argument(
        "--regression-threshold",
        type=float,
        default=5.0,
        help="minimum per-task score drop (points) flagged as a regression",
    )
    run_parser.add_argument("--junit-xml", help="optional path for a JUnit XML report")
    run_parser.add_argument(
        "--min-score",
        type=float,
        default=None,
        help=(
            "minimum average score (0-100) required for exit status 0; "
            "without it, every attempt must pass"
        ),
    )
    run_parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help=(
            "exit 1 when any shared task drops by at least "
            "--regression-threshold points versus --baseline (requires --baseline)"
        ),
    )
    run_parser.add_argument("--quiet", action="store_true", help="suppress progress output")

    compare_parser = subparsers.add_parser(
        "compare",
        help="compare two or more evaluation reports side by side",
        description=(
            "Compare evaluation JSON reports (models, agent versions, prompts or "
            "datasets). The first report is the baseline; comparable scores and "
            "ranking use only task IDs shared by every report."
        ),
    )
    compare_parser.add_argument(
        "reports", nargs="+", help="evaluation JSON reports; the first is the baseline"
    )
    compare_parser.add_argument(
        "--label",
        action="append",
        dest="labels",
        metavar="NAME",
        help="display name for a report; repeat once per report, in order",
    )
    compare_parser.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="per-task score movement (points) counted as improved/regressed",
    )
    compare_parser.add_argument(
        "--format",
        choices=("text", "markdown", "json"),
        default="text",
        help="output format (default: text)",
    )
    compare_parser.add_argument("--output", help="write the comparison to this file")
    compare_parser.add_argument(
        "--task-limit",
        type=int,
        default=25,
        help="shared tasks to list, biggest spread first (0 = all)",
    )
    compare_parser.add_argument(
        "--fail-on-regression",
        action="store_true",
        help=(
            "exit 1 when any later report regresses a shared task by at least "
            "--threshold points versus the baseline"
        ),
    )
    return parser


def _run(args: argparse.Namespace) -> int:
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        print("error: --timeout must be finite and greater than 0", file=sys.stderr)
        return 2
    if args.repeat <= 0:
        print("error: --repeat must be greater than 0", file=sys.stderr)
        return 2
    if args.workers <= 0:
        print("error: --workers must be greater than 0", file=sys.stderr)
        return 2
    if not math.isfinite(args.regression_threshold) or args.regression_threshold < 0:
        print("error: --regression-threshold must be finite and non-negative", file=sys.stderr)
        return 2
    if args.min_score is not None and (
        not math.isfinite(args.min_score) or not 0 <= args.min_score <= 100
    ):
        print("error: --min-score must be between 0 and 100", file=sys.stderr)
        return 2
    if args.fail_on_regression and not args.baseline:
        print("error: --fail-on-regression requires --baseline", file=sys.stderr)
        return 2
    try:
        command = _parse_agent_command(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    try:
        tasks = load_dataset(args.dataset)
    except DatasetError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    baseline_summary: dict[str, Any] | None = None
    if args.baseline:
        try:
            baseline_data = strict_json_loads(Path(args.baseline).read_text(encoding="utf-8"))
            baseline_summary = baseline_data["summary"]
            if (
                not isinstance(baseline_summary, dict)
                or not isinstance(baseline_summary.get("task_metrics"), dict)
                or isinstance(baseline_summary.get("average_score"), bool)
                or not isinstance(baseline_summary.get("average_score"), (int, float))
                or not 0 <= baseline_summary["average_score"] <= 100
            ):
                raise ValueError("report must include summary.average_score and summary.task_metrics")
            for task_id, metrics in baseline_summary["task_metrics"].items():
                score = metrics.get("average_score") if isinstance(metrics, dict) else None
                if (
                    not isinstance(task_id, str)
                    or isinstance(score, bool)
                    or not isinstance(score, (int, float))
                    or not 0 <= score <= 100
                ):
                    raise ValueError(f"invalid average_score for baseline task {task_id!r}")
            if not any(task.id in baseline_summary["task_metrics"] for task in tasks):
                raise ValueError("baseline report has no task IDs in common with the current dataset")
        except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
            print(f"error: invalid baseline report {args.baseline}: {exc}", file=sys.stderr)
            return 2

    started_wall = datetime.now(timezone.utc)
    started = time.perf_counter()
    work = [
        (task, attempt_number)
        for task in tasks
        for attempt_number in range(1, args.repeat + 1)
    ]
    results_by_index = {}
    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(run_attempt, task, command, attempt_number, args.timeout): (
                index,
                task,
                attempt_number,
            )
            for index, (task, attempt_number) in enumerate(work)
        }
        for completed_count, future in enumerate(as_completed(futures), start=1):
            index, task, attempt_number = futures[future]
            result = future.result()
            results_by_index[index] = result
            if not args.quiet:
                state = "PASS" if result.passed else "FAIL"
                print(
                    f"[{state}] {task.id} attempt {attempt_number}/{args.repeat}: "
                    f"{result.score:.1f} ({result.latency_ms:.0f} ms) "
                    f"[{completed_count}/{len(work)}]"
                )
                if result.error:
                    print(f"       {result.error}")
    attempts = [results_by_index[index] for index in range(len(work))]

    result = EvaluationResult(
        agent_command=command,
        dataset=str(Path(args.dataset)),
        started_at=started_wall.isoformat(),
        duration_seconds=time.perf_counter() - started,
        attempts_per_task=args.repeat,
        attempts=attempts,
        recommendations=build_recommendations(attempts),
    )
    if baseline_summary is not None:
        current_summary = summarize(result)
        baseline_tasks = baseline_summary["task_metrics"]
        current_tasks = current_summary["task_metrics"]
        task_deltas = {
            task_id: round(metrics["average_score"] - baseline_tasks[task_id]["average_score"], 2)
            for task_id, metrics in current_tasks.items()
            if task_id in baseline_tasks
        }
        compared_task_ids = sorted(task_deltas)
        baseline_comparable_score = sum(
            baseline_tasks[task_id]["average_score"] for task_id in compared_task_ids
        ) / len(compared_task_ids)
        current_comparable_score = sum(
            current_tasks[task_id]["average_score"] for task_id in compared_task_ids
        ) / len(compared_task_ids)
        regressions = {
            task_id: delta
            for task_id, delta in task_deltas.items()
            if delta < 0 and delta <= -args.regression_threshold
        }
        improvements = {
            task_id: delta
            for task_id, delta in task_deltas.items()
            if delta > 0 and delta >= args.regression_threshold
        }
        result.baseline_comparison = {
            "baseline_path": str(Path(args.baseline)),
            "baseline_average_score": round(baseline_comparable_score, 2),
            "current_average_score": round(current_comparable_score, 2),
            "score_delta": round(
                current_comparable_score - baseline_comparable_score, 2
            ),
            "compared_task_count": len(task_deltas),
            "compared_task_ids": compared_task_ids,
            "regression_threshold": args.regression_threshold,
            "regression_count": len(regressions),
            "improvement_count": len(improvements),
            "task_deltas": task_deltas,
            "regressions": regressions,
            "improvements": improvements,
        }
        if regressions:
            result.recommendations.append(
                {
                    "priority": "high",
                    "area": "benchmark regression",
                    "evidence": "; ".join(
                        f"{task_id} dropped {abs(delta):.1f} points"
                        for task_id, delta in sorted(regressions.items())
                    ),
                    "recommendation": (
                        "Investigate the regressed tasks before promoting this agent version; "
                        "compare their criterion-level results with the baseline."
                    ),
                }
            )
    prefix = Path(args.output_dir) / args.name
    json_path = write_json(result, prefix.with_suffix(".json"))
    markdown_path = write_markdown(result, prefix.with_suffix(".md"))
    html_path = write_html(result, prefix.with_suffix(".html"))
    summary = summarize(result)
    junit_path = None
    if args.junit_xml:
        junit_path = write_junit_xml(result, args.junit_xml)
    print(
        f"\nScore: {summary['average_score']:.1f}/100 | "
        f"Pass rate: {summary['pass_rate']:.1f}% | "
        f"Reliability: {summary['reliability_rate']:.1f}%"
    )
    print(f"Reports: {json_path}, {markdown_path}, and {html_path}")
    if junit_path:
        print(f"JUnit: {junit_path}")
    passed = summary["pass_rate"] == 100
    if args.min_score is not None:
        met = summary["average_score"] >= args.min_score
        print(
            f"Minimum score: {args.min_score:.1f} "
            f"({'met' if met else 'not met'} at {summary['average_score']:.1f})"
        )
        passed = met
    if args.fail_on_regression:
        regressions = (result.baseline_comparison or {}).get("regressions", {})
        if regressions:
            print(
                "Regression gate: failed ("
                + "; ".join(
                    f"{task_id} {delta:+.1f}"
                    for task_id, delta in sorted(regressions.items())
                )
                + f"; threshold {args.regression_threshold:.1f} points)"
            )
            passed = False
        else:
            print(
                "Regression gate: passed "
                f"(no shared task dropped by {args.regression_threshold:.1f} points or more)"
            )
    return 0 if passed else 1


def _compare(args: argparse.Namespace) -> int:
    if len(args.reports) < 2:
        print("error: compare needs at least two reports", file=sys.stderr)
        return 2
    if args.labels is not None and len(args.labels) != len(args.reports):
        print(
            f"error: --label was given {len(args.labels)} time(s) for "
            f"{len(args.reports)} report(s); pass one --label per report, in order",
            file=sys.stderr,
        )
        return 2
    if not math.isfinite(args.threshold) or args.threshold < 0:
        print("error: --threshold must be finite and non-negative", file=sys.stderr)
        return 2
    if args.task_limit < 0:
        print("error: --task-limit must be non-negative (0 shows every shared task)", file=sys.stderr)
        return 2
    try:
        if args.labels is not None:
            reports = [
                load_report(path, label=label)
                for path, label in zip(args.reports, args.labels)
            ]
        else:
            reports = [load_report(path) for path in args.reports]
            # Same filename in different folders is common (evaluation.json);
            # keep default labels distinct instead of failing the comparison.
            seen: dict[str, int] = {}
            for report in reports:
                seen[report.label] = seen.get(report.label, 0) + 1
                if seen[report.label] > 1:
                    report.label = f"{report.label} ({seen[report.label]})"
        comparison = compare_reports(reports, threshold=args.threshold)
    except ComparisonError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.format == "json":
        rendered = json.dumps(comparison, indent=2, ensure_ascii=False) + "\n"
    elif args.format == "markdown":
        rendered = render_comparison_markdown(comparison, task_limit=args.task_limit)
    else:
        rendered = render_comparison_text(comparison, task_limit=args.task_limit)
    if args.output:
        try:
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_text(rendered, encoding="utf-8")
        except OSError as exc:
            print(f"error: cannot write comparison to {args.output}: {exc}", file=sys.stderr)
            return 2
        print(comparison["verdict"]["summary"])
        print(f"Comparison written to {destination}")
    else:
        print(rendered, end="")

    if args.fail_on_regression:
        regressed = [
            f"{entry['label']}: {task_id} {delta:+.1f}"
            for entry in comparison["versus_baseline"]
            for task_id, delta in entry["regressions"].items()
        ]
        if regressed:
            # stderr keeps --format json stdout parseable in CI.
            print(
                "Regression gate: failed (" + "; ".join(regressed) + ")",
                file=sys.stderr,
            )
            return 1
        print(
            "Regression gate: passed "
            f"(no shared task dropped by {args.threshold:g} points or more "
            f"versus {comparison['baseline_label']})",
            file=sys.stderr,
        )
    return 0


def main() -> int:
    args = _parser().parse_args()
    if args.command == "run":
        return _run(args)
    if args.command == "compare":
        return _compare(args)
    return 2


def _parse_agent_command(args: argparse.Namespace) -> list[str]:
    if args.agent_command_json is None:
        command = args.agent_command
    else:
        try:
            command = json.loads(args.agent_command_json)
        except json.JSONDecodeError as exc:
            raise ValueError(f"--agent-command-json must be valid JSON: {exc.msg}") from exc
        if (
            not isinstance(command, list)
            or not command
            or any(not isinstance(part, str) for part in command)
            or not command[0]
        ):
            raise ValueError("--agent-command-json must be a non-empty JSON array of strings")
    if not command:
        raise ValueError("--agent-command cannot be empty")
    return command


if __name__ == "__main__":
    raise SystemExit(main())
