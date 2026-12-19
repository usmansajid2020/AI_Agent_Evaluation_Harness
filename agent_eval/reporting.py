"""Aggregate metrics and render machine- and human-readable reports."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from html import escape
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Any

from agent_eval.models import EvaluationResult


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def summarize(result: EvaluationResult) -> dict[str, Any]:
    attempts = result.attempts
    valid = [item for item in attempts if not item.error_type]
    by_category: dict[str, list[Any]] = defaultdict(list)
    by_task: dict[str, list[Any]] = defaultdict(list)
    for item in attempts:
        by_category[item.category].append(item)
        by_task[item.task_id].append(item)

    latency = [item.latency_ms for item in attempts]
    criterion_totals: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for item in attempts:
        for criterion in item.criteria:
            criterion_totals[criterion.name][0] += int(criterion.passed)
            criterion_totals[criterion.name][1] += 1
    task_scores = [mean(item.score for item in items) for items in by_task.values()]
    task_score_mean = mean(task_scores) if task_scores else 0
    task_score_stddev = pstdev(task_scores) if len(task_scores) > 1 else 0
    task_score_margin = (
        1.96 * task_score_stddev / len(task_scores) ** 0.5 if task_scores else 0
    )

    return {
        "agent_command": result.agent_command,
        "dataset": result.dataset,
        "started_at": result.started_at,
        "duration_seconds": round(result.duration_seconds, 3),
        "attempts_per_task": result.attempts_per_task,
        "total_attempts": len(attempts),
        "task_count": len(by_task),
        "average_score": round(mean(item.score for item in attempts), 2) if attempts else 0,
        "pass_rate": round(
            sum(item.passed for item in attempts) / len(attempts) * 100, 2
        ) if attempts else 0,
        "reliability_rate": round(len(valid) / len(attempts) * 100, 2) if attempts else 0,
        "mean_latency_ms": round(mean(latency), 2) if latency else 0,
        "median_latency_ms": round(median(latency), 2) if latency else 0,
        "p95_latency_ms": round(_percentile(latency, 0.95), 2),
        "score_stddev": round(task_score_stddev, 2),
        "attempt_score_stddev": (
            round(pstdev(item.score for item in attempts), 2) if len(attempts) > 1 else 0
        ),
        "score_ci95": [
            round(max(0.0, task_score_mean - task_score_margin), 2),
            round(min(100.0, task_score_mean + task_score_margin), 2),
        ],
        "criterion_metrics": {
            name: {
                "passed": counts[0],
                "total": counts[1],
                "pass_rate": round(counts[0] / counts[1] * 100, 2),
            }
            for name, counts in sorted(criterion_totals.items())
        },
        "category_metrics": {
            category: {
                "attempts": len(items),
                "average_score": round(mean(item.score for item in items), 2),
                "pass_rate": round(
                    sum(item.passed for item in items) / len(items) * 100, 2
                ),
            }
            for category, items in sorted(by_category.items())
        },
        "task_metrics": {
            task_id: {
                "category": items[0].category,
                "average_score": round(mean(item.score for item in items), 2),
                "score_stddev": round(pstdev(item.score for item in items), 2) if len(items) > 1 else 0,
                "pass_rate": round(
                    sum(item.passed for item in items) / len(items) * 100, 2
                ),
                "attempts": len(items),
            }
            for task_id, items in sorted(by_task.items())
        },
        "recommendations": result.recommendations,
        "baseline_comparison": result.baseline_comparison,
    }


def write_json(result: EvaluationResult, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {"summary": summarize(result), "evaluation": result.to_dict()}
    destination.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return destination


def render_markdown(result: EvaluationResult) -> str:
    summary = summarize(result)
    lines = [
        "# Agent Evaluation Report",
        "",
        f"- **Agent:** `{ ' '.join(result.agent_command) }`",
        f"- **Dataset:** `{result.dataset}`",
        f"- **Tasks:** {summary['task_count']} ({summary['total_attempts']} attempts)",
        f"- **Average score:** {summary['average_score']}/100",
        f"- **Pass rate:** {summary['pass_rate']}%",
        f"- **Execution reliability:** {summary['reliability_rate']}%",
        f"- **Approx. 95% interval across tasks:** "
        f"{summary['score_ci95'][0]:.1f}–{summary['score_ci95'][1]:.1f}",
        f"- **Latency:** mean {summary['mean_latency_ms']:.0f} ms · "
        f"median {summary['median_latency_ms']:.0f} ms · p95 {summary['p95_latency_ms']:.0f} ms",
        "",
        "## Category results",
        "",
        "| Category | Attempts | Average score | Pass rate |",
        "| --- | ---: | ---: | ---: |",
    ]
    for category, metrics in summary["category_metrics"].items():
        lines.append(
            f"| {category} | {metrics['attempts']} | {metrics['average_score']:.1f} | "
            f"{metrics['pass_rate']:.1f}% |"
        )

    lines.extend(["", "## Criterion results", "", "| Criterion | Passed | Pass rate |", "| --- | ---: | ---: |"])
    for name, metrics in summary["criterion_metrics"].items():
        lines.append(
            f"| {name} | {metrics['passed']}/{metrics['total']} | {metrics['pass_rate']:.1f}% |"
        )

    if result.baseline_comparison:
        comparison = result.baseline_comparison
        lines.extend(
            [
                "",
                "## Baseline comparison",
                "",
                f"- **Average score delta:** {comparison['score_delta']:+.1f} points",
                f"- **Shared tasks compared:** {comparison['compared_task_count']}",
                f"- **Regressions:** {comparison['regression_count']}",
                f"- **Improvements:** {comparison['improvement_count']}",
            ]
        )

    lines.extend(["", "## Recommendations", ""])
    if not result.recommendations:
        lines.append("No improvement areas crossed the recommendation thresholds.")
    else:
        for item in result.recommendations:
            lines.append(
                f"- **{str(item['priority']).title()} — {item['area']}:** "
                f"{item['recommendation']} _Evidence: {item['evidence']}._"
            )

    lines.extend(["", "## Task results", "", "| Task | Category | Score | Pass rate |", "| --- | --- | ---: | ---: |"])
    for task_id, metrics in summary["task_metrics"].items():
        lines.append(
            f"| {task_id} | {metrics['category']} | {metrics['average_score']:.1f} | "
            f"{metrics['pass_rate']:.1f}% |"
        )
    return "\n".join(lines) + "\n"


def write_markdown(result: EvaluationResult, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_markdown(result), encoding="utf-8")
    return destination


def render_html(result: EvaluationResult) -> str:
    """Render a standalone, interactive report without external assets."""
    summary = summarize(result)
    categories = sorted(summary["category_metrics"])
    attempts_by_task: dict[str, list[Any]] = defaultdict(list)
    for attempt in result.attempts:
        attempts_by_task[attempt.task_id].append(attempt)

    def cell(value: Any) -> str:
        return escape(str(value), quote=True)

    task_rows = []
    for task_id, metrics in sorted(summary["task_metrics"].items()):
        attempts = attempts_by_task[task_id]
        details = []
        for attempt in attempts:
            status = "PASS" if attempt.passed else "FAIL"
            lines = [
                f"<div class='attempt'><strong>Attempt {attempt.attempt}: {status}</strong>"
                f"<span>{attempt.score:.1f}/100 · {attempt.latency_ms:.0f} ms</span>"
            ]
            if attempt.error:
                lines.append(f"<p class='failure'>{cell(attempt.error)}</p>")
            for criterion in attempt.criteria:
                criterion_status = "PASS" if criterion.passed else "FAIL"
                lines.append(
                    "<p class='criterion'>"
                    f"<b>{cell(criterion.name)}</b> · {criterion_status} · "
                    f"expected {cell(json.dumps(criterion.expected, ensure_ascii=False))} · "
                    f"got {cell(json.dumps(criterion.actual, ensure_ascii=False, default=str))}"
                    "</p>"
                )
            if attempt.output is not None:
                lines.append(
                    f"<details><summary>Agent output</summary><pre>{cell(json.dumps(attempt.output, ensure_ascii=False, indent=2, default=str))}</pre></details>"
                )
            if attempt.agent_metrics:
                lines.append(
                    f"<details><summary>Agent metrics</summary><pre>{cell(json.dumps(attempt.agent_metrics, ensure_ascii=False, indent=2, default=str))}</pre></details>"
                )
            lines.append("</div>")
            details.extend(lines)
        task_rows.append(
            "<tr "
            f"data-category='{cell(metrics['category'])}' data-pass='{str(metrics['pass_rate'] == 100).lower()}'>"
            f"<td><strong>{cell(task_id)}</strong><small>{cell(metrics['category'])}</small></td>"
            f"<td>{metrics['average_score']:.1f}</td><td>{metrics['pass_rate']:.1f}%</td>"
            f"<td><details><summary>Inspect {len(attempts)} attempt(s)</summary>{''.join(details)}</details></td>"
            "</tr>"
        )

    category_options = "".join(
        f"<option value='{cell(category)}'>{cell(category)}</option>" for category in categories
    )
    recommendation_cards = "".join(
        "<article class='recommendation'>"
        f"<span class='badge {cell(item['priority'])}'>{cell(item['priority'])}</span>"
        f"<h3>{cell(item['area'])}</h3><p>{cell(item['recommendation'])}</p>"
        f"<small>Evidence: {cell(item['evidence'])}</small></article>"
        for item in result.recommendations
    ) or "<p class='muted'>No recommendation thresholds were crossed.</p>"
    category_rows = "".join(
        f"<tr><td>{cell(category)}</td><td>{metrics['attempts']}</td>"
        f"<td>{metrics['average_score']:.1f}</td><td>{metrics['pass_rate']:.1f}%</td></tr>"
        for category, metrics in summary["category_metrics"].items()
    )
    criterion_rows = "".join(
        f"<tr><td>{cell(name)}</td><td>{metrics['passed']}/{metrics['total']}</td>"
        f"<td>{metrics['pass_rate']:.1f}%</td></tr>"
        for name, metrics in summary["criterion_metrics"].items()
    )
    baseline = result.baseline_comparison
    comparison = ""
    if baseline:
        comparison = (
            "<section class='panel'><h2>Baseline comparison</h2>"
            f"<p>Score: {baseline['baseline_average_score']:.1f} → "
            f"{baseline['current_average_score']:.1f} "
            f"(<strong>{baseline['score_delta']:+.1f}</strong>)</p>"
            f"<p>Compared {baseline['compared_task_count']} shared task(s).</p>"
            f"<p>{baseline['regression_count']} regression(s), "
            f"{baseline['improvement_count']} improvement(s)</p></section>"
        )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Agent evaluation · {cell(result.started_at)}</title>
<style>
:root{{--bg:#f4f7fb;--panel:#fff;--ink:#172033;--muted:#667085;--line:#e4e9f1;--accent:#4f46e5;--good:#067647;--bad:#b42318}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}}
header{{background:linear-gradient(125deg,#172554,#4338ca);color:#fff;padding:36px max(24px,calc((100vw - 1200px)/2)) 32px}}
header h1{{font-size:clamp(25px,4vw,36px);margin:0 0 8px}}header p{{margin:4px 0;color:#dbeafe}}main{{max-width:1200px;margin:26px auto;padding:0 20px 50px}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:20px}}
.card,.panel{{background:var(--panel);border:1px solid var(--line);border-radius:14px;padding:19px;box-shadow:0 3px 12px #17203308}}
.card span{{display:block;color:var(--muted);font-size:13px}}.card strong{{display:block;font-size:27px;margin-top:3px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;margin:16px 0}}
h2{{font-size:19px;margin:0 0 15px}}h3{{margin:8px 0;font-size:16px}}.muted,small{{color:var(--muted)}}
table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:11px 9px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}}th{{color:var(--muted);font-weight:600}}
td small{{display:block}}.recommendation{{padding:14px 0;border-top:1px solid var(--line)}}.recommendation:first-of-type{{border:0}}
.badge{{display:inline-block;text-transform:uppercase;font-size:11px;letter-spacing:.04em;border-radius:20px;padding:3px 9px;background:#eef2ff;color:#3730a3}}
.badge.high{{background:#fef3f2;color:var(--bad)}}.badge.medium{{background:#fffaeb;color:#b54708}}.badge.low{{background:#ecfdf3;color:var(--good)}}
.filters{{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:14px}}input,select{{border:1px solid var(--line);border-radius:8px;background:#fff;padding:9px 11px;color:var(--ink)}}input{{min-width:220px;flex:1}}
.attempt{{border-top:1px solid var(--line);padding:10px 0}}.attempt>span{{float:right;color:var(--muted)}}.criterion{{font-size:13px;color:var(--muted);overflow-wrap:anywhere}}
.failure{{color:var(--bad);white-space:pre-wrap;overflow-wrap:anywhere}}pre{{max-height:300px;overflow:auto;background:#f7f8fa;padding:12px;border-radius:8px;white-space:pre-wrap;overflow-wrap:anywhere}}
@media(max-width:700px){{main{{padding:0 12px 30px}}.panel{{overflow:auto}}}}
</style></head>
<body><header><h1>Agent evaluation</h1>
<p>{cell(' '.join(result.agent_command))}</p><p>{cell(result.dataset)} · {summary['task_count']} tasks · {summary['total_attempts']} attempts</p></header>
<main><section class="cards">
<article class="card"><span>Weighted score</span><strong>{summary['average_score']:.1f}<small>/100</small></strong></article>
<article class="card"><span>Pass rate</span><strong>{summary['pass_rate']:.1f}%</strong></article>
<article class="card"><span>Reliability</span><strong>{summary['reliability_rate']:.1f}%</strong></article>
<article class="card"><span>Median latency</span><strong>{summary['median_latency_ms']:.0f}<small> ms</small></strong></article>
<article class="card"><span>p95 latency</span><strong>{summary['p95_latency_ms']:.0f}<small> ms</small></strong></article>
<article class="card"><span>Task score variability</span><strong>{summary['score_stddev']:.1f}<small> σ</small></strong></article>
</section>{comparison}
<section class="panel"><h2>Improvement recommendations</h2>{recommendation_cards}</section>
<div class="grid"><section class="panel"><h2>Category breakdown</h2>
<table><thead><tr><th>Category</th><th>Attempts</th><th>Score</th><th>Pass rate</th></tr></thead><tbody>{category_rows}</tbody></table>
</section><section class="panel"><h2>Criterion reliability</h2>
<table><thead><tr><th>Criterion</th><th>Passed</th><th>Pass rate</th></tr></thead><tbody>{criterion_rows}</tbody></table>
</section></div>
<section class="panel"><h2>Task explorer</h2><div class="filters">
<input id="search" type="search" placeholder="Search task IDs or categories" aria-label="Search tasks">
<select id="category"><option value="">All categories</option>{category_options}</select>
<select id="status"><option value="">All outcomes</option><option value="true">Passed</option><option value="false">Needs attention</option></select>
</div><table id="tasks"><thead><tr><th>Task</th><th>Score</th><th>Pass rate</th><th>Attempt details</th></tr></thead>
<tbody>{''.join(task_rows)}</tbody></table></section>
<p class="muted">Generated {cell(result.started_at)} · Evaluation duration {summary['duration_seconds']:.2f}s</p>
</main><script>
const search=document.querySelector('#search'),category=document.querySelector('#category'),status=document.querySelector('#status');
function filterRows(){{const q=search.value.toLowerCase();for(const row of document.querySelectorAll('#tasks tbody tr')){{
const matchesText=row.textContent.toLowerCase().includes(q),matchesCategory=!category.value||row.dataset.category===category.value,
matchesStatus=!status.value||row.dataset.pass===status.value;row.hidden=!(matchesText&&matchesCategory&&matchesStatus)}}}}
search.addEventListener('input',filterRows);category.addEventListener('change',filterRows);status.addEventListener('change',filterRows);
</script></body></html>"""


def write_html(result: EvaluationResult, path: str | Path) -> Path:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_html(result), encoding="utf-8")
    return destination


def write_junit_xml(result: EvaluationResult, path: str | Path) -> Path:
    """Write one CI test case per task attempt."""
    from xml.etree.ElementTree import Element, ElementTree, SubElement, indent

    failures = sum(not item.passed for item in result.attempts)
    suite = Element(
        "testsuite",
        {
            "name": "agent-evaluation",
            "tests": str(len(result.attempts)),
            "failures": str(failures),
            "errors": str(sum(bool(item.error_type) for item in result.attempts)),
            "time": f"{result.duration_seconds:.3f}",
        },
    )
    for attempt in result.attempts:
        case = SubElement(
            suite,
            "testcase",
            {
                "classname": attempt.category,
                "name": f"{attempt.task_id}[attempt-{attempt.attempt}]",
                "time": f"{attempt.latency_ms / 1000:.3f}",
            },
        )
        if not attempt.passed:
            failure = SubElement(
                case,
                "failure",
                {
                    "message": attempt.error or "One or more evaluation criteria failed",
                    "type": attempt.error_type or "criterion_failure",
                },
            )
            failure.text = json.dumps(
                [item.__dict__ for item in attempt.criteria if not item.passed],
                ensure_ascii=False,
                indent=2,
            )

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    indent(suite, space="  ")
    ElementTree(suite).write(destination, encoding="utf-8", xml_declaration=True)
    return destination
