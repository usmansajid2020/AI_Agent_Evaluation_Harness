# Agent Evaluation Harness

A dependency-free Python harness for measuring command-line agent quality and
turning benchmark results into evidence-based improvement recommendations.
It evaluates task correctness, weighted criteria, repeatability, execution
reliability, and latency. It supports concurrent benchmark execution,
run-to-run regression detection, side-by-side comparison of two or more
reports, and generates a standalone interactive HTML
dashboard alongside machine-readable JSON and Markdown reports.

## Requirements

- Python 3.10 or newer
- No third-party runtime dependencies

## Quick start

From the repository root, evaluate the included example agent:

```bash
python -m agent_eval.cli run --dataset datasets/starter.jsonl --agent-command python examples/echo_agent.py
```

Open `evaluation-results/evaluation.html` for a filterable task dashboard with
attempt details, category and criterion breakdowns, recommendations, and
latency/score statistics. JSON and Markdown reports are written next to it.
Use `--repeat 3` to measure consistency, `--workers 4` to run multiple agent
processes at once, and `--timeout 10` to set the per-task process timeout.
Supply `--junit-xml evaluation-results/junit.xml` for CI test reporting.
`--output-dir` and `--name` control report locations. The process exits with
status `0` only when every attempt passes; invalid configuration or datasets
use status `2`.

For CI, `--min-score` replaces the all-or-nothing gate with an average-score
threshold, which suits benchmarks where a few tasks are expected to fail:

```bash
python -m agent_eval.cli run --dataset datasets/starter.jsonl --agent-command python examples/echo_agent.py --min-score 80
```

The run exits `0` when the average score is at least 80 and `1` below it,
printing whether the gate was met. Reports are written either way.

For executables or arguments containing spaces/leading dashes, pass the full
argv as JSON so it is preserved exactly:

```bash
python -m agent_eval.cli run --dataset datasets/starter.jsonl --agent-command-json '[\\\"C:\\\\Program Files\\\\Python\\\\python.exe\\\",\\\"-u\\\",\\\"examples/echo_agent.py\\\"]'
```

Compare against a prior JSON report to flag task-level regressions:

```bash
python -m agent_eval.cli run --dataset datasets/starter.jsonl --agent-command python examples/echo_agent.py --baseline evaluation-results/evaluation.json --regression-threshold 5
```

The comparison reports score deltas for shared task IDs and computes its
aggregate delta only over those matched tasks. It recommends investigating any
task that dropped by at least the configured threshold; comparisons with no
overlapping task IDs are rejected. Keep benchmark criteria stable between runs.

By default regressions are only reported. Add `--fail-on-regression` to make
them fail the run (exit status `1`), which is useful in CI alongside
`--min-score`: the average can stay above the gate while one task quietly
gets much worse. Both gates must pass for exit status `0`, and the regressed
tasks are named in the output. `--fail-on-regression` requires `--baseline`.

```bash
python -m agent_eval.cli run --dataset datasets/starter.jsonl --agent-command python examples/echo_agent.py --baseline evaluation-results/evaluation.json --regression-threshold 5 --fail-on-regression --min-score 80
```

## Comparing reports side by side

Use `compare` to choose between models, agent versions, prompts or datasets.
The first report is the baseline; add as many further reports as you like.
Try it with the included sample reports:

```bash
python -m agent_eval.cli compare examples/sample-reports/model-a.json examples/sample-reports/model-b.json --label "Model A" --label "Model B"
```

```text
Model B leads on the 6 shared task(s) at 83.3/100 (+16.7 vs baseline Model A).
...
- Model B: +16.7 comparable, 3 improved, 1 regressed, 2 unchanged
    regressed: math-01 -100.0
```

Comparable scores, ranking and the verdict use only task IDs present in
*every* report, so a run that covered extra tasks cannot win or lose on tasks
the others never attempted; tasks that are not shared are listed separately,
and differing datasets or attempts-per-task are called out. The comparison
shows overall and comparable scores, pass/reliability rates, latency,
sole-best task wins, per-category scores recomputed over the shared tasks,
criterion pass rates, and a shared-task table ordered by biggest spread
first (`--task-limit 0` lists them all). `--threshold` sets the per-task
movement counted as improved/regressed (default 5 points).

`--format markdown` produces a table for docs and pull requests,
`--format json` a versioned (`schema_version: 1`) machine-readable
comparison, and `--output FILE` writes either to a file. For CI,
`--fail-on-regression` exits `1` when any later report regresses a shared
task by at least the threshold versus the baseline — in the sample above
Model B leads overall but still fails the gate on `math-01`. The gate result
is printed to stderr so JSON on stdout stays parseable. Invalid reports,
mismatched `--label` counts and comparisons with no shared task IDs exit
`2` with a clear error. Only `summary.average_score` and
`summary.task_metrics` are required in each report; other metrics are shown
when present.

The project can also be installed in editable mode, which exposes the
`agent-eval` command:

```bash
python -m pip install -e .
agent-eval run --dataset datasets/starter.jsonl --agent-command python examples/echo_agent.py
```

## Agent protocol

The harness starts a fresh process for every task and sends one JSON object on
stdin:

```json
{
  "task": {
    "id": "math-01",
    "category": "math",
    "input": {"left": 19, "right": 23},
    "context": null
  }
}
```

The agent must write one JSON object to stdout with an `output` field. An
optional `metrics` object can expose agent-specific data for later analysis.
Keep diagnostic logs on stderr so stdout remains valid JSON. Commands are
started without a shell.

## Dataset format

Each non-empty line in the UTF-8 JSONL dataset is one task:

```json
{
  "id": "math-01",
  "category": "math",
  "input": {"left": 19, "right": 23},
  "context": null,
  "criteria": [
    {"name": "correct_sum", "type": "numeric", "expected": 42, "tolerance": 0}
  ]
}
```

Required fields: unique non-empty `id`, non-empty `category`, `input`, and at
least one criterion. `context` is optional. Criterion `name`, `type`, and
`expected` are required; `weight` defaults to `1.0` and must be positive.

Supported criteria:

- `exact`: output equals `expected`.
- `contains`: `expected` is contained in the output.
- `regex`: `expected` is a regular expression matched against the output.
- `numeric`: numeric output is within optional `tolerance` of `expected`.
- `json_path`: output value at `path` equals `expected`. Paths use dot
  notation and numeric indexes, such as `result.items.0.name`.

Each task score is the weighted percentage of passing criteria. A task passes
only when every criterion passes. Reports include overall, per-category,
per-criterion, and per-task score/pass metrics; mean, median, and p95 latency;
score variability; and baseline deltas when enabled. Recommendations call out
failure patterns and back each suggested improvement with measured evidence.

Runs can execute concurrently using separate processes per attempt. Keep
`--workers 1` for agents that must not receive simultaneous tasks or share
mutable state. Each attempt receives a fresh process and independent JSON
request.

## Tests

Run the standard-library test suite:

```bash
python -m unittest discover -s tests -v
```
