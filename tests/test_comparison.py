import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from agent_eval.comparison import (
    ComparisonError,
    compare_reports,
    load_report,
    render_markdown,
    render_text,
)

ROOT = Path(__file__).resolve().parents[1]


def write_report(directory, name, tasks, **summary):
    """Write a minimal report; tasks maps task ID to (category, score)."""
    path = Path(directory) / name
    payload = {
        "summary": {
            "average_score": sum(score for _, score in tasks.values()) / len(tasks),
            "task_metrics": {
                task_id: {"category": category, "average_score": score}
                for task_id, (category, score) in tasks.items()
            },
            **summary,
        }
    }
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


class LoadReportTests(unittest.TestCase):
    def test_minimal_report_loads_with_missing_metrics_as_none(self):
        with tempfile.TemporaryDirectory() as directory:
            path = write_report(directory, "a.json", {"t1": ("qa", 80)})
            report = load_report(path)
            self.assertEqual(report.label, "a")
            self.assertEqual(report.average_score, 80)
            self.assertIsNone(report.pass_rate)
            self.assertIsNone(report.median_latency_ms)

    def test_rejects_missing_summary_and_bad_scores(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bad.json"
            for payload, message in [
                ("{}", "summary"),
                ('{"summary": {"task_metrics": {"t": {"average_score": 1}}}}', "average_score"),
                (
                    '{"summary": {"average_score": 101, "task_metrics": '
                    '{"t": {"average_score": 1}}}}',
                    "at most 100",
                ),
                (
                    '{"summary": {"average_score": true, "task_metrics": '
                    '{"t": {"average_score": 1}}}}',
                    "must be a number",
                ),
                ('{"summary": {"average_score": 50, "task_metrics": {}}}', "non-empty"),
                ("not json", "invalid report"),
            ]:
                path.write_text(payload, encoding="utf-8")
                with self.assertRaisesRegex(ComparisonError, message):
                    load_report(path)
            with self.assertRaisesRegex(ComparisonError, "cannot read report"):
                load_report(Path(directory) / "missing.json")


class CompareReportsTests(unittest.TestCase):
    def _reports(self, directory):
        baseline = write_report(
            directory,
            "a.json",
            {"t1": ("math", 100), "t2": ("math", 50), "t3": ("qa", 0), "only-a": ("qa", 100)},
            dataset="v1.jsonl",
            pass_rate=50,
            median_latency_ms=100,
            criterion_metrics={"exact": {"pass_rate": 50}},
        )
        candidate = write_report(
            directory,
            "b.json",
            {"t1": ("math", 90), "t2": ("math", 100), "t3": ("qa", 0), "only-b": ("qa", 0)},
            dataset="v2.jsonl",
            pass_rate=33.3,
            median_latency_ms=250,
            criterion_metrics={"exact": {"pass_rate": 75}},
        )
        third = write_report(
            directory,
            "c.json",
            {"t1": ("math", 100), "t2": ("math", 100), "t3": ("qa", 100)},
            dataset="v2.jsonl",
            criterion_metrics={"exact": {"pass_rate": 100}},
        )
        return [
            load_report(baseline, label="A"),
            load_report(candidate, label="B"),
            load_report(third, label="C"),
        ]

    def test_comparable_scores_use_shared_tasks_only(self):
        with tempfile.TemporaryDirectory() as directory:
            comparison = compare_reports(self._reports(directory), threshold=5)
            self.assertEqual(comparison["shared_task_ids"], ["t1", "t2", "t3"])
            by_label = {r["label"]: r for r in comparison["reports"]}
            # A's overall average includes only-a=100; comparable must not.
            self.assertEqual(by_label["A"]["overall_average_score"], 62.5)
            self.assertEqual(by_label["A"]["comparable_score"], 50.0)
            self.assertEqual(by_label["B"]["comparable_score"], 63.33)
            self.assertEqual(by_label["C"]["comparable_score"], 100.0)
            self.assertEqual(comparison["ranking"], ["C", "B", "A"])
            self.assertEqual(by_label["C"]["rank"], 1)
            self.assertIn("C leads", comparison["verdict"]["summary"])
            self.assertEqual(comparison["tasks_not_shared"]["A"], ["only-a"])
            self.assertEqual(comparison["tasks_not_shared"]["B"], ["only-b"])
            self.assertTrue(any("different datasets" in w for w in comparison["warnings"]))

    def test_versus_baseline_counts_and_category_criterion_deltas(self):
        with tempfile.TemporaryDirectory() as directory:
            comparison = compare_reports(self._reports(directory), threshold=5)
            versus_b = comparison["versus_baseline"][0]
            self.assertEqual(versus_b["improvements"], {"t2": 50.0})
            self.assertEqual(versus_b["regressions"], {"t1": -10.0})
            self.assertEqual(versus_b["unchanged_tasks"], 1)
            math_row = next(r for r in comparison["categories"] if r["category"] == "math")
            self.assertEqual(math_row["scores"], {"A": 75.0, "B": 95.0, "C": 100.0})
            self.assertEqual(math_row["delta_vs_baseline"]["B"], 20.0)
            criterion = comparison["criteria"][0]
            self.assertEqual(criterion["delta_vs_baseline"], {"B": 25.0, "C": 50.0})
            # Biggest spread first: t3 (0..100), then t2 (50..100), then t1.
            self.assertEqual(
                [row["task_id"] for row in comparison["tasks"]], ["t3", "t2", "t1"]
            )
            wins = {r["label"]: r["task_wins"] for r in comparison["reports"]}
            self.assertEqual(wins, {"A": 0, "B": 0, "C": 1})
            self.assertEqual(comparison["joint_best_tasks"], 2)

    def test_tie_verdict_and_validation_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            one = load_report(write_report(directory, "a.json", {"t": ("qa", 50)}), label="A")
            two = load_report(write_report(directory, "b.json", {"t": ("qa", 50)}), label="B")
            comparison = compare_reports([one, two])
            self.assertIn("Tie", comparison["verdict"]["summary"])
            with self.assertRaisesRegex(ComparisonError, "at least two"):
                compare_reports([one])
            with self.assertRaisesRegex(ComparisonError, "labels must be unique"):
                compare_reports([one, load_report(write_report(directory, "c.json", {"t": ("qa", 1)}), label="A")])
            other = load_report(
                write_report(directory, "d.json", {"different": ("qa", 1)}), label="D"
            )
            with self.assertRaisesRegex(ComparisonError, "no task IDs in common"):
                compare_reports([one, other])
            with self.assertRaisesRegex(ComparisonError, "threshold"):
                compare_reports([one, two], threshold=-1)

    def test_renderers_escape_and_limit_tasks(self):
        with tempfile.TemporaryDirectory() as directory:
            reports = self._reports(directory)
            reports[0].label = "A|pipe"
            # Labels feed every dict key, so rebuild through compare with the
            # renamed baseline only if keys stay consistent: they do, since
            # compare reads labels fresh.
            comparison = compare_reports(reports)
            text = render_text(comparison, task_limit=1)
            self.assertIn("and 2 more shared task(s)", text)
            markdown = render_markdown(comparison)
            self.assertIn("A\\|pipe", markdown)
            self.assertIn("## Shared tasks", markdown)
            self.assertIn("—", markdown)  # C has no pass rate / latency


class CompareCliTests(unittest.TestCase):
    def run_cli(self, *args):
        return subprocess.run(
            [sys.executable, "-m", "agent_eval.cli", "compare", *args],
            capture_output=True,
            text=True,
            cwd=ROOT,
        )

    def test_sample_reports_compare_and_regression_gate(self):
        a = str(ROOT / "examples" / "sample-reports" / "model-a.json")
        b = str(ROOT / "examples" / "sample-reports" / "model-b.json")
        result = self.run_cli(a, b, "--label", "Model A", "--label", "Model B")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Model B leads", result.stdout)
        self.assertIn("regressed: math-01 -100.0", result.stdout)
        # B leads overall but regressed math-01, so the gate fails it.
        gated = self.run_cli(a, b, "--fail-on-regression")
        self.assertEqual(gated.returncode, 1)
        self.assertIn("Regression gate: failed", gated.stderr)
        # JSON stdout stays parseable even when the gate fails.
        as_json = self.run_cli(a, b, "--format", "json", "--fail-on-regression")
        self.assertEqual(as_json.returncode, 1)
        payload = json.loads(as_json.stdout)
        self.assertEqual(payload["schema_version"], 1)
        self.assertEqual(payload["ranking"], ["model-b", "model-a"])

    def test_output_file_and_argument_errors(self):
        with tempfile.TemporaryDirectory() as directory:
            a = write_report(directory, "a.json", {"t": ("qa", 50)})
            b = write_report(directory, "b.json", {"t": ("qa", 60)})
            output = Path(directory) / "nested" / "comparison.md"
            result = self.run_cli(str(a), str(b), "--format", "markdown", "--output", str(output))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("Comparison written to", result.stdout)
            self.assertIn("# Agent evaluation comparison", output.read_text(encoding="utf-8"))

            self.assertEqual(self.run_cli(str(a)).returncode, 2)
            mismatch = self.run_cli(str(a), str(b), "--label", "only-one")
            self.assertEqual(mismatch.returncode, 2)
            self.assertIn("one --label per report", mismatch.stderr)
            self.assertEqual(
                self.run_cli(str(a), str(b), "--threshold", "-1").returncode, 2
            )
            self.assertEqual(
                self.run_cli(str(a), str(Path(directory) / "missing.json")).returncode, 2
            )
            # Identical default labels are disambiguated, not an error.
            same_name = Path(directory) / "sub"
            same_name.mkdir()
            twin = write_report(same_name, "a.json", {"t": ("qa", 70)})
            deduped = self.run_cli(str(a), str(twin))
            self.assertEqual(deduped.returncode, 0, deduped.stderr)
            self.assertIn("a (2)", deduped.stdout)


if __name__ == "__main__":
    unittest.main()
