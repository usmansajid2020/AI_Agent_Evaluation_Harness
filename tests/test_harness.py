import json
import sys
import tempfile
import unittest
from pathlib import Path
from xml.etree import ElementTree

from agent_eval.dataset import DatasetError, load_dataset
from agent_eval.cli import _parse_agent_command
from agent_eval.models import Criterion, Task
from agent_eval.recommendations import build_recommendations
from agent_eval.reporting import render_html, summarize, write_junit_xml
from agent_eval.runner import run_attempt
from agent_eval.scoring import score_task
from agent_eval.models import AttemptResult, EvaluationResult


class DatasetTests(unittest.TestCase):
    def test_loads_tasks_and_validates_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            path.write_text(
                '{"id":"one","category":"qa","input":"x",'
                '"criteria":[{"name":"answer","type":"exact","expected":"x"}]}\n',
                encoding="utf-8",
            )
            self.assertEqual(len(load_dataset(path)), 1)
            path.write_text(
                '{"id":"one","category":"qa","input":"x","criteria":[{"name":"c","type":"exact","expected":"x"}]}\n'
                '{"id":"one","category":"qa","input":"x","criteria":[{"name":"c","type":"exact","expected":"x"}]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetError, "duplicate task id"):
                load_dataset(path)

    def test_rejects_nonstandard_json_numbers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tasks.jsonl"
            path.write_text(
                '{"id":"one","category":"qa","input":NaN,'
                '"criteria":[{"name":"answer","type":"exact","expected":"x"}]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetError, "non-standard JSON number"):
                load_dataset(path)
            path.write_text(
                '{"id":"one","category":"qa","input":1e999,'
                '"criteria":[{"name":"answer","type":"exact","expected":"x"}]}\n',
                encoding="utf-8",
            )
            with self.assertRaisesRegex(DatasetError, "outside the finite range"):
                load_dataset(path)


class CliTests(unittest.TestCase):
    def test_json_command_preserves_flags_and_quoted_executable_paths(self):
        from argparse import Namespace

        args = Namespace(
            agent_command=None,
            agent_command_json='["C:\\\\Program Files\\\\Python\\\\python.exe", "-u", "agent.py"]',
        )
        self.assertEqual(
            _parse_agent_command(args),
            ["C:\\Program Files\\Python\\python.exe", "-u", "agent.py"],
        )

    def test_json_command_requires_non_empty_string_list(self):
        from argparse import Namespace

        args = Namespace(agent_command=None, agent_command_json='["python", 42]')
        with self.assertRaisesRegex(ValueError, "array of strings"):
            _parse_agent_command(args)

    def test_min_score_gate_controls_exit_status(self):
        import subprocess

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "tasks.jsonl"
            dataset.write_text(
                '{"id":"pass","category":"qa","input":"x",'
                '"criteria":[{"name":"answer","type":"exact","expected":"x"}]}\n'
                '{"id":"fail","category":"qa","input":"x",'
                '"criteria":[{"name":"answer","type":"exact","expected":"y"}]}\n',
                encoding="utf-8",
            )
            agent = root / "agent.py"
            agent.write_text(
                "import json, sys\n"
                "request = json.load(sys.stdin)\n"
                "json.dump({'output': request['task']['input']}, sys.stdout)\n",
                encoding="utf-8",
            )

            def run_cli(*extra):
                return subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "agent_eval.cli",
                        "run",
                        "--dataset",
                        str(dataset),
                        "--agent-command",
                        sys.executable,
                        str(agent),
                        "--output-dir",
                        str(root / "out"),
                        "--quiet",
                        *extra,
                    ],
                    capture_output=True,
                    text=True,
                )

            # Average score is 50: gate at 50 passes, gate at 80 fails,
            # and without a gate the failing attempt fails the run.
            self.assertEqual(run_cli("--min-score", "50").returncode, 0)
            gated = run_cli("--min-score", "80")
            self.assertEqual(gated.returncode, 1)
            self.assertIn("not met", gated.stdout)
            self.assertEqual(run_cli().returncode, 1)
            invalid = run_cli("--min-score", "101")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("--min-score must be between 0 and 100", invalid.stderr)

    def test_fail_on_regression_gate_controls_exit_status(self):
        import subprocess

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            dataset = root / "tasks.jsonl"
            dataset.write_text(
                '{"id":"pass","category":"qa","input":"x",'
                '"criteria":[{"name":"answer","type":"exact","expected":"x"}]}\n'
                '{"id":"fail","category":"qa","input":"x",'
                '"criteria":[{"name":"answer","type":"exact","expected":"y"}]}\n',
                encoding="utf-8",
            )
            agent = root / "agent.py"
            agent.write_text(
                "import json, sys\n"
                "request = json.load(sys.stdin)\n"
                "json.dump({'output': request['task']['input']}, sys.stdout)\n",
                encoding="utf-8",
            )

            def write_baseline(name, pass_score, fail_score):
                path = root / name
                path.write_text(
                    json.dumps(
                        {
                            "summary": {
                                "average_score": (pass_score + fail_score) / 2,
                                "task_metrics": {
                                    "pass": {"average_score": pass_score},
                                    "fail": {"average_score": fail_score},
                                },
                            }
                        }
                    ),
                    encoding="utf-8",
                )
                return path

            def run_cli(*extra):
                return subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "agent_eval.cli",
                        "run",
                        "--dataset",
                        str(dataset),
                        "--agent-command",
                        sys.executable,
                        str(agent),
                        "--output-dir",
                        str(root / "out"),
                        "--quiet",
                        *extra,
                    ],
                    capture_output=True,
                    text=True,
                )

            # Current scores are pass=100, fail=0 (average 50). Against a
            # baseline where both scored 100, "fail" regressed by 100 points:
            # the min-score gate alone passes, the regression gate fails it.
            regressed = write_baseline("regressed.json", 100, 100)
            gated = run_cli(
                "--baseline", str(regressed),
                "--fail-on-regression", "--min-score", "50",
            )
            self.assertEqual(gated.returncode, 1)
            self.assertIn("Regression gate: failed (fail -100.0", gated.stdout)
            self.assertEqual(
                run_cli("--baseline", str(regressed), "--min-score", "50").returncode,
                0,
            )
            # Same scores as the baseline: no regression, both gates pass.
            steady = write_baseline("steady.json", 100, 0)
            ok = run_cli(
                "--baseline", str(steady),
                "--fail-on-regression", "--min-score", "50",
            )
            self.assertEqual(ok.returncode, 0)
            self.assertIn("Regression gate: passed", ok.stdout)
            # The flag is meaningless without a baseline to compare against.
            invalid = run_cli("--fail-on-regression")
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("--fail-on-regression requires --baseline", invalid.stderr)


class ScoringTests(unittest.TestCase):
    def test_scores_weighted_criteria_and_json_path(self):
        task = Task(
            id="weighted",
            category="formatting",
            input={},
            criteria=(
                Criterion("valid", "json_path", True, weight=3.0, path="valid"),
                Criterion("text", "contains", "expected", weight=1.0),
            ),
        )
        score, passed, results = score_task({"valid": True, "text": "wrong"}, task)
        self.assertEqual(score, 75.0)
        self.assertFalse(passed)
        self.assertTrue(results[0].passed)

    def test_numeric_tolerance_is_applied(self):
        task = Task(
            id="tolerance",
            category="math",
            input={},
            criteria=(Criterion("close", "numeric", 10.0, tolerance=0.2),),
        )
        self.assertTrue(score_task(10.1, task)[1])
        self.assertFalse(score_task(10.3, task)[1])

    def test_exact_comparison_does_not_conflate_boolean_and_number(self):
        task = Task(
            id="typed",
            category="formatting",
            input={},
            criteria=(Criterion("boolean", "exact", True),),
        )
        self.assertFalse(score_task(1, task)[1])


class RunnerTests(unittest.TestCase):
    def test_runs_agent_using_json_protocol(self):
        task = Task(
            id="echo",
            category="qa",
            input="hello",
            criteria=(Criterion("exact", "exact", "hello"),),
        )
        code = (
            "import json,sys; request=json.load(sys.stdin); "
            "json.dump({'output':request['task']['input']},sys.stdout)"
        )
        result = run_attempt(task, [sys.executable, "-c", code], 1, 5)
        self.assertTrue(result.passed)
        self.assertEqual(result.output, "hello")
        self.assertEqual(result.error_type, None)

    def test_reports_invalid_agent_protocol(self):
        task = Task(
            id="bad",
            category="qa",
            input="x",
            criteria=(Criterion("exact", "exact", "x"),),
        )
        result = run_attempt(task, [sys.executable, "-c", "print('not json')"], 1, 5)
        self.assertEqual(result.error_type, "invalid_json")
        self.assertFalse(result.passed)

    def test_rejects_nonstandard_numbers_in_agent_response(self):
        task = Task(
            id="non-standard",
            category="qa",
            input="x",
            criteria=(Criterion("exact", "exact", "x"),),
        )
        result = run_attempt(task, [sys.executable, "-c", "print('{\"output\": NaN}')"], 1, 5)
        self.assertEqual(result.error_type, "invalid_json")
        result = run_attempt(task, [sys.executable, "-c", "print('{\"output\": 1e999}')"], 1, 5)
        self.assertEqual(result.error_type, "invalid_json")


class RecommendationTests(unittest.TestCase):
    def test_recommendations_point_to_failed_criterion(self):
        task = Task(
            id="bad-answer",
            category="math",
            input={},
            criteria=(Criterion("correct_sum", "numeric", 42),),
        )
        result = run_attempt(
            task,
            [sys.executable, "-c", "import json; print(json.dumps({'output': 0}))"],
            1,
            5,
        )
        recommendations = build_recommendations([result])
        self.assertTrue(any(item["area"] == "correct_sum" for item in recommendations))


class ReportingTests(unittest.TestCase):
    def _result(self):
        task = Task(
            id="<script>task</script>",
            category="qa",
            input="",
            criteria=(Criterion("safe", "exact", "ok"),),
        )
        attempts = [
            AttemptResult(
                task_id=task.id,
                category=task.category,
                attempt=1,
                score=100,
                passed=True,
                latency_ms=10,
                output="ok",
                criteria=[],
            ),
            AttemptResult(
                task_id=task.id,
                category=task.category,
                attempt=2,
                score=0,
                passed=False,
                latency_ms=50,
                output="<script>alert(1)</script>",
                criteria=[],
            ),
        ]
        return EvaluationResult(
            agent_command=["test-agent"],
            dataset="tasks.jsonl",
            started_at="2026-01-01T00:00:00+00:00",
            duration_seconds=1,
            attempts_per_task=2,
            attempts=attempts,
            recommendations=[],
        )

    def test_summary_includes_latency_percentiles_and_variability(self):
        summary = summarize(self._result())
        self.assertEqual(summary["median_latency_ms"], 30)
        self.assertEqual(summary["p95_latency_ms"], 50)
        self.assertEqual(summary["score_stddev"], 0)
        self.assertEqual(summary["attempt_score_stddev"], 50)
        self.assertEqual(summary["task_metrics"]["<script>task</script>"]["score_stddev"], 50)

    def test_html_escapes_task_and_agent_output(self):
        html = render_html(self._result())
        self.assertIn("&lt;script&gt;task&lt;/script&gt;", html)
        self.assertIn("&lt;script&gt;alert(1)&lt;/script&gt;", html)
        self.assertNotIn("<script>alert(1)</script>", html)

    def test_junit_contains_one_case_per_attempt(self):
        result = self._result()
        with tempfile.TemporaryDirectory() as directory:
            path = write_junit_xml(result, Path(directory) / "junit.xml")
            suite = ElementTree.parse(path).getroot()
        self.assertEqual(suite.attrib["tests"], "2")
        self.assertEqual(suite.attrib["failures"], "1")
        self.assertEqual(len(suite.findall("testcase")), 2)


if __name__ == "__main__":
    unittest.main()
