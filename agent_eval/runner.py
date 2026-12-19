"""Safe subprocess adapter for command-line agents."""

from __future__ import annotations

import json
import subprocess
import time
from typing import Any

from agent_eval.dataset import strict_json_loads
from agent_eval.models import AttemptResult, Task
from agent_eval.scoring import score_task


def run_attempt(
    task: Task,
    command: list[str],
    attempt: int,
    timeout_seconds: float,
) -> AttemptResult:
    """Send one JSON request to an agent and score its JSON response."""
    request = {
        "task": {
            "id": task.id,
            "category": task.category,
            "input": task.input,
            "context": task.context,
        }
    }
    started = time.perf_counter()
    try:
        completed = subprocess.run(
            command,
            input=json.dumps(request, ensure_ascii=False),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_seconds,
            check=False,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return AttemptResult(
            task_id=task.id,
            category=task.category,
            attempt=attempt,
            score=0.0,
            passed=False,
            latency_ms=latency_ms,
            error=f"Agent exceeded the {timeout_seconds:g}s timeout",
            error_type="timeout",
        )
    except OSError as exc:
        latency_ms = (time.perf_counter() - started) * 1000
        return AttemptResult(
            task_id=task.id,
            category=task.category,
            attempt=attempt,
            score=0.0,
            passed=False,
            latency_ms=latency_ms,
            error=f"Could not start agent: {exc}",
            error_type="launch_error",
        )

    latency_ms = (time.perf_counter() - started) * 1000
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"Agent exited with code {completed.returncode}"
        return AttemptResult(
            task_id=task.id,
            category=task.category,
            attempt=attempt,
            score=0.0,
            passed=False,
            latency_ms=latency_ms,
            error=detail[-2000:],
            error_type="nonzero_exit",
        )
    try:
        response: Any = strict_json_loads(completed.stdout)
    except (json.JSONDecodeError, ValueError) as exc:
        return AttemptResult(
            task_id=task.id,
            category=task.category,
            attempt=attempt,
            score=0.0,
            passed=False,
            latency_ms=latency_ms,
            error=f"Agent stdout must be one JSON response: {getattr(exc, 'msg', str(exc))}",
            error_type="invalid_json",
        )
    if not isinstance(response, dict) or "output" not in response:
        return AttemptResult(
            task_id=task.id,
            category=task.category,
            attempt=attempt,
            score=0.0,
            passed=False,
            latency_ms=latency_ms,
            output=response,
            error="Agent response must be a JSON object containing 'output'",
            error_type="invalid_response",
        )
    metrics = response.get("metrics", {})
    if not isinstance(metrics, dict):
        return AttemptResult(
            task_id=task.id,
            category=task.category,
            attempt=attempt,
            score=0.0,
            passed=False,
            latency_ms=latency_ms,
            output=response["output"],
            error="Agent response 'metrics' must be a JSON object",
            error_type="invalid_response",
        )

    score, passed, criteria = score_task(response["output"], task)
    return AttemptResult(
        task_id=task.id,
        category=task.category,
        attempt=attempt,
        score=score,
        passed=passed,
        latency_ms=latency_ms,
        output=response["output"],
        criteria=criteria,
        agent_metrics=metrics,
    )
