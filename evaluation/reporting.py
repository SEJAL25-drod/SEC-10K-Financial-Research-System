"""Machine-readable and human-readable evaluation report writers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping


def write_reports(report: Mapping[str, Any], reports_dir: Path) -> None:
    """Write deterministic JSON and Markdown reports."""
    reports_dir.mkdir(parents=True, exist_ok=True)
    (reports_dir / "latest.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (reports_dir / "latest.md").write_text(
        render_markdown(report),
        encoding="utf-8",
    )


def render_markdown(report: Mapping[str, Any]) -> str:
    """Render a concise deterministic Markdown evaluation summary."""
    summary = report["summary"]
    lines = [
        "# SEC 10-K Agent Evaluation Report",
        "",
        f"Dataset version: `{report['dataset_version']}`",
        f"Dataset size: **{report['dataset_size']}**",
        "",
        "## Overall Summary",
        "",
        f"- Completed: {summary['completed_questions']}",
        f"- Passed: {summary['passed_questions']}",
        f"- Failed: {summary['failed_questions']}",
        f"- Insufficient evidence: {summary['insufficient_evidence_questions']}",
        f"- Runtime errors: {summary['runtime_errors']}",
        "",
        "## Query, Grounding, Citation, and Answer Metrics",
        "",
    ]
    for name, value in report["query_and_answer_metrics"].items():
        lines.append(f"- {name}: {value if value is not None else 'not measured'}")
    lines.extend(["", "## Retrieval Metrics", ""])
    for name, value in report["retrieval_metrics"].items():
        lines.append(f"- {name}: {value if value is not None else 'not measured'}")
    lines.extend(["", "## Failures", ""])
    failures = report["failures"]
    if not failures:
        lines.append("No failed cases.")
    else:
        for case in failures:
            lines.extend(
                [
                    f"### {case['id']}",
                    "",
                    f"- Question: {case['question']}",
                    f"- Stage: {case['stage_of_failure']}",
                    f"- Exception: {case['exception']}",
                    "",
                ]
            )
    return "\n".join(lines).rstrip() + "\n"
