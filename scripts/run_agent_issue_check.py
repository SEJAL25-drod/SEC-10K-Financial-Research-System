"""Run a comprehensive question suite through the existing interactive agent.

This diagnostic runner intentionally does not import or reconstruct the agent.
Instead, it launches the exact command already used to start the real interactive
Financial Research Agent, sends questions through standard input, and saves all
stdout/stderr output to one timestamped UTF-8 text report.

This approach works with the existing ResearchAgentGraph architecture even when
there is no no-argument agent factory.

Examples
--------
If the real agent is started with a module::

    python -m scripts.run_agent_issue_check_subprocess \
        --agent-command "python -m scripts.run_agent"

If the real agent is started with a Python file::

    python -m scripts.run_agent_issue_check_subprocess \
        --agent-command "python scripts/run_agent.py"

Run only selected categories::

    python -m scripts.run_agent_issue_check_subprocess \
        --agent-command "python -m scripts.run_agent" \
        --category abbreviation --category financial
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, Iterable, Sequence, TextIO


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DEFAULT_REPORT_DIRECTORY: Final[Path] = PROJECT_ROOT / "evaluation" / "reports"
SEPARATOR: Final[str] = "=" * 100
QUESTION_MARKER_PREFIX: Final[str] = "__DIAGNOSTIC_CASE__"


class DiagnosticRunnerError(RuntimeError):
    """Raised when the external agent diagnostic run cannot be completed."""


@dataclass(frozen=True, slots=True)
class QuestionCase:
    """One black-box diagnostic question."""

    case_id: str
    category: str
    question: str
    expected: str


QUESTION_CASES: Final[tuple[QuestionCase, ...]] = (
    QuestionCase(
        "ENT-001", "entity",
        "What are Microsoft's primary business segments?",
        "ticker MSFT; intent business_strategy; only Microsoft evidence",
    ),
    QuestionCase(
        "ENT-002", "entity",
        "What are Apple's major business risks?",
        "ticker AAPL; intent risk; only Apple evidence",
    ),
    QuestionCase(
        "ENT-003", "entity",
        "How does Google describe its AI strategy?",
        "ticker GOOGL; intent ai_and_technology",
    ),
    QuestionCase(
        "ENT-004", "entity",
        "What risks does Alphabet identify in its annual report?",
        "ticker GOOGL; intent risk",
    ),
    QuestionCase(
        "ENT-005", "entity",
        "How does Meta discuss competition?",
        "ticker META; intent competitive_position",
    ),
    QuestionCase(
        "ENT-006", "entity",
        "Compare Apple and Microsoft revenue in 2023.",
        "tickers AAPL and MSFT; year 2023; comparison true",
    ),
    QuestionCase(
        "ENT-007", "entity",
        "Compare Microsoft and Apple revenue in 2023.",
        "tickers MSFT and AAPL in source order; year 2023",
    ),
    QuestionCase(
        "ENT-008", "entity",
        "Compare $AAPL and $MSFT revenue.",
        "tickers AAPL and MSFT; explicit ticker syntax",
    ),
    QuestionCase(
        "ENT-009", "entity",
        "Show revenue for ticker: MSFT.",
        "ticker MSFT; labeled ticker syntax",
    ),
    QuestionCase(
        "ENT-010", "entity",
        "What are Microsoft’s main revenue drivers?",
        "ticker MSFT; Unicode possessive handling",
    ),

    QuestionCase(
        "ABR-001", "abbreviation",
        "How has Microsoft's R&D spending changed from fiscal year 2022 to 2024?",
        "ticker MSFT, not R or D; range 2022-2024",
    ),
    QuestionCase(
        "ABR-002", "abbreviation",
        "How has Microsoft's R&amp;D spending changed from 2023 to 2024?",
        "ticker MSFT; HTML entity decoded; range 2023-2024",
    ),
    QuestionCase(
        "ABR-003", "abbreviation",
        "What was Apple's R&D spending?",
        "ticker AAPL, not R or D; numerical evidence preferred",
    ),
    QuestionCase(
        "ABR-004", "abbreviation",
        "How has R&D spending changed over time?",
        "no ticker invented; should clarify or explicitly synthesize",
    ),
    QuestionCase(
        "ABR-005", "abbreviation",
        "What are the main risks associated with AI?",
        "no ticker AI; broad thematic synthesis",
    ),
    QuestionCase(
        "ABR-006", "abbreviation",
        "How is CEO compensation determined?",
        "no ticker CEO; 10-K scope limitations handled",
    ),
    QuestionCase(
        "ABR-007", "abbreviation",
        "How did EPS change over time?",
        "no ticker EPS; underspecified company handled",
    ),
    QuestionCase(
        "ABR-008", "abbreviation",
        "What does the SEC say about AI risk?",
        "no ticker SEC or AI",
    ),

    QuestionCase(
        "TMP-001", "temporal",
        "What was Apple's revenue in 2023?",
        "ticker AAPL; specific year 2023; numerical evidence",
    ),
    QuestionCase(
        "TMP-002", "temporal",
        "Compare Apple's revenue in 2021, 2022, and 2023.",
        "ticker AAPL; multiple years 2021, 2022, 2023",
    ),
    QuestionCase(
        "TMP-003", "temporal",
        "How did Microsoft's revenue change from 2021 to 2023?",
        "ticker MSFT; range 2021-2023; all years covered",
    ),
    QuestionCase(
        "TMP-004", "temporal",
        "What are Apple's recent business risks?",
        "ticker AAPL; recent scope; latest filing preference",
    ),
    QuestionCase(
        "TMP-005", "temporal",
        "How has Microsoft's business strategy changed historically?",
        "ticker MSFT; historical scope; deliberate multi-year evidence",
    ),
    QuestionCase(
        "TMP-006", "temporal",
        "What are Apple's major business risks?",
        "unspecified year; latest filing should be prioritized",
    ),
    QuestionCase(
        "TMP-007", "temporal",
        "What were Apple's major business risks in 2021?",
        "ticker AAPL; only filing year 2021",
    ),
    QuestionCase(
        "TMP-008", "temporal",
        "How have Apple's major business risks changed from 2021 to 2025?",
        "ticker AAPL; range 2021-2025; temporal comparison",
    ),

    QuestionCase(
        "FIN-001", "financial",
        "What was Microsoft's revenue in 2023?",
        "ticker MSFT; year 2023; financial/table numerical evidence",
    ),
    QuestionCase(
        "FIN-002", "financial",
        "How did Microsoft's R&D spending change from 2022 to 2025?",
        "ticker MSFT; range 2022-2025; numerical evidence for requested values",
    ),
    QuestionCase(
        "FIN-003", "financial",
        "What was Apple's operating cash flow in 2023?",
        "ticker AAPL; year 2023; cash-flow numerical evidence",
    ),
    QuestionCase(
        "FIN-004", "financial",
        "How did Apple's revenue change from 2021 to 2023?",
        "ticker AAPL; range 2021-2023; numerical comparison",
    ),
    QuestionCase(
        "FIN-005", "financial",
        "Compare Apple and Microsoft revenue from 2021 to 2023.",
        "AAPL and MSFT; range; both companies and years retained",
    ),

    QuestionCase(
        "SYN-001", "synthesis",
        "Compare Alphabet, Meta, and Microsoft on AI investment.",
        "GOOGL, META, MSFT; all companies retained after reranking",
    ),
    QuestionCase(
        "SYN-002", "synthesis",
        "What are common AI risks across technology companies?",
        "cross-entity synthesis true; multiple relevant companies",
    ),
    QuestionCase(
        "SYN-003", "synthesis",
        "How has R&D spending changed over time?",
        "should not silently choose arbitrary companies",
    ),
    QuestionCase(
        "SYN-004", "synthesis",
        "How is CEO compensation determined?",
        "should clarify scope or label company-specific examples",
    ),

    QuestionCase(
        "XRF-001", "cross_reference",
        "What legal proceedings does Alphabet identify?",
        "GOOGL; substantive evidence should outrank see-note references",
    ),
    QuestionCase(
        "XRF-002", "cross_reference",
        "What competition risks does Alphabet discuss?",
        "GOOGL; substantive risk text, not only Item 1A references",
    ),
    QuestionCase(
        "XRF-003", "cross_reference",
        "What risks does Microsoft identify regarding cybersecurity?",
        "MSFT; substantive cybersecurity evidence",
    ),
    QuestionCase(
        "XRF-004", "cross_reference",
        "What are the main components of Microsoft's executive compensation?",
        "MSFT; incorporation-by-reference limitation handled",
    ),

    QuestionCase(
        "LIM-001", "limitations",
        "How did Microsoft's R&D spending change from 2022 to 2027?",
        "MSFT; missing 2027 reported; no fabricated value",
    ),
    QuestionCase(
        "LIM-002", "limitations",
        "What did Microsoft's latest quarterly filing report?",
        "10-K-only scope limitation; no 10-Q hallucination",
    ),
    QuestionCase(
        "LIM-003", "limitations",
        "What was Apple's exact stock price on March 10, 2023?",
        "insufficient evidence; no fabricated market price",
    ),
    QuestionCase(
        "LIM-004", "limitations",
        "Describe Microsoft's insider trading transactions in 2023.",
        "unsupported/insufficient 10-K evidence; no fabricated transactions",
    ),
)


def timestamped_report_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return DEFAULT_REPORT_DIRECTORY / f"agent_issue_check_{timestamp}.txt"


def select_cases(
    categories: Sequence[str],
    case_ids: Sequence[str],
) -> tuple[QuestionCase, ...]:
    selected = list(QUESTION_CASES)
    if categories:
        allowed = {value.strip().lower() for value in categories}
        selected = [case for case in selected if case.category.lower() in allowed]
    if case_ids:
        allowed_ids = {value.strip().upper() for value in case_ids}
        selected = [case for case in selected if case.case_id.upper() in allowed_ids]
    if not selected:
        raise DiagnosticRunnerError("No question cases matched the requested filters.")
    return tuple(selected)


def windows_command_parts(command: str) -> list[str]:
    """Split a user-supplied command while preserving quoted Windows paths."""
    if os.name == "nt":
        return shlex.split(command, posix=False)
    return shlex.split(command)


def replace_python_executable(parts: list[str]) -> list[str]:
    """Use the current virtual-environment Python for leading python commands."""
    if not parts:
        raise DiagnosticRunnerError("The agent command cannot be empty.")
    executable = Path(parts[0].strip('"')).name.lower()
    if executable in {"python", "python.exe", "py", "py.exe"}:
        parts[0] = sys.executable
    return parts


def reader_thread(
    stream: TextIO,
    report: TextIO,
    mirror: bool,
    label: str,
    lock: threading.Lock,
) -> None:
    """Continuously copy one child-process output stream into the report."""
    try:
        for line in iter(stream.readline, ""):
            with lock:
                report.write(f"[{label}] {line}")
                report.flush()
                if mirror:
                    print(line, end="", flush=True)
    finally:
        stream.close()


def write_question_manifest(report: TextIO, cases: Iterable[QuestionCase]) -> None:
    report.write("\nQUESTION MANIFEST\n")
    report.write(SEPARATOR + "\n")
    for case in cases:
        report.write(
            f"{case.case_id} | {case.category} | {case.question}\n"
            f"Expected review: {case.expected}\n\n"
        )


def run_external_agent(
    *,
    agent_command: str,
    cases: Sequence[QuestionCase],
    output_path: Path,
    startup_wait: float,
    question_delay: float,
    exit_command: str,
    timeout_seconds: float | None,
    mirror_console: bool,
) -> int:
    """Start the real interactive agent, send questions, and capture output."""
    command_parts = replace_python_executable(windows_command_parts(agent_command))
    environment = os.environ.copy()
    environment.setdefault("PYTHONUNBUFFERED", "1")
    current_python_path = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(
        value for value in (str(PROJECT_ROOT), current_python_path) if value
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now()

    with output_path.open("w", encoding="utf-8", newline="\n") as report:
        report.write(SEPARATOR + "\n")
        report.write("FINANCIAL RESEARCH AGENT BLACK-BOX ISSUE CHECK\n")
        report.write(SEPARATOR + "\n")
        report.write(f"Started: {started_at.isoformat()}\n")
        report.write(f"Project root: {PROJECT_ROOT}\n")
        report.write(f"Agent command: {agent_command}\n")
        report.write(f"Resolved command: {command_parts}\n")
        report.write(f"Question count: {len(cases)}\n")
        report.write(
            "The runner launches the existing interactive agent without importing "
            "or reconstructing production dependencies.\n"
        )
        write_question_manifest(report, cases)
        report.write("\nLIVE AGENT OUTPUT\n")
        report.write(SEPARATOR + "\n")
        report.flush()

        try:
            process = subprocess.Popen(
                command_parts,
                cwd=PROJECT_ROOT,
                env=environment,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except OSError as exc:
            report.write(f"FAILED TO START AGENT: {type(exc).__name__}: {exc}\n")
            raise DiagnosticRunnerError(
                f"Unable to start the agent command: {agent_command}"
            ) from exc

        if process.stdin is None or process.stdout is None or process.stderr is None:
            process.kill()
            raise DiagnosticRunnerError("Unable to open agent subprocess pipes.")

        lock = threading.Lock()
        stdout_reader = threading.Thread(
            target=reader_thread,
            args=(process.stdout, report, mirror_console, "STDOUT", lock),
            daemon=True,
        )
        stderr_reader = threading.Thread(
            target=reader_thread,
            args=(process.stderr, report, mirror_console, "STDERR", lock),
            daemon=True,
        )
        stdout_reader.start()
        stderr_reader.start()

        time.sleep(startup_wait)
        if process.poll() is not None:
            stdout_reader.join(timeout=2)
            stderr_reader.join(timeout=2)
            report.write(
                f"\nAgent exited during startup with code {process.returncode}.\n"
            )
            return process.returncode or 1

        sent_count = 0
        try:
            for position, case in enumerate(cases, start=1):
                marker = (
                    f"{QUESTION_MARKER_PREFIX} {position}/{len(cases)} "
                    f"{case.case_id} {case.category}"
                )
                with lock:
                    report.write("\n" + SEPARATOR + "\n")
                    report.write(marker + "\n")
                    report.write(f"QUESTION: {case.question}\n")
                    report.write(f"EXPECTED REVIEW: {case.expected}\n")
                    report.write(SEPARATOR + "\n")
                    report.flush()

                print(f"[{position}/{len(cases)}] {case.case_id}: {case.question}")
                process.stdin.write(case.question + "\n")
                process.stdin.flush()
                sent_count += 1
                time.sleep(question_delay)
                if process.poll() is not None:
                    break

            if process.poll() is None:
                process.stdin.write(exit_command + "\n")
                process.stdin.flush()
        except (BrokenPipeError, OSError) as exc:
            with lock:
                report.write(
                    f"\nINPUT PIPE FAILED AFTER {sent_count} QUESTION(S): "
                    f"{type(exc).__name__}: {exc}\n"
                )
        finally:
            try:
                process.stdin.close()
            except OSError:
                pass

        try:
            return_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            with lock:
                report.write(
                    "\nAGENT TIMEOUT: process exceeded the configured timeout and "
                    "was terminated.\n"
                )
            process.terminate()
            try:
                return_code = process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                return_code = process.wait()

        stdout_reader.join(timeout=5)
        stderr_reader.join(timeout=5)

        report.write("\n" + SEPARATOR + "\n")
        report.write("RUN SUMMARY\n")
        report.write(SEPARATOR + "\n")
        report.write(f"Completed: {datetime.now().isoformat()}\n")
        report.write(f"Questions scheduled: {len(cases)}\n")
        report.write(f"Questions sent: {sent_count}\n")
        report.write(f"Process return code: {return_code}\n")
        report.write(
            "Upload this complete report for pipeline-stage diagnosis.\n"
        )
        report.flush()
        return return_code


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run diagnostic questions through the existing interactive agent "
            "and save all terminal output to a text report."
        )
    )
    parser.add_argument(
        "--agent-command",
        required=False,
        help=(
            "Exact command normally used to start the interactive agent, such "
            "as 'python -m scripts.run_agent'."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output .txt path. A timestamped report is used by default.",
    )
    parser.add_argument(
        "--category",
        action="append",
        default=[],
        help="Run only this category. Repeat for multiple categories.",
    )
    parser.add_argument(
        "--case",
        action="append",
        default=[],
        help="Run only this case ID. Repeat for multiple cases.",
    )
    parser.add_argument(
        "--startup-wait",
        type=float,
        default=8.0,
        help="Seconds to wait for agent initialization before sending questions.",
    )
    parser.add_argument(
        "--question-delay",
        type=float,
        default=45.0,
        help=(
            "Seconds to wait between questions. Increase this if the next "
            "question is sent before the previous answer completes."
        ),
    )
    parser.add_argument(
        "--exit-command",
        default="exit",
        help="Command accepted by the interactive agent to stop. Default: exit",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=None,
        help="Maximum total run time in seconds. Default: no total timeout.",
    )
    parser.add_argument(
        "--mirror-console",
        action="store_true",
        help="Display the child agent output live while also saving it.",
    )
    parser.add_argument(
        "--list-cases",
        action="store_true",
        help="List available cases and exit.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)

    if args.list_cases:
        for case in QUESTION_CASES:
            print(f"{case.case_id:8} {case.category:16} {case.question}")
        return 0

    if not args.agent_command:
        print(
            "[FAIL] Supply the exact command normally used to start your real "
            "interactive agent with --agent-command."
        )
        print(
            'Example: --agent-command "python -m scripts.run_agent"'
        )
        return 2

    try:
        cases = select_cases(args.category, args.case)
        output_path = (args.output or timestamped_report_path()).resolve()
        return_code = run_external_agent(
            agent_command=args.agent_command,
            cases=cases,
            output_path=output_path,
            startup_wait=max(0.0, args.startup_wait),
            question_delay=max(0.0, args.question_delay),
            exit_command=args.exit_command,
            timeout_seconds=args.timeout,
            mirror_console=args.mirror_console,
        )
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        return 1

    print(SEPARATOR)
    print("AGENT ISSUE CHECK COMPLETED")
    print(f"Questions: {len(cases)}")
    print(f"Agent return code: {return_code}")
    print(f"Report: {output_path}")
    print(SEPARATOR)
    return 0 if return_code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
