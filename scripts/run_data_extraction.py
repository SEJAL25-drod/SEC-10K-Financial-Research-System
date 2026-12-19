"""Run every offline SEC 10-K data-extraction stage.

This script runs the project's existing extraction programs in this order:

1. Financial statement extraction
   Produces income_statement.json, balance_sheet.json, and cash_flow.json.
2. Filing text and HTML-table extraction
   Produces filing_10k.html, text_sections.json, and tables.json.
3. Narrative separation
   Produces separated_text.json.
4. Output validation
   Confirms that each discovered ticker/year directory is complete.

Each extraction program is executed in an isolated Python subprocess. This is
intentional because the current extractor files contain executable module-level
loops and should not be imported into the orchestration process.

Examples
--------
Run using explicitly configured extractor files:

    python -m scripts.run_data_extraction \
        --financial-extractor ingestion/financial_extractor.py \
        --text-extractor ingestion/text_extractor.py \
        --narrative-separator ingestion/text_separator.py

Run and validate only AAPL and MSFT:

    python -m scripts.run_data_extraction \
        --financial-extractor ingestion/financial_extractor.py \
        --text-extractor ingestion/text_extractor.py \
        --narrative-separator ingestion/text_separator.py \
        --ticker AAPL --ticker MSFT

Skip a stage whose outputs already exist:

    python -m scripts.run_data_extraction \
        --skip-financial \
        --text-extractor ingestion/text_extractor.py \
        --narrative-separator ingestion/text_separator.py
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Sequence


LOGGER: Final[logging.Logger] = logging.getLogger("run_data_extraction")
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIRECTORY: Final[Path] = PROJECT_ROOT / "sec_data"
DEFAULT_REPORT_PATH: Final[Path] = (
    PROJECT_ROOT / "sec_data" / "extraction_report.json"
)

REQUIRED_JSON_FILES: Final[tuple[str, ...]] = (
    "text_sections.json",
    "separated_text.json",
    "tables.json",
    "income_statement.json",
    "balance_sheet.json",
    "cash_flow.json",
)

OPTIONAL_FILES: Final[tuple[str, ...]] = ("filing_10k.html",)


class ExtractionRunnerError(RuntimeError):
    """Base error raised by the extraction orchestrator."""


class ExtractionConfigurationError(ExtractionRunnerError):
    """Raised when extraction runner configuration is invalid."""


class ExtractionStageError(ExtractionRunnerError):
    """Raised when an extraction subprocess fails."""


class ExtractionOutputError(ExtractionRunnerError):
    """Raised when expected extraction outputs are incomplete or invalid."""


@dataclass(frozen=True, slots=True)
class ExtractionStage:
    """One existing extraction Python program."""

    name: str
    script_path: Path
    enabled: bool = True


@dataclass(frozen=True, slots=True)
class StageExecutionResult:
    """Result of running one extraction stage."""

    name: str
    script_path: str
    started_at: datetime
    completed_at: datetime
    return_code: int
    status: str

    def to_json_dict(self) -> dict[str, object]:
        return {
            "name": self.name,
            "script_path": self.script_path,
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "return_code": self.return_code,
            "status": self.status,
        }


@dataclass(frozen=True, slots=True)
class FilingValidationResult:
    """Validation result for one ticker/year extraction directory."""

    ticker: str
    directory_year: int
    filing_year: int | None
    directory: str
    complete: bool
    required_files: tuple[str, ...]
    optional_files_found: tuple[str, ...]
    missing_files: tuple[str, ...]
    invalid_files: tuple[str, ...]

    def to_json_dict(self) -> dict[str, object]:
        return {
            "ticker": self.ticker,
            "directory_year": self.directory_year,
            "filing_year": self.filing_year,
            "directory": self.directory,
            "complete": self.complete,
            "required_files": list(self.required_files),
            "optional_files_found": list(self.optional_files_found),
            "missing_files": list(self.missing_files),
            "invalid_files": list(self.invalid_files),
        }


class DataExtractionRunner:
    """Run existing extractors and validate the complete extraction corpus."""

    def __init__(
        self,
        *,
        data_directory: Path,
        report_path: Path,
        stages: Sequence[ExtractionStage],
        tickers: Sequence[str] = (),
        years: Sequence[int] = (),
        continue_on_error: bool = False,
        require_html: bool = False,
    ) -> None:
        self._data_directory = data_directory.resolve()
        self._report_path = report_path.resolve()
        self._stages = tuple(stages)
        self._tickers = self._normalize_tickers(tickers)
        self._years = self._normalize_years(years)
        self._continue_on_error = continue_on_error
        self._require_html = require_html

    def run(self) -> dict[str, object]:
        """Execute enabled stages, validate outputs, and write a report."""
        pipeline_started = datetime.now(UTC)
        self._validate_configuration()

        stage_results: list[StageExecutionResult] = []
        stage_failures: list[str] = []

        for index, stage in enumerate(self._stages, start=1):
            if not stage.enabled:
                LOGGER.info("Skipping disabled stage: %s", stage.name)
                stage_results.append(
                    StageExecutionResult(
                        name=stage.name,
                        script_path=str(stage.script_path),
                        started_at=datetime.now(UTC),
                        completed_at=datetime.now(UTC),
                        return_code=0,
                        status="skipped",
                    )
                )
                continue

            LOGGER.info(
                "Running extraction stage %d/%d: %s",
                index,
                len(self._stages),
                stage.name,
            )
            try:
                stage_results.append(self._run_stage(stage))
            except ExtractionStageError as exc:
                stage_failures.append(str(exc))
                LOGGER.exception("Extraction stage failed: %s", stage.name)
                if not self._continue_on_error:
                    report = self._make_report(
                        pipeline_started=pipeline_started,
                        stage_results=stage_results,
                        filing_results=(),
                        stage_failures=tuple(stage_failures),
                        validation_error=str(exc),
                    )
                    self._write_report(report)
                    raise

        filing_results = self._validate_outputs()
        incomplete = tuple(result for result in filing_results if not result.complete)

        validation_error = None
        if incomplete:
            validation_error = (
                f"{len(incomplete)} filing directorie(s) are incomplete or invalid."
            )

        report = self._make_report(
            pipeline_started=pipeline_started,
            stage_results=tuple(stage_results),
            filing_results=filing_results,
            stage_failures=tuple(stage_failures),
            validation_error=validation_error,
        )
        self._write_report(report)
        self._log_summary(report)

        if stage_failures:
            raise ExtractionStageError(
                "One or more extraction stages failed: "
                + " | ".join(stage_failures)
            )
        if incomplete:
            details = "; ".join(
                f"{item.ticker}/{item.directory_year}: "
                f"missing={list(item.missing_files)}, "
                f"invalid={list(item.invalid_files)}"
                for item in incomplete
            )
            raise ExtractionOutputError(
                "Extraction output validation failed. " + details
            )
        return report

    def _validate_configuration(self) -> None:
        """Validate data, report, and enabled extractor paths."""
        if self._data_directory.exists() and not self._data_directory.is_dir():
            raise ExtractionConfigurationError(
                f"Data output path is not a directory: {self._data_directory}"
            )
        self._data_directory.mkdir(parents=True, exist_ok=True)

        enabled_stages = tuple(stage for stage in self._stages if stage.enabled)
        if not enabled_stages:
            LOGGER.warning(
                "All extraction stages are disabled; only output validation will run."
            )
        for stage in enabled_stages:
            if not stage.script_path.exists():
                raise ExtractionConfigurationError(
                    f"{stage.name} script was not found: {stage.script_path}"
                )
            if not stage.script_path.is_file():
                raise ExtractionConfigurationError(
                    f"{stage.name} path is not a file: {stage.script_path}"
                )
            if stage.script_path.suffix.lower() != ".py":
                raise ExtractionConfigurationError(
                    f"{stage.name} must be a Python file: {stage.script_path}"
                )

    def _run_stage(self, stage: ExtractionStage) -> StageExecutionResult:
        """Execute one extractor in a project-root subprocess."""
        started_at = datetime.now(UTC)
        environment = os.environ.copy()
        environment.setdefault("PYTHONUNBUFFERED", "1")
        current_python_path = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = os.pathsep.join(
            part for part in (str(PROJECT_ROOT), current_python_path) if part
        )

        try:
            completed = subprocess.run(
                [sys.executable, str(stage.script_path)],
                cwd=PROJECT_ROOT,
                env=environment,
                check=False,
            )
        except OSError as exc:
            raise ExtractionStageError(
                f"Unable to start extraction stage '{stage.name}'."
            ) from exc

        result = StageExecutionResult(
            name=stage.name,
            script_path=str(stage.script_path),
            started_at=started_at,
            completed_at=datetime.now(UTC),
            return_code=completed.returncode,
            status="passed" if completed.returncode == 0 else "failed",
        )
        if completed.returncode != 0:
            raise ExtractionStageError(
                f"Stage '{stage.name}' failed with exit code "
                f"{completed.returncode}."
            )
        LOGGER.info("Extraction stage passed: %s", stage.name)
        return result

    def _validate_outputs(self) -> tuple[FilingValidationResult, ...]:
        """Validate required files and basic JSON contracts per filing."""
        results: list[FilingValidationResult] = []

        if not self._data_directory.exists():
            raise ExtractionOutputError(
                f"Data directory does not exist: {self._data_directory}"
            )

        for ticker_directory in sorted(self._data_directory.iterdir()):
            if not ticker_directory.is_dir():
                continue
            ticker = ticker_directory.name.strip().upper()
            if self._tickers and ticker not in self._tickers:
                continue

            for year_directory in sorted(ticker_directory.iterdir()):
                if not year_directory.is_dir() or not year_directory.name.isdigit():
                    continue
                directory_year = int(year_directory.name)
                if self._years and directory_year not in self._years:
                    continue
                results.append(
                    self._validate_filing_directory(
                        ticker=ticker,
                        directory_year=directory_year,
                        directory=year_directory,
                    )
                )

        if not results:
            filters: list[str] = []
            if self._tickers:
                filters.append(f"tickers={self._tickers}")
            if self._years:
                filters.append(f"years={self._years}")
            filter_text = f" for {', '.join(filters)}" if filters else ""
            raise ExtractionOutputError(
                "No ticker/year extraction directories were found under "
                f"{self._data_directory}{filter_text}."
            )
        return tuple(results)

    def _validate_filing_directory(
        self,
        *,
        ticker: str,
        directory_year: int,
        directory: Path,
    ) -> FilingValidationResult:
        missing: list[str] = []
        invalid: list[str] = []
        fiscal_years: list[int] = []

        required_files = list(REQUIRED_JSON_FILES)
        if self._require_html:
            required_files.append("filing_10k.html")

        for filename in required_files:
            path = directory / filename
            if not path.exists() or not path.is_file():
                missing.append(filename)
                continue
            if path.stat().st_size <= 0:
                invalid.append(filename)
                continue
            if filename.endswith(".json"):
                try:
                    payload = self._read_json(path)
                    self._validate_json_contract(filename, payload)
                    fiscal_year = self._extract_fiscal_year(filename, payload)
                    if fiscal_year is not None:
                        fiscal_years.append(fiscal_year)
                    payload_ticker = self._extract_ticker(filename, payload)
                    if payload_ticker and payload_ticker.upper() != ticker:
                        invalid.append(
                            f"{filename} (ticker={payload_ticker}, expected={ticker})"
                        )
                except (OSError, UnicodeError, json.JSONDecodeError, ValueError) as exc:
                    invalid.append(f"{filename} ({exc})")

        resolved_fiscal_year = max(fiscal_years) if fiscal_years else None
        if resolved_fiscal_year is not None and resolved_fiscal_year != directory_year:
            invalid.append(
                "fiscal_year "
                f"(data={resolved_fiscal_year}, directory={directory_year})"
            )

        optional_found = tuple(
            filename
            for filename in OPTIONAL_FILES
            if (directory / filename).is_file()
            and (directory / filename).stat().st_size > 0
        )
        complete = not missing and not invalid
        LOGGER.info(
            "Validated %s/%d: complete=%s, missing=%d, invalid=%d",
            ticker,
            directory_year,
            complete,
            len(missing),
            len(invalid),
        )
        return FilingValidationResult(
            ticker=ticker,
            directory_year=directory_year,
            filing_year=resolved_fiscal_year,
            directory=str(directory.resolve()),
            complete=complete,
            required_files=tuple(required_files),
            optional_files_found=optional_found,
            missing_files=tuple(missing),
            invalid_files=tuple(invalid),
        )

    @staticmethod
    def _read_json(path: Path) -> object:
        with path.open("r", encoding="utf-8") as stream:
            return json.load(stream)

    @staticmethod
    def _validate_json_contract(filename: str, payload: object) -> None:
        """Validate only the extraction-level outer JSON structure."""
        if filename == "separated_text.json":
            if not isinstance(payload, list):
                raise ValueError("expected a JSON array")
            return
        if filename == "tables.json":
            if not isinstance(payload, list):
                raise ValueError("expected a JSON array")
            return
        if not isinstance(payload, dict):
            raise ValueError("expected a JSON object")

        if filename == "text_sections.json":
            if not isinstance(payload.get("sections"), dict):
                raise ValueError("missing object field 'sections'")
            return

        if filename in {
            "income_statement.json",
            "balance_sheet.json",
            "cash_flow.json",
        }:
            if not isinstance(payload.get("rows"), list):
                raise ValueError("missing array field 'rows'")
            if not payload.get("statement_type"):
                raise ValueError("missing field 'statement_type'")

    @staticmethod
    def _extract_ticker(filename: str, payload: object) -> str | None:
        if isinstance(payload, dict):
            ticker = payload.get("ticker")
            return ticker.strip() if isinstance(ticker, str) and ticker.strip() else None
        if filename == "separated_text.json" and isinstance(payload, list) and payload:
            first = payload[0]
            if isinstance(first, dict):
                ticker = first.get("ticker")
                return ticker.strip() if isinstance(ticker, str) and ticker.strip() else None
        return None

    @staticmethod
    def _extract_fiscal_year(filename: str, payload: object) -> int | None:
        if isinstance(payload, dict):
            value = payload.get("fiscal_year")
            if value is not None:
                try:
                    return int(value)
                except (TypeError, ValueError):
                    raise ValueError(f"invalid fiscal_year={value!r}")
            date_value = payload.get("date") or payload.get("filing_date")
            if isinstance(date_value, str) and len(date_value) >= 4:
                # filing date is only a fallback. Financial statement fiscal_year
                # is authoritative when present.
                prefix = date_value[:4]
                if prefix.isdigit():
                    return int(prefix)
        if filename == "separated_text.json" and isinstance(payload, list) and payload:
            first = payload[0]
            if isinstance(first, dict):
                date_value = first.get("date")
                if isinstance(date_value, str) and date_value[:4].isdigit():
                    return int(date_value[:4])
        return None

    def _make_report(
        self,
        *,
        pipeline_started: datetime,
        stage_results: Sequence[StageExecutionResult],
        filing_results: Sequence[FilingValidationResult],
        stage_failures: tuple[str, ...],
        validation_error: str | None,
    ) -> dict[str, object]:
        completed_count = sum(item.complete for item in filing_results)
        status = (
            "passed"
            if not stage_failures
            and validation_error is None
            and completed_count == len(filing_results)
            else "failed"
        )
        return {
            "status": status,
            "started_at": pipeline_started.isoformat(),
            "completed_at": datetime.now(UTC).isoformat(),
            "project_root": str(PROJECT_ROOT),
            "data_directory": str(self._data_directory),
            "ticker_filter": list(self._tickers),
            "year_filter": list(self._years),
            "required_json_files": list(REQUIRED_JSON_FILES),
            "require_html": self._require_html,
            "summary": {
                "stage_count": len(stage_results),
                "stage_failure_count": len(stage_failures),
                "filing_directory_count": len(filing_results),
                "complete_filing_count": completed_count,
                "incomplete_filing_count": len(filing_results) - completed_count,
            },
            "stage_failures": list(stage_failures),
            "validation_error": validation_error,
            "stages": [item.to_json_dict() for item in stage_results],
            "filings": [item.to_json_dict() for item in filing_results],
        }

    def _write_report(self, report: dict[str, object]) -> None:
        self._report_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self._report_path.with_name(f".{self._report_path.name}.tmp")
        content = json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        try:
            temporary.write_text(f"{content}\n", encoding="utf-8", newline="\n")
            os.replace(temporary, self._report_path)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise ExtractionRunnerError(
                f"Failed to write extraction report: {self._report_path}"
            ) from exc
        LOGGER.info("Extraction report saved to %s", self._report_path)

    @staticmethod
    def _normalize_tickers(values: Sequence[str]) -> tuple[str, ...]:
        normalized: list[str] = []
        for value in values:
            ticker = value.strip().upper()
            if not ticker:
                raise ExtractionConfigurationError("Ticker cannot be blank.")
            if ticker not in normalized:
                normalized.append(ticker)
        return tuple(normalized)

    @staticmethod
    def _normalize_years(values: Sequence[int]) -> tuple[int, ...]:
        normalized: list[int] = []
        for year in values:
            if isinstance(year, bool) or not isinstance(year, int):
                raise ExtractionConfigurationError("Years must be integers.")
            if year < 1900 or year > 2100:
                raise ExtractionConfigurationError(f"Invalid year: {year}")
            if year not in normalized:
                normalized.append(year)
        return tuple(normalized)

    @staticmethod
    def _log_summary(report: dict[str, object]) -> None:
        summary = report["summary"]
        LOGGER.info("Extraction workflow status: %s", report["status"])
        LOGGER.info("Stages executed/skipped: %s", summary["stage_count"])
        LOGGER.info("Stage failures: %s", summary["stage_failure_count"])
        LOGGER.info("Filing directories: %s", summary["filing_directory_count"])
        LOGGER.info("Complete filings: %s", summary["complete_filing_count"])
        LOGGER.info("Incomplete filings: %s", summary["incomplete_filing_count"])


def _project_path(value: str | None) -> Path:
    if value is None or not value.strip():
        return Path("")
    path = Path(value.strip()).expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run all existing SEC 10-K extraction scripts and validate outputs."
        )
    )
    parser.add_argument(
        "--financial-extractor",
        help="Python file that extracts the three financial statement JSON files.",
    )
    parser.add_argument(
        "--text-extractor",
        help="Python file that extracts filing HTML, text sections, and tables.",
    )
    parser.add_argument(
        "--narrative-separator",
        help="Python file that creates separated_text.json.",
    )
    parser.add_argument(
        "--skip-financial",
        action="store_true",
        help="Do not run the financial statement extraction stage.",
    )
    parser.add_argument(
        "--skip-text",
        action="store_true",
        help="Do not run the text and table extraction stage.",
    )
    parser.add_argument(
        "--skip-separation",
        action="store_true",
        help="Do not run the narrative separation stage.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIRECTORY,
        help="Root extraction directory. Default: sec_data",
    )
    parser.add_argument(
        "--report",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help="Extraction report path.",
    )
    parser.add_argument(
        "--ticker",
        action="append",
        default=[],
        help="Validate only this ticker. Repeat for multiple tickers.",
    )
    parser.add_argument(
        "--year",
        action="append",
        type=int,
        default=[],
        help="Validate only this directory year. Repeat for multiple years.",
    )
    parser.add_argument(
        "--continue-on-error",
        action="store_true",
        help="Run later extraction stages even when an earlier stage fails.",
    )
    parser.add_argument(
        "--require-html",
        action="store_true",
        help="Treat filing_10k.html as a required output.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def _build_stages(args: argparse.Namespace) -> tuple[ExtractionStage, ...]:
    specifications = (
        (
            "financial statement extraction",
            args.financial_extractor,
            not args.skip_financial,
        ),
        (
            "filing text and table extraction",
            args.text_extractor,
            not args.skip_text,
        ),
        (
            "narrative separation",
            args.narrative_separator,
            not args.skip_separation,
        ),
    )
    stages: list[ExtractionStage] = []
    for name, value, enabled in specifications:
        if enabled and (value is None or not value.strip()):
            raise ExtractionConfigurationError(
                f"{name} is enabled, but its script path was not supplied."
            )
        stages.append(
            ExtractionStage(
                name=name,
                script_path=_project_path(value),
                enabled=enabled,
            )
        )
    return tuple(stages)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the data extraction workflow and return a process exit code."""
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )

    try:
        runner = DataExtractionRunner(
            data_directory=args.data_dir,
            report_path=args.report,
            stages=_build_stages(args),
            tickers=args.ticker,
            years=args.year,
            continue_on_error=args.continue_on_error,
            require_html=args.require_html,
        )
        runner.run()
    except Exception as exc:
        LOGGER.exception("Data extraction workflow failed: %s", exc)
        print("DATA EXTRACTION FAILED")
        return 1

    print("DATA EXTRACTION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
