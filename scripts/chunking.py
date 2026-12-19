"""Build the complete SEC 10-K retrieval corpus.

This command orchestrates the offline corpus-preparation workflow:

1. Optionally run the existing SEC extraction scripts.
2. Discover complete filing directories under ``sec_data``.
3. Load and parse each filing through FilingLoader and FilingPipeline.
4. Build narrative, table, and financial retrieval chunks.
5. Generate normalized embedding records.
6. Build and atomically publish the FAISS index artifacts.
7. Write a deterministic corpus manifest for audit and evaluation use.

The script does not start the online question-answering agent. The agent should
load the persisted FAISS artifacts produced here.

Examples
--------
Build from already extracted data::

    python -m scripts.build_corpus --skip-extraction

Run extractor files first, then build the corpus::

    python -m scripts.build_corpus \
        --financial-extractor ingestion/extract_financials.py \
        --text-extractor ingestion/extract_text_sections.py \
        --separator ingestion/separate_text.py

Build only selected filing directories::

    python -m scripts.build_corpus --skip-extraction \
        --ticker AAPL --ticker MSFT --year 2023 --year 2024
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, Iterable, Sequence
from uuid import uuid4

from chunking.chunkers.financial_chunker import FinancialChunker
from chunking.chunkers.narrative_chunker import NarrativeChunker
from chunking.chunkers.table_chunker import TableChunker
from embeddings.embedder import EmbeddingModel
from embeddings.embedding_pipeline import EmbeddingPipeline
from ingestion.loader import FilingLoader
from ingestion.pipeline import FilingPipeline
from schemas.chunk import AnyChunk
from schemas.embedding_record import EmbeddingRecord
from schemas.sec_filing import Document
from vector_store.faiss_builder import FAISSBuilder


LOGGER: Final[logging.Logger] = logging.getLogger("build_corpus")
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIRECTORY: Final[Path] = PROJECT_ROOT / "sec_data"
DEFAULT_INDEX_DIRECTORY: Final[Path] = PROJECT_ROOT / "vector_index"
DEFAULT_MANIFEST_NAME: Final[str] = "corpus_manifest.json"


class CorpusBuildError(RuntimeError):
    """Raised when the corpus cannot be built safely."""


class CorpusInputError(CorpusBuildError):
    """Raised when configuration or extracted filing data is invalid."""


@dataclass(frozen=True, slots=True)
class ExtractionCommand:
    """One optional extraction stage executed as an isolated subprocess."""

    name: str
    path: Path


@dataclass(frozen=True, slots=True)
class FilingBuildResult:
    """Immutable summary of one successfully processed filing."""

    filing_directory: Path
    ticker: str
    fiscal_year: int
    document: Document
    chunks: tuple[AnyChunk, ...]


@dataclass(frozen=True, slots=True)
class CorpusBuildSummary:
    """Immutable summary written to the corpus manifest."""

    started_at: datetime
    completed_at: datetime
    filing_count: int
    document_count: int
    narrative_chunk_count: int
    table_chunk_count: int
    financial_chunk_count: int
    total_chunk_count: int
    embedding_count: int
    tickers: tuple[str, ...]
    fiscal_years: tuple[int, ...]
    filing_directories: tuple[str, ...]
    embedding_model: str
    embedding_dimension: int
    index_directory: str

    def to_json_dict(self) -> dict[str, object]:
        """Return a deterministic JSON-compatible representation."""
        return {
            "started_at": self.started_at.isoformat(),
            "completed_at": self.completed_at.isoformat(),
            "filing_count": self.filing_count,
            "document_count": self.document_count,
            "narrative_chunk_count": self.narrative_chunk_count,
            "table_chunk_count": self.table_chunk_count,
            "financial_chunk_count": self.financial_chunk_count,
            "total_chunk_count": self.total_chunk_count,
            "embedding_count": self.embedding_count,
            "tickers": list(self.tickers),
            "fiscal_years": list(self.fiscal_years),
            "filing_directories": list(self.filing_directories),
            "embedding_model": self.embedding_model,
            "embedding_dimension": self.embedding_dimension,
            "index_directory": self.index_directory,
        }


class CorpusBuilder:
    """Orchestrate extraction, validation, chunking, embedding, and indexing."""

    def __init__(
        self,
        *,
        data_directory: Path,
        index_directory: Path,
        extraction_commands: Sequence[ExtractionCommand] = (),
        skip_extraction: bool = False,
        tickers: Sequence[str] = (),
        years: Sequence[int] = (),
        model_name: str | None = None,
        keep_existing_index_backup: bool = False,
    ) -> None:
        self._data_directory = data_directory.resolve()
        self._index_directory = index_directory.resolve()
        self._extraction_commands = tuple(extraction_commands)
        self._skip_extraction = skip_extraction
        self._tickers = tuple(self._normalize_tickers(tickers))
        self._years = tuple(self._normalize_years(years))
        self._model_name = model_name
        self._keep_existing_index_backup = keep_existing_index_backup

    def build(self) -> CorpusBuildSummary:
        """Execute the complete offline corpus build."""
        started_at = datetime.now(UTC)
        self._validate_configuration()

        if not self._skip_extraction:
            self._run_extraction_commands()
        else:
            LOGGER.info("Extraction skipped by configuration.")

        filing_directories = self._discover_filing_directories()
        LOGGER.info("Discovered %d complete filing directorie(s).", len(filing_directories))

        filing_results: list[FilingBuildResult] = []
        narrative_count = 0
        table_count = 0
        financial_count = 0
        all_chunks: list[AnyChunk] = []

        for position, filing_directory in enumerate(filing_directories, start=1):
            LOGGER.info(
                "Processing filing %d/%d: %s",
                position,
                len(filing_directories),
                filing_directory,
            )
            result, counts = self._build_filing(filing_directory)
            filing_results.append(result)
            narrative_count += counts[0]
            table_count += counts[1]
            financial_count += counts[2]
            all_chunks.extend(result.chunks)

        self._validate_corpus_chunks(all_chunks)
        embedding_model = self._create_embedding_model()
        embedding_records = self._build_embeddings(embedding_model, all_chunks)
        self._publish_index(embedding_records)

        summary = CorpusBuildSummary(
            started_at=started_at,
            completed_at=datetime.now(UTC),
            filing_count=len(filing_directories),
            document_count=len(filing_results),
            narrative_chunk_count=narrative_count,
            table_chunk_count=table_count,
            financial_chunk_count=financial_count,
            total_chunk_count=len(all_chunks),
            embedding_count=len(embedding_records),
            tickers=self._ordered_unique(result.ticker for result in filing_results),
            fiscal_years=self._ordered_unique(
                result.fiscal_year for result in filing_results
            ),
            filing_directories=tuple(
                str(result.filing_directory.relative_to(PROJECT_ROOT))
                if result.filing_directory.is_relative_to(PROJECT_ROOT)
                else str(result.filing_directory)
                for result in filing_results
            ),
            index_directory=(
                str(self._index_directory.relative_to(PROJECT_ROOT))
                if self._index_directory.is_relative_to(PROJECT_ROOT)
                else self._index_directory.name
            ),
        )
        self._write_manifest(summary)
        self._log_summary(summary)
        return summary

    def _validate_configuration(self) -> None:
        """Validate directories, filters, and extraction commands."""
        if self._data_directory.exists() and not self._data_directory.is_dir():
            raise CorpusInputError(
                f"Data path is not a directory: {self._data_directory}"
            )
        if self._index_directory.exists() and not self._index_directory.is_dir():
            raise CorpusInputError(
                f"Index path is not a directory: {self._index_directory}"
            )
        if not self._skip_extraction and not self._extraction_commands:
            raise CorpusInputError(
                "Extraction is enabled, but no extractor scripts were supplied. "
                "Provide --financial-extractor, --text-extractor, and --separator, "
                "or use --skip-extraction when sec_data is already complete."
            )
        for command in self._extraction_commands:
            if not command.path.exists() or not command.path.is_file():
                raise CorpusInputError(
                    f"{command.name} script does not exist: {command.path}"
                )
            if command.path.suffix.lower() != ".py":
                raise CorpusInputError(
                    f"{command.name} must reference a Python file: {command.path}"
                )

    def _run_extraction_commands(self) -> None:
        """Run extraction scripts in isolated Python subprocesses."""
        environment = os.environ.copy()
        environment.setdefault("PYTHONUNBUFFERED", "1")
        current_python_path = environment.get("PYTHONPATH", "")
        environment["PYTHONPATH"] = os.pathsep.join(
            value
            for value in (str(PROJECT_ROOT), current_python_path)
            if value
        )

        for position, command in enumerate(self._extraction_commands, start=1):
            LOGGER.info(
                "Running extraction stage %d/%d: %s (%s)",
                position,
                len(self._extraction_commands),
                command.name,
                command.path,
            )
            try:
                completed = subprocess.run(
                    [sys.executable, str(command.path)],
                    cwd=PROJECT_ROOT,
                    env=environment,
                    check=False,
                )
            except OSError as exc:
                raise CorpusBuildError(
                    f"Unable to start extraction stage '{command.name}'."
                ) from exc
            if completed.returncode != 0:
                raise CorpusBuildError(
                    f"Extraction stage '{command.name}' failed with exit code "
                    f"{completed.returncode}."
                )

    def _discover_filing_directories(self) -> tuple[Path, ...]:
        """Discover complete ticker/year directories deterministically."""
        if not self._data_directory.exists():
            raise CorpusInputError(
                f"SEC data directory does not exist: {self._data_directory}"
            )

        required_files = frozenset(FilingLoader.REQUIRED_FILES.values())
        complete: list[Path] = []
        incomplete: list[tuple[Path, tuple[str, ...]]] = []

        for ticker_directory in sorted(self._data_directory.iterdir()):
            if not ticker_directory.is_dir():
                continue
            ticker = ticker_directory.name.strip().upper()
            if self._tickers and ticker not in self._tickers:
                continue

            for year_directory in sorted(ticker_directory.iterdir()):
                if not year_directory.is_dir() or not year_directory.name.isdigit():
                    continue
                year = int(year_directory.name)
                if self._years and year not in self._years:
                    continue
                present = {
                    path.name for path in year_directory.iterdir() if path.is_file()
                }
                missing = tuple(sorted(required_files.difference(present)))
                if missing:
                    incomplete.append((year_directory, missing))
                    continue
                complete.append(year_directory.resolve())

        if incomplete:
            for directory, missing in incomplete:
                LOGGER.warning(
                    "Ignoring incomplete filing directory %s; missing: %s",
                    directory,
                    ", ".join(missing),
                )
        if not complete:
            filters = []
            if self._tickers:
                filters.append(f"tickers={self._tickers}")
            if self._years:
                filters.append(f"years={self._years}")
            suffix = " with " + ", ".join(filters) if filters else ""
            raise CorpusInputError(
                "No complete filing directories were found under "
                f"{self._data_directory}{suffix}."
            )
        return tuple(complete)

    def _build_filing(
        self,
        filing_directory: Path,
    ) -> tuple[FilingBuildResult, tuple[int, int, int]]:
        """Load one filing and build every production retrieval chunk type."""
        try:
            raw_filing = FilingLoader(filing_directory).load()
            document = FilingPipeline(raw_filing).build()
            narrative_chunks = NarrativeChunker().build(document)
            table_chunks = TableChunker().build(document)
            financial_chunks = FinancialChunker().build(document)
        except Exception as exc:
            raise CorpusBuildError(
                f"Failed to build filing corpus for {filing_directory}."
            ) from exc

        for name, chunks in (
            ("narrative", narrative_chunks),
            ("table", table_chunks),
            ("financial", financial_chunks),
        ):
            if not isinstance(chunks, list):
                raise CorpusBuildError(
                    f"{name} chunker did not return a list for {filing_directory}."
                )

        chunks: tuple[AnyChunk, ...] = tuple(
            [*narrative_chunks, *table_chunks, *financial_chunks]
        )
        if not chunks:
            raise CorpusBuildError(
                f"No retrieval chunks were generated for {filing_directory}."
            )

        directory_ticker = filing_directory.parent.name.upper()
        directory_year = int(filing_directory.name)
        if document.metadata.ticker.upper() != directory_ticker:
            raise CorpusBuildError(
                "Document ticker does not match its filing directory: "
                f"document={document.metadata.ticker}, directory={directory_ticker}."
            )
        if document.metadata.fiscal_year != directory_year:
            raise CorpusBuildError(
                "Document fiscal year does not match its filing directory: "
                f"document={document.metadata.fiscal_year}, directory={directory_year}."
            )

        LOGGER.info(
            "Built %d chunks for %s %d: narrative=%d, table=%d, financial=%d.",
            len(chunks),
            document.metadata.ticker,
            document.metadata.fiscal_year,
            len(narrative_chunks),
            len(table_chunks),
            len(financial_chunks),
        )
        return (
            FilingBuildResult(
                filing_directory=filing_directory,
                ticker=document.metadata.ticker,
                fiscal_year=document.metadata.fiscal_year,
                document=document,
                chunks=chunks,
            ),
            (
                len(narrative_chunks),
                len(table_chunks),
                len(financial_chunks),
            ),
        )

    @staticmethod
    def _validate_corpus_chunks(chunks: Sequence[AnyChunk]) -> None:
        """Validate corpus-wide chunk identity and required indexing fields."""
        if not chunks:
            raise CorpusBuildError("The combined corpus contains no chunks.")

        chunk_ids: set[str] = set()
        for position, chunk in enumerate(chunks, start=1):
            if not isinstance(chunk.chunk_id, str) or not chunk.chunk_id.strip():
                raise CorpusBuildError(f"Chunk {position} has a blank chunk_id.")
            if chunk.chunk_id in chunk_ids:
                raise CorpusBuildError(
                    f"Duplicate corpus chunk_id detected: {chunk.chunk_id}"
                )
            if not isinstance(chunk.content, str) or not chunk.content.strip():
                raise CorpusBuildError(
                    f"Chunk '{chunk.chunk_id}' has empty content."
                )
            if not isinstance(chunk.title, str) or not chunk.title.strip():
                raise CorpusBuildError(
                    f"Chunk '{chunk.chunk_id}' has no usable title."
                )
            if chunk.metadata.company_name is None or not chunk.metadata.company_name.strip():
                raise CorpusBuildError(
                    f"Chunk '{chunk.chunk_id}' has no company_name."
                )
            chunk_ids.add(chunk.chunk_id)

    def _create_embedding_model(self) -> EmbeddingModel:
        """Create the configured embedding model."""
        try:
            return (
                EmbeddingModel(model_name=self._model_name)
                if self._model_name
                else EmbeddingModel()
            )
        except Exception as exc:
            raise CorpusBuildError("Failed to initialize the embedding model.") from exc

    @staticmethod
    def _build_embeddings(
        embedding_model: EmbeddingModel,
        chunks: list[AnyChunk],
    ) -> list[EmbeddingRecord]:
        """Generate and validate embedding records for the whole corpus."""
        try:
            records = EmbeddingPipeline(embedding_model).build(chunks)
        except Exception as exc:
            raise CorpusBuildError("Embedding generation failed.") from exc
        if not isinstance(records, list):
            raise CorpusBuildError("EmbeddingPipeline.build() must return a list.")
        if len(records) != len(chunks):
            raise CorpusBuildError(
                "Embedding count does not match chunk count: "
                f"embeddings={len(records)}, chunks={len(chunks)}."
            )
        if not records:
            raise CorpusBuildError("EmbeddingPipeline returned no records.")
        return records

    def _publish_index(self, records: list[EmbeddingRecord]) -> None:
        """Build, validate, and safely publish a new FAISS index.

        The new index is built completely in a unique temporary directory on
        the same filesystem as the published index. The existing working index
        is moved only after the new artifacts pass validation. A unique backup
        name avoids deleting or reusing a fixed ``vector_index.backup`` path.

        On Windows, moving a directory can fail when OneDrive, antivirus, a
        running agent, or another process has an index file open. Such failures
        are reported explicitly and the existing working index is left intact.
        """
        self._index_directory.parent.mkdir(parents=True, exist_ok=True)
        temporary_root = Path(
            tempfile.mkdtemp(
                prefix=f".{self._index_directory.name}.build-",
                dir=self._index_directory.parent,
            )
        )
        backup_directory: Path | None = None
        old_index_moved = False
        new_index_published = False
        preserve_temporary_build = False

        try:
            builder = FAISSBuilder(
                records=records,
                output_directory=temporary_root,
            )
            index = builder.build()
            builder.save()

            if int(index.ntotal) != len(records):
                raise CorpusBuildError(
                    "Built FAISS vector count does not match embedding count."
                )
            self._validate_index_artifacts(temporary_root)

            if self._index_directory.exists():
                backup_directory = self._unique_backup_directory()
                try:
                    self._index_directory.replace(backup_directory)
                    old_index_moved = True
                    LOGGER.info(
                        "Existing FAISS index moved to unique backup '%s'.",
                        backup_directory,
                    )
                except PermissionError as exc:
                    raise CorpusBuildError(
                        "The existing FAISS index could not be moved for safe "
                        "replacement because Windows denied access. Close any "
                        "running agent, FAISS loader, Python process, terminal, "
                        "editor, or File Explorer window using the index. If "
                        "OneDrive is synchronizing the project, temporarily "
                        f"pause sync for '{self._index_directory}'. The existing "
                        "working index was not deleted or replaced."
                    ) from exc
                except OSError as exc:
                    raise CorpusBuildError(
                        "The existing FAISS index could not be moved to the "
                        f"unique backup path '{backup_directory}'. The existing "
                        "working index was not deleted or replaced."
                    ) from exc

            try:
                temporary_root.replace(self._index_directory)
                new_index_published = True
                LOGGER.info(
                    "Published validated FAISS index to '%s'.",
                    self._index_directory,
                )
            except (PermissionError, OSError) as publish_exc:
                rollback_error: OSError | None = None

                if old_index_moved and backup_directory is not None:
                    try:
                        if self._index_directory.exists():
                            raise OSError(
                                "The target index directory unexpectedly exists; "
                                "automatic rollback would overwrite it."
                            )
                        backup_directory.replace(self._index_directory)
                        old_index_moved = False
                        LOGGER.info(
                            "Previous FAISS index restored after publish failure."
                        )
                    except OSError as exc:
                        rollback_error = exc

                if rollback_error is not None:
                    preserve_temporary_build = True
                    raise CorpusBuildError(
                        "Publishing the new FAISS index failed and automatic "
                        "rollback also failed. The previous working index remains "
                        f"at '{backup_directory}', and the validated new index "
                        f"remains at '{temporary_root}'. Release Windows or "
                        "OneDrive locks before restoring the previous index."
                    ) from rollback_error

                raise CorpusBuildError(
                    "Publishing the validated FAISS index failed because Windows "
                    "or OneDrive denied the directory replacement. The previous "
                    "working index was restored and no working index was lost. "
                    "Close processes using the index, pause OneDrive sync for "
                    f"the project directory, and rerun the build. Target: "
                    f"'{self._index_directory}'."
                ) from publish_exc

            if backup_directory is not None and backup_directory.exists():
                if self._keep_existing_index_backup:
                    LOGGER.info(
                        "Previous FAISS index retained at '%s'.",
                        backup_directory,
                    )
                else:
                    try:
                        shutil.rmtree(backup_directory)
                        LOGGER.info(
                            "Removed previous FAISS index backup '%s'.",
                            backup_directory,
                        )
                    except (PermissionError, OSError) as exc:
                        LOGGER.warning(
                            "The new FAISS index was published successfully, but "
                            "the unique previous-index backup could not be removed "
                            "because Windows or OneDrive still has it locked. The "
                            "backup was preserved at '%s'. Remove it later when "
                            "unlocked. Error: %s",
                            backup_directory,
                            exc,
                        )

        except CorpusBuildError:
            raise
        except Exception as exc:
            raise CorpusBuildError(
                "Failed to build or publish FAISS artifacts."
            ) from exc
        finally:
            if (
                not new_index_published
                and not preserve_temporary_build
                and temporary_root.exists()
            ):
                try:
                    shutil.rmtree(temporary_root)
                except (PermissionError, OSError) as cleanup_exc:
                    LOGGER.warning(
                        "Could not remove temporary FAISS build directory '%s' "
                        "after failure because it is locked. Error: %s",
                        temporary_root,
                        cleanup_exc,
                    )

    def _unique_backup_directory(self) -> Path:
        """Return a unique, non-existing backup path beside the live index."""
        timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        for _ in range(10):
            candidate = self._index_directory.with_name(
                f"{self._index_directory.name}.backup-"
                f"{timestamp}-{uuid4().hex[:8]}"
            )
            if not candidate.exists():
                return candidate
        raise CorpusBuildError(
            "Unable to allocate a unique backup path for the existing FAISS index."
        )

    @staticmethod
    def _validate_index_artifacts(directory: Path) -> None:
        """Ensure every FAISS artifact exists and is non-empty."""
        for file_name in (
            FAISSBuilder.INDEX_FILE_NAME,
            FAISSBuilder.EMBEDDING_METADATA_FILE_NAME,
            FAISSBuilder.INDEX_METADATA_FILE_NAME,
        ):
            path = directory / file_name
            if not path.is_file() or path.stat().st_size <= 0:
                raise CorpusBuildError(
                    f"Required FAISS artifact is missing or empty: {path}"
                )

    def _write_manifest(self, summary: CorpusBuildSummary) -> None:
        """Write the corpus manifest atomically inside the published index."""
        destination = self._index_directory / DEFAULT_MANIFEST_NAME
        temporary = destination.with_name(f".{destination.name}.tmp")
        content = json.dumps(
            summary.to_json_dict(),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        )
        try:
            temporary.write_text(f"{content}\n", encoding="utf-8", newline="\n")
            os.replace(temporary, destination)
        except OSError as exc:
            temporary.unlink(missing_ok=True)
            raise CorpusBuildError(
                f"Failed to write corpus manifest: {destination}"
            ) from exc

    @staticmethod
    def _normalize_tickers(values: Sequence[str]) -> tuple[str, ...]:
        result: list[str] = []
        for value in values:
            ticker = value.strip().upper()
            if not ticker:
                raise CorpusInputError("Ticker filters cannot be blank.")
            if ticker not in result:
                result.append(ticker)
        return tuple(result)

    @staticmethod
    def _normalize_years(values: Sequence[int]) -> tuple[int, ...]:
        result: list[int] = []
        for value in values:
            if isinstance(value, bool) or not isinstance(value, int):
                raise CorpusInputError("Year filters must be integers.")
            if value < 1900 or value > 2100:
                raise CorpusInputError(f"Invalid filing year: {value}")
            if value not in result:
                result.append(value)
        return tuple(result)

    @staticmethod
    def _ordered_unique(values: Iterable[object]) -> tuple:
        result: list[object] = []
        for value in values:
            if value not in result:
                result.append(value)
        return tuple(result)

    @staticmethod
    def _log_summary(summary: CorpusBuildSummary) -> None:
        LOGGER.info("Corpus build completed successfully.")
        LOGGER.info("Documents          : %d", summary.document_count)
        LOGGER.info("Narrative chunks   : %d", summary.narrative_chunk_count)
        LOGGER.info("Table chunks       : %d", summary.table_chunk_count)
        LOGGER.info("Financial chunks   : %d", summary.financial_chunk_count)
        LOGGER.info("Total chunks       : %d", summary.total_chunk_count)
        LOGGER.info("Embeddings         : %d", summary.embedding_count)
        LOGGER.info("Embedding model    : %s", summary.embedding_model)
        LOGGER.info("Embedding dimension: %d", summary.embedding_dimension)
        LOGGER.info("Index directory    : %s", summary.index_directory)


def _resolve_script(value: str | None) -> Path | None:
    """Resolve an optional extractor path relative to the project root."""
    if value is None:
        return None
    path = Path(value).expanduser()
    return (PROJECT_ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the offline SEC 10-K FAISS retrieval corpus.",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIRECTORY,
        help="Root ticker/year extraction directory. Default: sec_data",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=DEFAULT_INDEX_DIRECTORY,
        help="Published FAISS artifact directory. Default: vector_index",
    )
    parser.add_argument(
        "--skip-extraction",
        action="store_true",
        help="Use existing complete SEC extraction outputs.",
    )
    parser.add_argument(
        "--financial-extractor",
        help="Existing financial extraction Python file to run first.",
    )
    parser.add_argument(
        "--text-extractor",
        help="Existing filing text/table extraction Python file to run second.",
    )
    parser.add_argument(
        "--separator",
        help="Existing narrative separation Python file to run third.",
    )
    parser.add_argument(
        "--ticker",
        action="append",
        default=[],
        help="Include only this ticker. Repeat for multiple tickers.",
    )
    parser.add_argument(
        "--year",
        action="append",
        type=int,
        default=[],
        help="Include only this filing year. Repeat for multiple years.",
    )
    parser.add_argument(
        "--model-name",
        default=None,
        help="Override the EmbeddingModel default model name.",
    )
    parser.add_argument(
        "--keep-index-backup",
        action="store_true",
        help="Keep the previous index as vector_index.backup after success.",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def _commands_from_args(args: argparse.Namespace) -> tuple[ExtractionCommand, ...]:
    commands: list[ExtractionCommand] = []
    for name, value in (
        ("financial extraction", args.financial_extractor),
        ("text and table extraction", args.text_extractor),
        ("narrative separation", args.separator),
    ):
        path = _resolve_script(value)
        if path is not None:
            commands.append(ExtractionCommand(name=name, path=path))
    return tuple(commands)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the corpus build and return a process exit code."""
    args = _parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        builder = CorpusBuilder(
            data_directory=args.data_dir,
            index_directory=args.index_dir,
            extraction_commands=_commands_from_args(args),
            skip_extraction=args.skip_extraction,
            tickers=args.ticker,
            years=args.year,
            model_name=args.model_name,
            keep_existing_index_backup=args.keep_index_backup,
        )
        builder.build()
    except Exception as exc:
        LOGGER.exception("Corpus build failed: %s", exc)
        print("CORPUS BUILD FAILED")
        return 1

    print("CORPUS BUILD PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
