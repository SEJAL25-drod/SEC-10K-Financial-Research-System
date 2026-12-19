"""Production-grade verifier for the semantic Retriever pipeline."""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from time import perf_counter
from typing import Final, NoReturn

import faiss
import numpy as np
from numpy.typing import NDArray
from pydantic import ValidationError

from config.logger import get_logger
from embeddings.embedder import EmbeddingModel
from retrieval.retriever import Retriever, RetrieverValidationError
from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from schemas.loaded_index import LoadedIndex
from schemas.retrieval_config import RetrievalConfig
from schemas.retrieval_result import RetrievalResult
from vector_store.faiss_loader import FAISSLoader


LOGGER: Final[logging.Logger] = get_logger(__name__)
INDEX_DIRECTORY: Final[Path] = Path("vector_index")
INDEX_FILE_NAME: Final[str] = "faiss_index.bin"
EMBEDDING_METADATA_FILE_NAME: Final[str] = "embedding_metadata.json"
INDEX_METADATA_FILE_NAME: Final[str] = "index_metadata.json"
BASIC_QUERY: Final[str] = "What was Apple's revenue?"
MULTIPLE_QUERIES: Final[tuple[str, ...]] = (
    "What competition strategy does Apple discuss?",
    "What was Apple's total revenue?",
    "What were Apple's total assets?",
    "What was Apple's operating cash flow?",
)
DEFAULT_TOP_K: Final[int] = 20
DEFAULT_MAX_RESULTS: Final[int] = 10
DEFAULT_SCORE_THRESHOLD: Final[float] = -1.0
HIGH_SCORE_THRESHOLD: Final[float] = 1.0
NORMALIZATION_TARGET: Final[float] = 1.0
NORMALIZATION_TOLERANCE: Final[float] = 1e-3
SCORE_TOLERANCE: Final[float] = 1e-6
BANNER: Final[str] = "=" * 60


class VerificationError(AssertionError):
    """Raised when a Retriever invariant is violated."""


class RetrieverVerifier:
    """Execute all semantic Retriever verification stages."""

    def __init__(self, index_directory: Path = INDEX_DIRECTORY) -> None:
        """Initialize the verifier.

        Args:
            index_directory: Directory containing persisted FAISS artifacts.
        """
        self.index_directory = index_directory
        self.loaded_index: LoadedIndex | None = None
        self.embedding_model: EmbeddingModel | None = None
        self.config: RetrievalConfig | None = None
        self.retriever: Retriever | None = None
        self.results: list[RetrievalResult] = []
        self.metadata_by_embedding_id: dict[str, EmbeddingMetadataRecord] = {}
        self.metadata_by_chunk_id: dict[str, EmbeddingMetadataRecord] = {}
        self.metadata_by_row: dict[int, EmbeddingMetadataRecord] = {}
        self.query_embedding: NDArray[np.float32] | None = None
        self.direct_scores: NDArray[np.float32] | None = None
        self.direct_indices: NDArray[np.int64] | None = None
        self.latencies: dict[str, float] = {}

    def run(self) -> None:
        """Run the complete Retriever verification workflow."""
        self._print_heading("RETRIEVER VERIFICATION")
        stages = (
            self._stage_1_verify_paths,
            self._stage_2_load_index,
            self._stage_3_create_embedding_model,
            self._stage_4_create_config,
            self._stage_5_create_retriever,
            self._stage_6_verify_basic_query,
            self._stage_7_verify_results_returned,
            self._stage_8_verify_result_types,
            self._stage_9_verify_result_count,
            self._stage_10_verify_ranks,
            self._stage_11_verify_score_order,
            self._stage_12_verify_score_threshold,
            self._stage_13_verify_embedding_ids_unique,
            self._stage_14_verify_chunk_ids_unique,
            self._stage_15_verify_embedding_ids_exist,
            self._stage_16_verify_chunk_ids_exist,
            self._stage_17_verify_metadata_relationships,
            self._stage_18_verify_scores_finite,
            self._stage_19_verify_ranks_positive,
            self._stage_20_verify_content,
            self._stage_21_verify_whitespace_handling,
            self._stage_22_verify_blank_rejection,
            self._stage_23_verify_whitespace_rejection,
            self._stage_24_verify_non_string_rejection,
            self._stage_25_verify_top_k,
            self._stage_26_verify_max_results,
            self._stage_27_verify_threshold,
            self._stage_28_verify_determinism,
            self._stage_29_verify_multiple_queries,
            self._stage_30_verify_faiss_ordering,
            self._stage_31_verify_query_dimension,
            self._stage_32_verify_model_dimension,
            self._stage_33_verify_no_non_finite_scores,
            self._stage_34_verify_empty_results,
        )
        for number, stage in enumerate(stages, start=1):
            self._print_stage(number, stage.__doc__ or stage.__name__)
            stage()
        self._print_statistics()

    def _stage_1_verify_paths(self) -> None:
        """Verify project paths and required artifacts."""
        self._require(isinstance(self.index_directory, Path), "Index directory must be a Path.")
        self._require(self.index_directory.exists(), f"Directory does not exist: '{self.index_directory}'.")
        self._require(self.index_directory.is_dir(), f"Path is not a directory: '{self.index_directory}'.")
        for path in self._required_paths():
            self._require(path.exists(), f"Required artifact is missing: '{path}'.")
            self._require(path.is_file(), f"Artifact is not a file: '{path}'.")
            try:
                size = path.stat().st_size
            except OSError as exc:
                raise VerificationError(f"Unable to inspect artifact '{path}'.") from exc
            self._require(size > 0, f"Artifact is empty: '{path}'.")
            LOGGER.info("Verified artifact: %s (%d bytes)", path, size)

    def _stage_2_load_index(self) -> None:
        """Load the persisted index using FAISSLoader."""
        try:
            loaded = FAISSLoader(self.index_directory).load()
        except Exception as exc:
            raise VerificationError("FAISSLoader failed to load the persisted index.") from exc
        self._require(isinstance(loaded, LoadedIndex), "FAISSLoader did not return LoadedIndex.")
        self._require(isinstance(loaded.index, faiss.Index), "LoadedIndex does not contain a FAISS index.")
        self._require(loaded.vector_count > 0, "FAISS vector count must be positive.")
        self._require(loaded.dimension > 0, "FAISS dimension must be positive.")
        self._require(len(loaded.embedding_metadata) == loaded.vector_count, "Metadata count differs from vector count.")
        self.loaded_index = loaded
        self._build_metadata_lookups()

    def _stage_3_create_embedding_model(self) -> None:
        """Create the query EmbeddingModel."""
        loaded = self._get_loaded_index()
        try:
            model = EmbeddingModel(model_name=loaded.index_metadata.model_name)
        except Exception as exc:
            raise VerificationError("EmbeddingModel initialization failed.") from exc
        self._require(model.model_name == loaded.index_metadata.model_name, "Embedding model family differs from index metadata.")
        self.embedding_model = model

    def _stage_4_create_config(self) -> None:
        """Create the default RetrievalConfig."""
        try:
            config = RetrievalConfig(
                top_k=DEFAULT_TOP_K,
                max_results=DEFAULT_MAX_RESULTS,
                score_threshold=DEFAULT_SCORE_THRESHOLD,
            )
        except ValidationError as exc:
            raise VerificationError("RetrievalConfig initialization failed.") from exc
        self._require(config.top_k > 0, "top_k must be positive.")
        self._require(config.max_results <= config.top_k, "max_results must not exceed top_k.")
        self.config = config

    def _stage_5_create_retriever(self) -> None:
        """Create the semantic Retriever."""
        try:
            self.retriever = Retriever(
                self._get_loaded_index(),
                self._get_config(),
                self._get_embedding_model(),
            )
        except Exception as exc:
            raise VerificationError("Retriever initialization failed.") from exc

    def _stage_6_verify_basic_query(self) -> None:
        """Verify a basic semantic query succeeds."""
        self.results = self._timed_retrieve(self._get_retriever(), BASIC_QUERY)
        self._validate_result_list(self.results)

    def _stage_7_verify_results_returned(self) -> None:
        """Verify the basic query returns results."""
        self._require(bool(self.results), "Basic semantic query returned no results.")

    def _stage_8_verify_result_types(self) -> None:
        """Verify all returned objects are RetrievalResult instances."""
        self._require(all(isinstance(item, RetrievalResult) for item in self.results), "A returned item is not RetrievalResult.")
        for result in self.results:
            try:
                RetrievalResult.model_validate(result)
            except ValidationError as exc:
                raise VerificationError("A RetrievalResult failed schema validation.") from exc
            self._require(result.model_config.get("frozen") is True, "RetrievalResult must be immutable.")

    def _stage_9_verify_result_count(self) -> None:
        """Verify result count does not exceed max_results."""
        self._require(len(self.results) <= self._get_config().max_results, "Result count exceeds max_results.")

    def _stage_10_verify_ranks(self) -> None:
        """Verify returned ranks are consecutive."""
        self._require([item.rank for item in self.results] == list(range(1, len(self.results) + 1)), "Ranks are not consecutive.")

    def _stage_11_verify_score_order(self) -> None:
        """Verify scores are sorted in descending order."""
        scores = [item.score for item in self.results]
        self._require(scores == sorted(scores, reverse=True), "Scores are not sorted descending.")

    def _stage_12_verify_score_threshold(self) -> None:
        """Verify results satisfy the configured score threshold."""
        threshold = self._get_config().score_threshold
        self._require(all(item.score >= threshold for item in self.results), "A score is below score_threshold.")

    def _stage_13_verify_embedding_ids_unique(self) -> None:
        """Verify embedding IDs are unique."""
        values = [item.embedding_id for item in self.results]
        self._require(len(values) == len(set(values)), "Duplicate embedding IDs were returned.")

    def _stage_14_verify_chunk_ids_unique(self) -> None:
        """Verify chunk IDs are unique."""
        values = [item.chunk.chunk_id for item in self.results]
        self._require(len(values) == len(set(values)), "Duplicate chunk IDs were returned.")

    def _stage_15_verify_embedding_ids_exist(self) -> None:
        """Verify returned embedding IDs exist in loaded metadata."""
        for result in self.results:
            self._require(result.embedding_id in self.metadata_by_embedding_id, f"Unknown embedding ID '{result.embedding_id}'.")

    def _stage_16_verify_chunk_ids_exist(self) -> None:
        """Verify returned chunk IDs exist in loaded metadata."""
        for result in self.results:
            self._require(result.chunk.chunk_id in self.metadata_by_chunk_id, f"Unknown chunk ID '{result.chunk.chunk_id}'.")

    def _stage_17_verify_metadata_relationships(self) -> None:
        """Verify each result maps to the correct FAISS metadata record."""
        for result in self.results:
            metadata = self.metadata_by_embedding_id[result.embedding_id]
            self._require(metadata.chunk_id == result.chunk.chunk_id, "Embedding-to-chunk relationship mismatch.")
            self._require(metadata.content == result.chunk.content, "Result content differs from persisted metadata.")
            self._require(metadata.title == result.chunk.title, "Result title differs from persisted metadata.")
            self._require(result.chunk.embedding_id == result.embedding_id, "Result and chunk embedding IDs differ.")
            self._require(self.metadata_by_row.get(metadata.faiss_row) == metadata, "FAISS row metadata lookup mismatch.")

    def _stage_18_verify_scores_finite(self) -> None:
        """Verify every returned score is finite."""
        self._require(all(np.isfinite(item.score) for item in self.results), "A returned score is non-finite.")
        self._require(all(np.isfinite(item.distance) for item in self.results), "A returned distance is non-finite.")

    def _stage_19_verify_ranks_positive(self) -> None:
        """Verify every returned rank is positive."""
        self._require(all(item.rank > 0 for item in self.results), "A returned rank is not positive.")

    def _stage_20_verify_content(self) -> None:
        """Verify retrieved chunks contain non-empty content."""
        for result in self.results:
            self._require(isinstance(result.chunk.content, str) and bool(result.chunk.content.strip()), "A retrieved chunk has empty content.")

    def _stage_21_verify_whitespace_handling(self) -> None:
        """Verify surrounding query whitespace is ignored consistently."""
        stripped = self._get_retriever().retrieve(BASIC_QUERY)
        padded = self._get_retriever().retrieve(f"   {BASIC_QUERY}   ")
        self._compare_results(stripped, padded, "Whitespace handling changed retrieval output.")

    def _stage_22_verify_blank_rejection(self) -> None:
        """Verify an empty query raises RetrieverValidationError."""
        self._expect_validation_error("")

    def _stage_23_verify_whitespace_rejection(self) -> None:
        """Verify a whitespace-only query raises RetrieverValidationError."""
        self._expect_validation_error("     ")

    def _stage_24_verify_non_string_rejection(self) -> None:
        """Verify non-string queries raise RetrieverValidationError."""
        self._expect_validation_error(None)
        self._expect_validation_error(123)

    def _stage_25_verify_top_k(self) -> None:
        """Verify top_k limits FAISS candidates and returned results."""
        config = RetrievalConfig(top_k=5, max_results=5, score_threshold=-1.0)
        results = self._create_retriever(config).retrieve(BASIC_QUERY)
        self._require(len(results) <= 5, "top_k=5 returned more than five results.")

    def _stage_26_verify_max_results(self) -> None:
        """Verify max_results limits final results."""
        config = RetrievalConfig(top_k=20, max_results=3, score_threshold=-1.0)
        results = self._create_retriever(config).retrieve(BASIC_QUERY)
        self._require(len(results) <= 3, "max_results=3 returned more than three results.")
        self._require([item.rank for item in results] == list(range(1, len(results) + 1)), "Ranks were not rebuilt after limiting.")

    def _stage_27_verify_threshold(self) -> None:
        """Verify a high score threshold is applied correctly."""
        config = RetrievalConfig(top_k=20, max_results=10, score_threshold=HIGH_SCORE_THRESHOLD)
        results = self._create_retriever(config).retrieve(BASIC_QUERY)
        self._require(all(item.score >= HIGH_SCORE_THRESHOLD for item in results), "High-threshold retrieval returned an invalid score.")

    def _stage_28_verify_determinism(self) -> None:
        """Verify repeated retrieval is deterministic."""
        first = self._get_retriever().retrieve(BASIC_QUERY)
        second = self._get_retriever().retrieve(BASIC_QUERY)
        self._compare_results(first, second, "Repeated retrieval was not deterministic.")

    def _stage_29_verify_multiple_queries(self) -> None:
        """Verify successful retrieval for multiple financial query types."""
        for query in MULTIPLE_QUERIES:
            results = self._timed_retrieve(self._get_retriever(), query)
            self._validate_result_list(results)
            self._log_query_statistics(query, results)

    def _stage_30_verify_faiss_ordering(self) -> None:
        """Verify direct FAISS ordering and Retriever output independently."""
        loaded = self._get_loaded_index()
        config = self._get_config()
        embedding = self._encode_query_independently(BASIC_QUERY)
        count = min(config.top_k, loaded.vector_count)
        scores, indices = loaded.index.search(embedding.reshape(1, -1), count)
        direct_scores = np.asarray(scores[0], dtype=np.float32)
        direct_indices = np.asarray(indices[0], dtype=np.int64)
        self._require(len(direct_scores) == len(direct_indices) == count, "Direct FAISS result shape mismatch.")
        self._require(bool(np.isfinite(direct_scores).all()), "Direct FAISS scores contain non-finite values.")
        self._require(np.all(direct_scores[:-1] >= direct_scores[1:]), "FAISS candidates are not score ordered.")
        self._require(all(0 <= int(row) < loaded.vector_count for row in direct_indices), "Direct FAISS returned an invalid row.")
        expected = self._expected_results_from_direct_search(direct_scores, direct_indices, config)
        self._compare_results(expected, self.results, "Retriever output differs from independent FAISS derivation.")
        self.query_embedding = embedding
        self.direct_scores = direct_scores
        self.direct_indices = direct_indices

    def _stage_31_verify_query_dimension(self) -> None:
        """Verify independent query embedding dimension matches the index."""
        embedding = self._get_query_embedding()
        self._require(embedding.shape == (self._get_loaded_index().dimension,), "Query embedding dimension mismatch.")
        self._require(embedding.dtype == np.float32, "Query embedding must use float32.")
        self._require(bool(np.isfinite(embedding).all()), "Query embedding contains non-finite values.")
        self._require(np.isclose(float(np.linalg.norm(embedding)), NORMALIZATION_TARGET, atol=NORMALIZATION_TOLERANCE), "Query embedding is not normalized.")

    def _stage_32_verify_model_dimension(self) -> None:
        """Verify embedding model dimension matches the loaded index."""
        model = self._get_embedding_model()
        loaded = self._get_loaded_index()
        self._require(model.dimension == loaded.dimension, "Embedding model dimension differs from FAISS dimension.")
        self._require(model.model_name == loaded.index_metadata.model_name, "Embedding model family differs from index model.")
        self._require(isinstance(loaded.index, faiss.IndexFlatIP), "Retriever index must be FAISS IndexFlatIP.")
        self._require(loaded.index_metadata.metric == "IP", "Index metadata metric must be IP.")

    def _stage_33_verify_no_non_finite_scores(self) -> None:
        """Verify no NaN or infinite values exist in all observed scores."""
        direct_scores = self._get_direct_scores()
        self._require(bool(np.isfinite(direct_scores).all()), "Direct FAISS scores contain NaN or infinity.")
        self._require(all(np.isfinite(value.score) and np.isfinite(value.distance) for value in self.results), "Retriever scores contain NaN or infinity.")

    def _stage_34_verify_empty_results(self) -> None:
        """Verify an excluding threshold returns an empty list safely."""
        config = RetrievalConfig(top_k=20, max_results=10, score_threshold=HIGH_SCORE_THRESHOLD)
        results = self._create_retriever(config).retrieve("A deliberately unrelated semantic query with no exact indexed vector")
        self._require(isinstance(results, list), "Empty-result retrieval did not return a list.")
        self._require(results == [], "Excluding threshold should return an empty result list.")

    def _expected_results_from_direct_search(
        self,
        scores: NDArray[np.float32],
        indices: NDArray[np.int64],
        config: RetrievalConfig,
    ) -> list[RetrievalResult]:
        """Independently derive expected public results from FAISS output."""
        candidates: list[tuple[EmbeddingMetadataRecord, float]] = []
        for score, row in zip(scores, indices, strict=True):
            metadata = self.metadata_by_row[int(row)]
            candidates.append((metadata, float(np.clip(score, -1.0, 1.0))))
        best: dict[str, tuple[EmbeddingMetadataRecord, float]] = {}
        for metadata, score in candidates:
            current = best.get(metadata.chunk_id)
            if current is None or score > current[1]:
                best[metadata.chunk_id] = (metadata, score)
        ordered = sorted(
            (item for item in best.values() if item[1] >= config.score_threshold),
            key=lambda item: (-item[1], -item[1], item[0].chunk_id, item[0].embedding_id),
        )[: config.max_results]
        actual_by_embedding = {item.embedding_id: item for item in self.results}
        expected: list[RetrievalResult] = []
        for rank, (metadata, score) in enumerate(ordered, start=1):
            actual = actual_by_embedding.get(metadata.embedding_id)
            self._require(actual is not None, f"Expected embedding '{metadata.embedding_id}' was not returned.")
            expected.append(actual.model_copy(update={"score": score, "distance": score, "rank": rank}))
        return expected

    def _build_metadata_lookups(self) -> None:
        """Build independently validated metadata lookup maps."""
        loaded = self._get_loaded_index()
        for record in loaded.embedding_metadata:
            self._require(record.embedding_id not in self.metadata_by_embedding_id, "Duplicate metadata embedding ID.")
            self._require(record.chunk_id not in self.metadata_by_chunk_id, "Duplicate metadata chunk ID.")
            self._require(record.faiss_row not in self.metadata_by_row, "Duplicate metadata FAISS row.")
            self.metadata_by_embedding_id[record.embedding_id] = record
            self.metadata_by_chunk_id[record.chunk_id] = record
            self.metadata_by_row[record.faiss_row] = record
        self._require(set(self.metadata_by_row) == set(range(loaded.vector_count)), "Metadata rows do not cover the FAISS index.")

    def _encode_query_independently(self, query: str) -> NDArray[np.float32]:
        """Encode a normalized query independently of Retriever."""
        try:
            encoded = self._get_embedding_model().encode(query.strip())
        except Exception as exc:
            raise VerificationError("Independent query encoding failed.") from exc
        return np.ascontiguousarray(encoded, dtype=np.float32)

    def _create_retriever(self, config: RetrievalConfig) -> Retriever:
        """Create a Retriever for a test configuration."""
        try:
            return Retriever(self._get_loaded_index(), config, self._get_embedding_model())
        except Exception as exc:
            raise VerificationError("Test Retriever initialization failed.") from exc

    def _timed_retrieve(self, retriever: Retriever, query: str) -> list[RetrievalResult]:
        """Execute retrieval and record latency."""
        started = perf_counter()
        try:
            results = retriever.retrieve(query)
        except Exception as exc:
            raise VerificationError(f"Retrieval failed for query {query!r}.") from exc
        self.latencies[query] = perf_counter() - started
        self._log_query_statistics(query, results)
        return results

    def _expect_validation_error(self, query: object) -> None:
        """Require RetrieverValidationError for an invalid query."""
        try:
            self._get_retriever().retrieve(query)  # type: ignore[arg-type]
        except RetrieverValidationError:
            return
        except Exception as exc:
            raise VerificationError(
                f"Invalid query {query!r} raised {type(exc).__name__}, expected RetrieverValidationError."
            ) from exc
        raise VerificationError(f"Invalid query {query!r} did not raise RetrieverValidationError.")

    def _compare_results(
        self,
        first: list[RetrievalResult],
        second: list[RetrievalResult],
        message: str,
    ) -> None:
        """Compare two retrieval result sequences."""
        self._require(len(first) == len(second), message)
        for left, right in zip(first, second, strict=True):
            self._require(left.embedding_id == right.embedding_id, message)
            self._require(left.chunk.chunk_id == right.chunk.chunk_id, message)
            self._require(left.rank == right.rank, message)
            self._require(np.isclose(left.score, right.score, atol=SCORE_TOLERANCE), message)
            self._require(np.isclose(left.distance, right.distance, atol=SCORE_TOLERANCE), message)

    def _validate_result_list(self, results: object) -> None:
        """Validate the outer retrieval return type."""
        self._require(isinstance(results, list), "Retriever must return a list.")
        self._require(all(isinstance(item, RetrievalResult) for item in results), "Result list contains an invalid object.")

    def _log_query_statistics(self, query: str, results: list[RetrievalResult]) -> None:
        """Log statistics for one test query."""
        LOGGER.info("Query                 : %s", query)
        LOGGER.info("Candidate/result count: %d", len(results))
        LOGGER.info("Top score             : %s", f"{results[0].score:.6f}" if results else "N/A")
        LOGGER.info("Lowest returned score : %s", f"{results[-1].score:.6f}" if results else "N/A")
        LOGGER.info("Top chunk ID          : %s", results[0].chunk.chunk_id if results else "N/A")
        LOGGER.info("Retrieval latency     : %.6f seconds", self.latencies.get(query, 0.0))

    def _print_statistics(self) -> None:
        """Print final Retriever and index statistics."""
        loaded = self._get_loaded_index()
        model = self._get_embedding_model()
        config = self._get_config()
        LOGGER.info("FAISS vector count    : %d", loaded.vector_count)
        LOGGER.info("FAISS dimension       : %d", loaded.dimension)
        LOGGER.info("Embedding model name  : %s", model.model_name)
        LOGGER.info("Embedding dimension   : %d", model.dimension)
        LOGGER.info("top_k                  : %d", config.top_k)
        LOGGER.info("max_results            : %d", config.max_results)
        LOGGER.info("score_threshold        : %.6f", config.score_threshold)

    def _required_paths(self) -> tuple[Path, Path, Path]:
        """Return required persisted artifact paths."""
        return (
            self.index_directory / INDEX_FILE_NAME,
            self.index_directory / EMBEDDING_METADATA_FILE_NAME,
            self.index_directory / INDEX_METADATA_FILE_NAME,
        )

    def _get_loaded_index(self) -> LoadedIndex:
        """Return the loaded index or fail verification."""
        self._require(isinstance(self.loaded_index, LoadedIndex), "LoadedIndex is unavailable.")
        return self.loaded_index

    def _get_embedding_model(self) -> EmbeddingModel:
        """Return the embedding model or fail verification."""
        self._require(isinstance(self.embedding_model, EmbeddingModel), "EmbeddingModel is unavailable.")
        return self.embedding_model

    def _get_config(self) -> RetrievalConfig:
        """Return the retrieval config or fail verification."""
        self._require(isinstance(self.config, RetrievalConfig), "RetrievalConfig is unavailable.")
        return self.config

    def _get_retriever(self) -> Retriever:
        """Return the Retriever or fail verification."""
        self._require(isinstance(self.retriever, Retriever), "Retriever is unavailable.")
        return self.retriever

    def _get_query_embedding(self) -> NDArray[np.float32]:
        """Return the independent query embedding."""
        self._require(isinstance(self.query_embedding, np.ndarray), "Query embedding is unavailable.")
        return self.query_embedding

    def _get_direct_scores(self) -> NDArray[np.float32]:
        """Return direct FAISS scores."""
        self._require(isinstance(self.direct_scores, np.ndarray), "Direct FAISS scores are unavailable.")
        return self.direct_scores

    @staticmethod
    def _require(condition: bool, message: str) -> None:
        """Raise VerificationError when an invariant is false."""
        if not condition:
            raise VerificationError(message)

    @staticmethod
    def _print_heading(text: str) -> None:
        """Print a top-level verification banner."""
        print(BANNER)
        print(text)
        print(BANNER)

    @staticmethod
    def _print_stage(number: int, title: str) -> None:
        """Print and log one verification stage."""
        text = f"Stage {number}: {title.strip()}"
        print(text)
        LOGGER.info(text)


def _fail(exc: BaseException) -> NoReturn:
    """Log verification failure and terminate with a nonzero status."""
    LOGGER.exception("Retriever verification failed: %s", exc)
    RetrieverVerifier._print_heading("RETRIEVER VERIFICATION FAILED")
    raise SystemExit(1) from exc


def main() -> int:
    """Run Retriever verification and return a process exit code."""
    try:
        RetrieverVerifier().run()
    except Exception as exc:
        _fail(exc)
    RetrieverVerifier._print_heading("RETRIEVER VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
