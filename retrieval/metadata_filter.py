from __future__ import annotations

from config.logger import get_logger
from exceptions.base import RetrievalError
from schemas.metadata_filter import MetadataFilter
from schemas.retrieval_result import RetrievalResult


logger = get_logger(__name__)


class MetadataFilterError(RetrievalError):
    """Raised when metadata filtering fails."""


class MetadataFilterValidationError(MetadataFilterError):
    """Raised when metadata filter input validation fails."""


class MetadataFilterEngine:
    """Filter retrieval results using structured metadata constraints."""

    def filter(
        self,
        results: list[RetrievalResult],
        metadata_filter: MetadataFilter | None,
    ) -> list[RetrievalResult]:
        """Filter retrieval results while preserving order and identity.

        Args:
            results: Ordered retrieval results to filter.
            metadata_filter: Optional structured metadata constraints.

        Returns:
            Retrieval results satisfying every active metadata constraint.

        Raises:
            MetadataFilterValidationError: If results or metadata_filter is
                invalid.
            MetadataFilterError: If metadata filtering fails unexpectedly.
        """
        self._validate_results(results)
        self._validate_metadata_filter(metadata_filter)

        logger.info(
            "Starting metadata filtering for %d retrieval results.",
            len(results),
        )

        if not results:
            logger.info(
                "Metadata filtering completed with no input results."
            )
            return []

        if metadata_filter is None:
            logger.info(
                "No metadata filter provided; returning original results."
            )
            return results

        if not self._has_active_filters(metadata_filter):
            logger.info(
                "Metadata filter has no active constraints; "
                "returning original results."
            )
            return results

        logger.info(
            "Applying metadata filters: %s.",
            self._active_filter_names(metadata_filter),
        )

        try:
            filtered_results = [
                result
                for result in results
                if self._matches_filter(result, metadata_filter)
            ]
        except MetadataFilterError:
            raise
        except Exception as exc:
            logger.exception(
                "Unexpected failure while filtering retrieval results."
            )
            raise MetadataFilterError(
                "Failed to apply metadata filters to retrieval results."
            ) from exc

        removed_count = len(results) - len(filtered_results)

        logger.info(
            "Metadata filtering completed with %d results.",
            len(filtered_results),
        )
        logger.info(
            "Metadata filtering removed %d results.",
            removed_count,
        )

        return filtered_results

    @staticmethod
    def _validate_results(
        results: list[RetrievalResult],
    ) -> None:
        """Validate the retrieval result collection.

        Args:
            results: Retrieval results to validate.

        Raises:
            MetadataFilterValidationError: If results is None, is not a list,
                or contains an invalid result object.
        """
        if results is None:
            raise MetadataFilterValidationError(
                "Retrieval results cannot be None."
            )

        if not isinstance(results, list):
            raise MetadataFilterValidationError(
                "Retrieval results must be a list."
            )

        for index, result in enumerate(results):
            if not isinstance(result, RetrievalResult):
                raise MetadataFilterValidationError(
                    "Retrieval result at index "
                    f"{index} must be a RetrievalResult."
                )

            if result.chunk is None:
                raise MetadataFilterValidationError(
                    f"Retrieval result at index {index} has no chunk."
                )

            if result.chunk.metadata is None:
                raise MetadataFilterValidationError(
                    "Retrieval result at index "
                    f"{index} has no chunk metadata."
                )

    @staticmethod
    def _validate_metadata_filter(
        metadata_filter: MetadataFilter | None,
    ) -> None:
        """Validate the optional metadata filter.

        Args:
            metadata_filter: Metadata filter to validate.

        Raises:
            MetadataFilterValidationError: If metadata_filter is not None and
                is not a MetadataFilter instance.
        """
        if (
            metadata_filter is not None
            and not isinstance(metadata_filter, MetadataFilter)
        ):
            raise MetadataFilterValidationError(
                "metadata_filter must be a MetadataFilter instance or None."
            )

    def _matches_filter(
        self,
        result: RetrievalResult,
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Determine whether one result satisfies all active constraints."""
        return (
            self._matches_ticker(result, metadata_filter)
            and self._matches_fiscal_year(result, metadata_filter)
            and self._matches_chunk_type(result, metadata_filter)
            and self._matches_section_key(result, metadata_filter)
            and self._matches_section_name(result, metadata_filter)
        )

    @staticmethod
    def _matches_ticker(
        result: RetrievalResult,
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Determine whether a result matches the ticker constraint."""
        if metadata_filter.ticker is None:
            return True
        return result.chunk.metadata.ticker == metadata_filter.ticker

    @staticmethod
    def _matches_fiscal_year(
        result: RetrievalResult,
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Determine whether a result matches the fiscal-year constraint."""
        if metadata_filter.fiscal_year is None:
            return True
        return (
            result.chunk.metadata.fiscal_year
            == metadata_filter.fiscal_year
        )

    @staticmethod
    def _matches_chunk_type(
        result: RetrievalResult,
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Determine whether a result matches the chunk-type constraint."""
        if metadata_filter.chunk_type is None:
            return True
        return (
            result.chunk.metadata.chunk_type
            == metadata_filter.chunk_type
        )

    @staticmethod
    def _matches_section_key(
        result: RetrievalResult,
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Determine whether a result matches the section-key constraint."""
        if metadata_filter.section_key is None:
            return True
        return (
            result.chunk.metadata.section_key
            == metadata_filter.section_key
        )

    @staticmethod
    def _matches_section_name(
        result: RetrievalResult,
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Determine whether a result matches the section-name constraint."""
        if metadata_filter.section_name is None:
            return True
        return (
            result.chunk.metadata.section_name
            == metadata_filter.section_name
        )

    @staticmethod
    def _has_active_filters(
        metadata_filter: MetadataFilter,
    ) -> bool:
        """Return whether the metadata filter has active constraints."""
        return any(
            value is not None
            for value in (
                metadata_filter.ticker,
                metadata_filter.fiscal_year,
                metadata_filter.chunk_type,
                metadata_filter.section_key,
                metadata_filter.section_name,
            )
        )

    @staticmethod
    def _active_filter_names(
        metadata_filter: MetadataFilter,
    ) -> tuple[str, ...]:
        """Return names of active metadata filter fields."""
        active_filters: list[str] = []

        if metadata_filter.ticker is not None:
            active_filters.append("ticker")
        if metadata_filter.fiscal_year is not None:
            active_filters.append("fiscal_year")
        if metadata_filter.chunk_type is not None:
            active_filters.append("chunk_type")
        if metadata_filter.section_key is not None:
            active_filters.append("section_key")
        if metadata_filter.section_name is not None:
            active_filters.append("section_name")

        return tuple(active_filters)
