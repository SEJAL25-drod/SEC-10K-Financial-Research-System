"""
Base Chunker

Abstract base class for every chunker in the Financial
Research Agent.

Responsibilities
----------------
• Shared services
• Token counting
• Word counting
• Content validation
• Text normalization
• Common logging

This class contains NO chunking logic.
"""

from __future__ import annotations

from abc import ABC
from abc import abstractmethod

from config.logger import get_logger

from chunking.services.identifier_service import IdentifierService
from chunking.services.metadata_builder import MetadataBuilder
from chunking.services.tokenizer import TokenService

logger = get_logger(__name__)


class BaseChunker(ABC):
    """
    Base class for every chunker.

    Child classes include

    • NarrativeChunker
    • TableChunker
    • FinancialChunker
    • SummaryChunker
    • CrossReferenceChunker

    This class provides common utilities only.
    """

    def __init__(self):

        # Shared Services

        self.identifier = IdentifierService()

        self.metadata_builder = MetadataBuilder()

        self.tokenizer = TokenService()

    # =====================================================
    # Public API
    # =====================================================

    @abstractmethod
    def build(self, *args, **kwargs):
        """
        Build retrieval chunks.

        Must be implemented by subclasses.
        """
        raise NotImplementedError

    # =====================================================
    # Token Utilities
    # =====================================================

    def word_count(
        self,
        text: str,
    ) -> int:
        """
        Count words using TokenService.
        """

        return self.tokenizer.count_words(text)

    def token_count(
        self,
        text: str,
    ) -> int:
        """
        Count tokens using TokenService.
        """

        return self.tokenizer.count_tokens(text)

    # =====================================================
    # Validation
    # =====================================================

    @staticmethod
    def validate_content(
        text: str,
    ) -> None:
        """
        Validate chunk content.
        """

        if text is None:

            raise ValueError(
                "Chunk content cannot be None."
            )

        if not text.strip():

            raise ValueError(
                "Chunk content cannot be empty."
            )

    @staticmethod
    def validate_title(
        title: str | None,
    ) -> None:
        """
        Validate optional title.
        """

        if title is None:

            return

        if not title.strip():

            raise ValueError(
                "Chunk title cannot be blank."
            )

    # =====================================================
    # Cleaning
    # =====================================================

    @staticmethod
    def normalize_text(
        text: str,
    ) -> str:
        """
        Normalize whitespace.

        Multiple spaces/newlines become
        a single space.
        """

        if not text:

            return ""

        return " ".join(text.split())

    # =====================================================
    # Logging
    # =====================================================

    @staticmethod
    def log_start(
        chunk_name: str,
    ) -> None:

        logger.info(
            "Building %s...",
            chunk_name,
        )

    @staticmethod
    def log_finish(
        chunk_name: str,
        total_chunks: int,
    ) -> None:

        logger.info(
            "Created %d %s.",
            total_chunks,
            chunk_name,
        )

    @staticmethod
    def log_skip(
        reason: str,
    ) -> None:

        logger.warning(
            "Skipping chunk: %s",
            reason,
        )

    @staticmethod
    def log_chunk_creation(
        chunk_id: str,
    ) -> None:

        logger.debug(
            "Created chunk: %s",
            chunk_id,
        )