"""
Chunk Builder

Coordinates every chunker and converts one Document
into retrieval-ready chunks.

The builder itself performs no chunking logic.

Each specialized chunker is responsible for transforming
one document component into one or more chunks.
"""

from __future__ import annotations

from config.logger import get_logger

from chunking.chunkers.narrative_chunker import NarrativeChunker

from schemas.chunk import AnyChunk
from schemas.sec_filing import Document

logger = get_logger(__name__)


class ChunkBuilder:
    """
    Builds retrieval chunks from a Document.
    """

    def __init__(self):

        self.narrative_chunker = NarrativeChunker()

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def build(
        self,
        document: Document,
    ) -> list[AnyChunk]:

        logger.info(
            "Building retrieval chunks."
        )

        chunks: list[AnyChunk] = []

        chunks.extend(

            self._build_narratives(document)

        )

        logger.info(

            "Generated %d chunks.",

            len(chunks),

        )

        return chunks

    # ---------------------------------------------------------
    # Private
    # ---------------------------------------------------------

    def _build_narratives(
        self,
        document: Document,
    ) -> list[AnyChunk]:

        output: list[AnyChunk] = []

        for index, block in enumerate(

            document.narrative_blocks

        ):

            output.append(

                self.narrative_chunker.build(

                    document.metadata,

                    block,

                    index,

                )

            )

        return output