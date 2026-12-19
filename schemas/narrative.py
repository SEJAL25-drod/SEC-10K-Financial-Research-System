"""
Narrative block schema.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from schemas.common import Position
from schemas.common import Provenance


class NarrativeBlock(BaseModel):
    """
    Smallest narrative retrieval unit.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="ignore"
    )

    block_id: str

    section_key: str

    section_name: str

    subsection: str | None = None

    content: str

    word_count: int = 0

    token_count: int = 0

    page_number: int | None = None

    provenance: Provenance

    position: Position | None = None

    embedding_id: str | None = None