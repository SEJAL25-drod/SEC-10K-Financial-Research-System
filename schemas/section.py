"""
SEC Filing Section Model
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class Section(BaseModel):
    """
    Represents one SEC filing section.

    Example:
        Item 1
        Business
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="ignore"
    )

    section_id: str = Field(
        ...,
        description="Unique section identifier."
    )

    section_key: str = Field(
        ...,
        description="SEC item key. Example: Item 1"
    )

    section_name: str = Field(
        ...,
        description="Business, Risk Factors..."
    )

    text: str = Field(
        default=""
    )

    subsection_titles: list[str] = Field(
        default_factory=list
    )

    page_start: int | None = None

    page_end: int | None = None

    word_count: int = 0

    token_count: int = 0