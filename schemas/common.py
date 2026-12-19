"""
Common reusable schema objects.
"""

from pydantic import BaseModel, Field


class Provenance(BaseModel):
    """
    Describes where an object originated from.
    """

    source_file: str

    page_number: int | None = None

    section: str | None = None

    subsection: str | None = None


class Position(BaseModel):
    """
    Position of an element within a filing.
    """

    start_index: int | None = None

    end_index: int | None = None