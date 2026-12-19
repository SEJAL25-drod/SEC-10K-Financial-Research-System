"""
SEC Table Models
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from schemas.common import Provenance
from schemas.enums import TableType


class TableCell(BaseModel):

    model_config = ConfigDict(extra="ignore")

    value: str | None = None

    row_index: int

    column_index: int


class TableRow(BaseModel):

    model_config = ConfigDict(extra="ignore")

    cells: list[TableCell] = Field(default_factory=list)


class Table(BaseModel):
    """
    Canonical representation of one extracted SEC table.
    """

    model_config = ConfigDict(
        validate_assignment=True,
        extra="ignore"
    )

    table_id: str

    section_key: str

    section_name: str

    subsection: str | None = None

    table_type: TableType = TableType.OTHER

    table_subtype: str | None = None

    title: str | None = None

    headers: list[str] = Field(default_factory=list)

    rows: list[TableRow] = Field(default_factory=list)

    surrounding_text: str | None = None

    semantic_label: str | None = None

    page_number: int | None = None

    provenance: Provenance

    embedding_id: str | None = None