"""
Table Parser

Converts extracted tables.json into Table schema objects.
"""

from __future__ import annotations

import hashlib
from typing import Any

from config.logger import get_logger
from exceptions.base import ParsingError
from schemas.common import Provenance
from schemas.enums import TableType
from schemas.table import Table, TableCell, TableRow

logger = get_logger(__name__)


class TableParser:
    """
    Parses tables.json into Table objects.
    """

    def __init__(self, raw_tables: list[dict[str, Any]]):

        self.raw = raw_tables

    # ---------------------------------------------------------
    # Public API
    # ---------------------------------------------------------

    def parse(self) -> list[Table]:

        logger.info("Parsing SEC tables.")

        if not isinstance(self.raw, list):

            raise ParsingError(
                "tables.json must contain a list."
            )

        tables: list[Table] = []

        for index, table_data in enumerate(self.raw):

            try:

                tables.append(
                    self._create_table(
                        table_data,
                        index,
                    )
                )

            except Exception as exc:

                logger.exception(
                    "Failed parsing table %d",
                    index,
                )

                raise ParsingError(
                    f"Unable to parse table {index}"
                ) from exc

        logger.info(
            "Parsed %d tables.",
            len(tables),
        )

        return tables

    # ---------------------------------------------------------
    # Table Creation
    # ---------------------------------------------------------

    def _create_table(
        self,
        data: dict[str, Any],
        index: int,
    ) -> Table:

        headers = data.get("columns", [])

        rows = self._create_rows(
            data.get("rows", [])
        )

        section = data.get("section", "Unknown")

        subtype = data.get("table_subtype")

        table_type = self._map_table_type(
            data.get("table_type")
        )

        table_id = self._generate_table_id(
            section,
            index,
        )

        return Table(

            table_id=table_id,

            section_key=section,

            section_name=section,

            subsection=None,

            table_type=table_type,

            table_subtype=subtype,

            title=data.get("semantic_label"),

            headers=headers,

            rows=rows,

            surrounding_text=data.get(
                "surrounding_text"
            ),

            semantic_label=data.get(
                "semantic_label"
            ),

            page_number=None,

            provenance=Provenance(

                source_file="tables.json",

                section=section,

                subsection=None,

            ),

            embedding_id=None,
        )

    # ---------------------------------------------------------
    # Row Conversion
    # ---------------------------------------------------------

    def _create_rows(
        self,
        raw_rows: list[dict[str, Any]],
    ) -> list[TableRow]:

        table_rows: list[TableRow] = []

        for row_index, row in enumerate(raw_rows):

            cells: list[TableCell] = []

            column_index = 0

            for key, value in row.items():

                if key.startswith("_"):
                    continue

                cells.append(

                    TableCell(

                        value=None if value == "" else str(value),

                        row_index=row_index,

                        column_index=column_index,

                    )

                )

                column_index += 1

            table_rows.append(

                TableRow(
                    cells=cells
                )

            )

        return table_rows

    # ---------------------------------------------------------
    # Helpers
    # ---------------------------------------------------------

    @staticmethod
    def _map_table_type(
        value: str | None,
    ) -> TableType:

        if value is None:
            return TableType.OTHER

        value = value.lower()

        if value == "financial":
            return TableType.FINANCIAL

        if value == "segment":
            return TableType.SEGMENT

        if value == "risk":
            return TableType.RISK

        if value == "shareholder":
            return TableType.SHAREHOLDER

        return TableType.OTHER

    @staticmethod
    def _generate_table_id(
        section: str,
        index: int,
    ) -> str:

        digest = hashlib.sha1(
            f"{section}_{index}".encode()
        ).hexdigest()

        return f"TBL_{digest[:16]}"