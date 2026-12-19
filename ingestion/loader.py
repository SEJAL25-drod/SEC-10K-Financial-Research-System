"""
Production-grade filing loader.

Responsibilities
----------------
1. Validate extraction directory
2. Validate required files
3. Read JSON files
4. Return RawFiling object

No parsing.
No assembling.
No chunking.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from config.logger import get_logger
from exceptions.base import FileOperationError
from schemas.raw_filing import RawFiling

logger = get_logger(__name__)


class FilingLoader:
    """
    Loads extraction outputs for a single SEC filing.
    """

    REQUIRED_FILES = {
        "text_sections": "text_sections.json",
        "narrative": "separated_text.json",
        "tables": "tables.json",
        "income_statement": "income_statement.json",
        "balance_sheet": "balance_sheet.json",
        "cash_flow": "cash_flow.json",
    }

    def __init__(self, filing_directory: Path):

        self.filing_directory = filing_directory

    def _validate_directory(self) -> None:
        """
        Validate extraction directory exists.
        """

        if not self.filing_directory.exists():
            raise FileOperationError(
                f"Directory not found: {self.filing_directory}"
            )

        if not self.filing_directory.is_dir():
            raise FileOperationError(
                f"Expected directory: {self.filing_directory}"
            )

    def _validate_required_files(self) -> None:
        """
        Ensure every extraction output exists.
        """

        missing = []

        for filename in self.REQUIRED_FILES.values():

            path = self.filing_directory / filename

            if not path.exists():
                missing.append(filename)

        if missing:
            raise FileOperationError(
                "Missing extraction outputs:\n"
                + "\n".join(missing)
            )

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        """
        Read one JSON file.
        """

        try:

            with path.open(
                "r",
                encoding="utf-8"
            ) as f:

                return json.load(f)

        except json.JSONDecodeError as exc:

            raise FileOperationError(
                f"Invalid JSON:\n{path}"
            ) from exc

    def load(self) -> RawFiling:
        """
        Load complete filing.
        """

        logger.info(
            "Loading filing from %s",
            self.filing_directory,
        )

        self._validate_directory()

        self._validate_required_files()

        data = {}

        for key, filename in self.REQUIRED_FILES.items():

            path = self.filing_directory / filename

            logger.info(
                "Reading %s",
                filename,
            )

            data[key] = self._read_json(path)

        logger.info(
            "Successfully loaded filing."
        )

        return RawFiling(**data)