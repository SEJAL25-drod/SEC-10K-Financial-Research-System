"""
Repository responsible for loading and saving
Document objects.
"""

from __future__ import annotations

import json
from pathlib import Path

from schemas.sec_filing import Document


class DocumentRepository:
    """
    Handles persistence of Document objects.
    """

    @staticmethod
    def save(document: Document, output_path: Path) -> None:
        """
        Save a document to disk.
        """

        output_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        with output_path.open(
            "w",
            encoding="utf-8",
        ) as f:

            json.dump(
                document.model_dump(),
                f,
                indent=4,
                ensure_ascii=False,
            )

    @staticmethod
    def load(path: Path) -> Document:
        """
        Load a document from disk.
        """

        with path.open(
            "r",
            encoding="utf-8",
        ) as f:

            data = json.load(f)

        return Document.model_validate(data)