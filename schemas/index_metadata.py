"""
Index Metadata Schema

Represents metadata describing a FAISS vector index.

The metadata is stored separately from the FAISS binary index so that
the retrieval system can validate compatibility before loading or
querying the index.
"""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class IndexMetadata(BaseModel):
    """
    Metadata describing a FAISS vector index.

    Attributes
    ----------
    project_name
        Name of the project that created the index.

    schema_version
        Metadata schema version.

    model_name
        Embedding model used to generate vectors.

    index_type
        FAISS index implementation.

    metric
        Similarity metric used by the index.

    dimension
        Embedding dimension.

    vector_count
        Number of vectors stored.

    normalized
        Whether vectors were normalized before indexing.

    faiss_version
        Installed FAISS version.

    created_at
        UTC timestamp when the index was built.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
    )

    project_name: str = Field(
        min_length=1,
        description="Project that created the index.",
    )

    schema_version: str = Field(
        default="1.0.0",
        min_length=1,
        description="Schema version.",
    )

    model_name: str = Field(
        min_length=1,
        description="Embedding model.",
    )

    index_type: str = Field(
        min_length=1,
        description="FAISS index implementation.",
    )

    metric: str = Field(
        min_length=1,
        description="Similarity metric.",
    )

    dimension: int = Field(
        gt=0,
        description="Embedding dimension.",
    )

    vector_count: int = Field(
        ge=0,
        description="Number of indexed vectors.",
    )

    normalized: bool = Field(
        description="Whether vectors are normalized.",
    )

    faiss_version: str = Field(
        min_length=1,
        description="Installed FAISS version.",
    )

    created_at: datetime = Field(
        default_factory=lambda: datetime.now(UTC),
        description="UTC creation timestamp.",
    )

    matrix_checksum: str = Field(
        min_length=64,
        max_length=64,
        description="SHA-256 checksum of the embedding matrix.",
    )

    @field_validator("matrix_checksum")
    @classmethod
    def validate_checksum(
        cls,
        value: str,
    ) -> str:
        value = value.strip().lower()

        if len(value) != 64:
            raise ValueError(
                "Matrix checksum must be a SHA-256 hex digest."
            )

        return value

    @field_validator(
        "project_name",
        "schema_version",
        "model_name",
        "index_type",
        "metric",
        "faiss_version",
    )
    @classmethod
    def validate_non_blank(
        cls,
        value: str,
    ) -> str:
        """
        Ensure string fields are not blank.
        """
        value = value.strip()

        if not value:
            raise ValueError(
                "Field cannot be blank."
            )

        return value

    @field_validator("metric")
    @classmethod
    def validate_metric(
        cls,
        value: str,
    ) -> str:
        """
        Validate supported similarity metric.
        """
        metric = value.upper()

        supported_metrics = {
            "IP",
            "L2",
        }

        if metric not in supported_metrics:
            raise ValueError(
                "Unsupported FAISS metric "
                f"'{value}'."
            )

        return metric

    @field_validator("index_type")
    @classmethod
    def validate_index_type(
        cls,
        value: str,
    ) -> str:
        """
        Validate supported FAISS index type.
        """
        supported_index_types = {
            "IndexFlatIP",
            "IndexFlatL2",
            "IndexHNSWFlat",
            "IndexIVFFlat",
            "IndexIVFPQ",
        }

        if value not in supported_index_types:
            raise ValueError(
                "Unsupported FAISS index type "
                f"'{value}'."
            )

        return value

    @field_validator("created_at")
    @classmethod
    def validate_timestamp(
        cls,
        value: datetime,
    ) -> datetime:
        """
        Ensure timestamp is timezone-aware.
        """
        if value.tzinfo is None:
            raise ValueError(
                "created_at must contain timezone information."
            )

        return value