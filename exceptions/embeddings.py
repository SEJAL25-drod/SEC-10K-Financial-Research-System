"""
Embedding related exceptions.
"""

from exceptions.base import FRAException


class EmbeddingError(FRAException):
    """Embedding generation failed."""
    pass


class IndexCreationError(EmbeddingError):
    """Vector index creation failed."""
    pass