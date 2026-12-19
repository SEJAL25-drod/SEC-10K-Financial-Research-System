"""
Exceptions related to document retrieval.
"""

from exceptions.base import FRAException


class RetrievalError(FRAException):
    """Base retrieval exception."""
    pass


class DenseRetrievalError(RetrievalError):
    """Dense retrieval failed."""
    pass


class SparseRetrievalError(RetrievalError):
    """BM25 retrieval failed."""
    pass


class FusionError(RetrievalError):
    """Evidence fusion failed."""
    pass