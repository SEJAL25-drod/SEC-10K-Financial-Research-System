"""
Validation related exceptions.
"""

from exceptions.base import FRAException


class ValidationError(FRAException):
    """Base validation exception."""
    pass


class MetadataValidationError(ValidationError):
    """Invalid document metadata."""
    pass


class SchemaValidationError(ValidationError):
    """Schema validation failed."""
    pass