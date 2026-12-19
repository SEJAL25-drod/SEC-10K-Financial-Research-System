"""
Exceptions related to SEC filing ingestion.
"""

from exceptions.base import FRAException


class IngestionError(FRAException):
    """Base ingestion exception."""
    pass


class FilingExtractionError(IngestionError):
    """Unable to extract filing."""
    pass


class SectionParsingError(IngestionError):
    """Unable to parse filing sections."""
    pass


class FinancialStatementError(IngestionError):
    """Unable to process financial statements."""
    pass