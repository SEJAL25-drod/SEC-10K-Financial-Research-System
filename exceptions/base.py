"""
Base exception hierarchy for the Financial Research Agent.

All custom exceptions inherit from FRAException.
"""


class FRAException(Exception):
    """
    Base exception for the Financial Research Agent.
    """

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


# ==========================================================
# Configuration
# ==========================================================

class ConfigurationError(FRAException):
    """Raised when project configuration is invalid."""
    pass


# ==========================================================
# File System
# ==========================================================

class FileOperationError(FRAException):
    """Raised when reading or writing files fails."""
    pass


# ==========================================================
# Parsing
# ==========================================================

class ParsingError(FRAException):
    """
    Raised when JSON or extracted SEC data
    cannot be converted into domain objects.
    """
    pass


# ==========================================================
# Validation
# ==========================================================

class ValidationError(FRAException):
    """
    Raised when a schema or business rule
    validation fails.
    """
    pass


# ==========================================================
# Pipeline
# ==========================================================

class PipelineError(FRAException):
    """
    Raised when the ingestion pipeline fails.
    """
    pass


# ==========================================================
# Retrieval
# ==========================================================

class RetrievalError(FRAException):
    """
    Raised during retrieval failures.
    """
    pass


# ==========================================================
# Embeddings
# ==========================================================

class EmbeddingError(FRAException):
    """
    Raised during embedding generation.
    """
    pass


# ==========================================================
# Agent
# ==========================================================

class AgentError(FRAException):
    """
    Raised by planner/verifier/answer agents.
    """
    pass