"""
Agent workflow exceptions.
"""

from exceptions.base import FRAException


class AgentError(FRAException):
    """Base agent exception."""
    pass


class PlanningError(AgentError):
    """Planner failed."""
    pass


class VerificationError(AgentError):
    """Verification failed."""
    pass


class AnswerGenerationError(AgentError):
    """Answer generation failed."""
    pass