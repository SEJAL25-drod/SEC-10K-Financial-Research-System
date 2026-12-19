"""Controlled query-intent vocabulary for SEC financial research.

QueryIntent represents the research purpose of a question. It remains
separate from metadata constraints and includes unsupported-source intents so
downstream orchestration can report corpus limitations instead of fabricating
answers.
"""

from __future__ import annotations

from enum import Enum


class QueryIntent(str, Enum):
    """Supported high-level intents for SEC financial research questions."""

    FINANCIAL_PERFORMANCE = "financial_performance"
    BUSINESS_STRATEGY = "business_strategy"
    REVENUE_AND_GROWTH = "revenue_and_growth"
    COST_AND_INVESTMENT = "cost_and_investment"
    WORKING_CAPITAL = "working_capital"
    RISK = "risk"
    GOVERNANCE_AND_COMPENSATION = "governance_and_compensation"
    INSIDER_TRADING = "insider_trading"
    AI_AND_TECHNOLOGY = "ai_and_technology"
    M_AND_A = "m_and_a"
    COMPETITIVE_POSITION = "competitive_position"
    GENERAL = "general"
    UNKNOWN = "unknown"
