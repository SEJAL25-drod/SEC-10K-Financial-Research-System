from __future__ import annotations

from enum import Enum


# ==========================================================
# Filing
# ==========================================================

class FilingType(str, Enum):
    TEN_K = "10-K"
    TEN_Q = "10-Q"
    EIGHT_K = "8-K"


# ==========================================================
# Financial Statements
# ==========================================================

class StatementType(str, Enum):
    INCOME_STATEMENT = "Income Statement"
    BALANCE_SHEET = "Balance Sheet"
    CASH_FLOW = "Cash Flow Statement"


class SectionType(str, Enum):
    BUSINESS = "Business"
    RISK_FACTORS = "Risk Factors"
    MDA = "Management Discussion and Analysis"
    FINANCIAL_STATEMENTS = "Financial Statements"
    NOTES = "Notes"
    OTHER = "Other"

# ==========================================================
# Financial Units
# ==========================================================

class FinancialUnit(str, Enum):
    USD = "USD"
    BILLIONS = "Billions"
    MILLIONS = "Millions"
    THOUSANDS = "Thousands"
    SHARES = "Shares"
    PERCENT = "Percent"
    OTHER = "Other"


# ==========================================================
# SEC Table Types
# ==========================================================

class TableType(str, Enum):
    FINANCIAL = "financial"
    NUMERIC = "numeric"
    TEXT = "text"
    MIXED = "mixed"
    OTHER = "other"


# ==========================================================
# Retrieval Chunk Types
# ==========================================================

class ChunkType(str, Enum):
    """
    Every retrieval chunk belongs to one type.

    These values are used by

    • Chunking
    • Embedding
    • Retrieval
    • LangGraph
    • Evaluation
    """

    NARRATIVE = "narrative"

    TABLE_OVERVIEW = "table_overview"

    TABLE_FULL = "table_full"

    TABLE_ROW = "table_row"

    FINANCIAL = "financial"

    SUMMARY = "summary"

    CROSS_REFERENCE = "cross_reference"