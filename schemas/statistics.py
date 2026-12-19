"""
Statistics generated after assembling a filing.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class FilingStatistics(BaseModel):

    model_config = ConfigDict(
        validate_assignment=True
    )

    total_sections: int = 0

    total_subsections: int = 0

    total_narrative_blocks: int = 0

    total_tables: int = 0

    total_financial_statements: int = 0

    total_financial_metrics: int = 0

    total_words: int = 0

    total_tokens: int = 0