"""
Verify the complete Financial Research Agent ingestion pipeline.

This script validates:

1. Loader
2. Metadata Parser
3. Section Parser
4. Narrative Parser
5. Table Parser
6. Financial Parser
7. Statistics Generator
8. Pipeline

Run:

python -m scripts.verify_pipeline
"""

from pathlib import Path
import traceback

from ingestion.loader import FilingLoader
from ingestion.pipeline import FilingPipeline

from ingestion.parsers.metadata_parser import MetadataParser
from ingestion.parsers.section_parser import SectionParser
from ingestion.parsers.narrative_parser import NarrativeParser
from ingestion.parsers.table_parser import TableParser
from ingestion.parsers.financial_parser import FinancialParser

from ingestion.statistics_generator import StatisticsGenerator


# ==========================================================
# CHANGE THIS ONLY
# ==========================================================

FILING_PATH = Path("sec_data/AAPL/2021")

# ==========================================================


def print_header(title: str):

    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)


def check(name, func):

    print(f"\n{name}")

    try:

        result = func()

        print("✅ PASS")

        return result

    except Exception:

        print("❌ FAIL")

        traceback.print_exc()

        raise


def main():

    print_header("FINANCIAL RESEARCH AGENT")

    print(f"Loading Filing:\n{FILING_PATH}")

    # --------------------------------------------------------
    # Loader
    # --------------------------------------------------------

    raw = check(

        "Loader",

        lambda: FilingLoader(FILING_PATH).load(),

    )

    # --------------------------------------------------------
    # Metadata
    # --------------------------------------------------------

    metadata = check(

        "Metadata Parser",

        lambda: MetadataParser(raw).parse(),

    )

    # --------------------------------------------------------
    # Sections
    # --------------------------------------------------------

    sections = check(

        "Section Parser",

        lambda: SectionParser(

            raw.text_sections

        ).parse(),

    )

    # --------------------------------------------------------
    # Narratives
    # --------------------------------------------------------

    narratives = check(

        "Narrative Parser",

        lambda: NarrativeParser(

            raw.narrative

        ).parse(),

    )

    # --------------------------------------------------------
    # Tables
    # --------------------------------------------------------

    tables = check(

        "Table Parser",

        lambda: TableParser(

            raw.tables

        ).parse(),

    )

    # --------------------------------------------------------
    # Financial Statements
    # --------------------------------------------------------

    def parse_financials():

        return [

            FinancialParser(

                raw.income_statement

            ).parse(),

            FinancialParser(

                raw.balance_sheet

            ).parse(),

            FinancialParser(

                raw.cash_flow

            ).parse(),

        ]

    financials = check(

        "Financial Parser",

        parse_financials,

    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    statistics = check(

        "Statistics Generator",

        lambda: StatisticsGenerator(

            sections,

            narratives,

            tables,

            financials,

        ).generate(),

    )

    # --------------------------------------------------------
    # Pipeline
    # --------------------------------------------------------

    document = check(

        "Pipeline",

        lambda: FilingPipeline(raw).build(),

    )

    # ========================================================
    # SUMMARY
    # ========================================================

    print_header("PIPELINE SUMMARY")

    print(f"Ticker               : {document.metadata.ticker}")
    print("\n" + "=" * 80)
    print("PIPELINE VERIFIED SUCCESSFULLY")
    print("=" * 80)

    print(f"Ticker               : {document.metadata.ticker}")
    print(f"Company              : {document.metadata.company_name}")
    print(f"Fiscal Year          : {document.metadata.fiscal_year}")
    print(f"Filing Type          : {document.metadata.filing_type}")

    print()

    print(f"Sections             : {len(document.sections)}")
    print(f"Narrative Blocks     : {len(document.narrative_blocks)}")
    print(f"Tables               : {len(document.tables)}")
    print(f"Financial Statements : {len(document.financial_statements)}")

    print("\nFIRST SECTION")
    print(document.sections[0])

    print("\nFIRST NARRATIVE BLOCK")
    print(document.narrative_blocks[0])

    print("\nFIRST TABLE")
    print(document.tables[0])

    print("\nFIRST FINANCIAL METRIC")
    print(document.financial_statements[0].metrics[0])

    print()

    for statement in document.financial_statements:
        print(
            f"{statement.statement_type.value:<22} "
            f"{len(statement.metrics)} metrics"
        )

    print()

    print(f"Words                   : {document.statistics.total_words}")
    print(f"Tokens                  : {document.statistics.total_tokens}")

    print("\n✅ INGESTION LAYER VERIFIED SUCCESSFULLY")

    print_header("PIPELINE VERIFIED SUCCESSFULLY")


if __name__ == "__main__":

    main()