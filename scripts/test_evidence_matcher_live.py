
import sys
from pathlib import Path

# Add project root before importing project modules
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from llm.groq_client import GroqStructuredLLMClient
from validation.evidence_matcher import FinancialEvidenceMatcher


client = GroqStructuredLLMClient(
    model="openai/gpt-oss-20b",
    max_completion_tokens=1024,
    request_token_budget=12000,
)

matcher = FinancialEvidenceMatcher(client=client)


class Metadata:
    ticker = "AAPL"
    fiscal_year = 2021


class Chunk:
    chunk_id = "NAR_AAPL_2021_00168"
    content = (
        "Total net sales increased 33% or $91.3 billion "
        "during 2021 compared to 2020."
    )
    metadata = Metadata()


class EvidenceItem:
    chunk_id = "NAR_AAPL_2021_00168"
    chunk = Chunk()


result = matcher.supported_amounts(
    claim_text=(
        "Apple's total net sales increased by "
        "$91.3 billion during fiscal year 2021."
    ),
    cited_items=[EvidenceItem()],
)

print("Verified supported amounts:", result)
