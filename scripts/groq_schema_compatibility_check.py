
import copy
import json

from groq import Groq

from config.companies import GROQ_API_KEY, GROQ_MODEL
from generation.answer_generator import AnswerGenerator


if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing.")

client = Groq(api_key=GROQ_API_KEY)


def make_strict_compatible(schema):
    """
    Create a provider-only copy.

    Keep the original application schema unchanged.
    Remove constraints that may not be supported by
    Groq's strict JSON Schema subset.
    """
    schema = copy.deepcopy(schema)

    unsupported_constraints = {
        "minLength",
        "maxLength",
        "minItems",
        "maxItems",
    }

    def clean(node):
        if isinstance(node, dict):
            for key in list(node):
                if key in unsupported_constraints:
                    del node[key]
                else:
                    clean(node[key])

        elif isinstance(node, list):
            for item in node:
                clean(item)

    clean(schema)
    return schema


def run_schema_check(name, schema, prompt, expected_fields):
    print("\n" + "=" * 65)
    print(f"TESTING: {name}")
    print("=" * 65)

    provider_schema = make_strict_compatible(schema)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a financial research analyst. "
                        "Return only a response matching the supplied "
                        "JSON schema. Use only the information in "
                        "the user's prompt."
                    ),
                },
                {
                    "role": "user",
                    "content": prompt,
                },
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": name.lower().replace(" ", "_"),
                    "strict": True,
                    "schema": provider_schema,
                },
            },
            temperature=0,
            max_completion_tokens=1500,
        )

        content = response.choices[0].message.content

        if not content:
            raise ValueError("Groq returned empty content.")

        result = json.loads(content)

        missing = [
            field for field in expected_fields
            if field not in result
        ]

        if missing:
            raise ValueError(
                f"Missing expected fields: {missing}"
            )

        print("STATUS: PASSED")
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return True

    except Exception as exc:
        print("STATUS: FAILED")
        print(f"ERROR TYPE: {type(exc).__name__}")
        print(f"ERROR: {exc}")
        return False


# --------------------------------------------------
# TEST 1: Actual normal answer schema
# --------------------------------------------------

normal_schema = AnswerGenerator._response_schema()

normal_prompt = """
Compare Microsoft and Alphabet revenue drivers in fiscal year 2023.

Return:
- answer_text: a concise comparison.
- grounding_status: a valid value from the schema.
- insufficient_evidence: a boolean.
- claims: at least one claim with text and evidence_chunk_ids.

This is only a schema compatibility test.
Use "TEST_EVIDENCE_001" as the evidence ID.
Do not invent financial figures.
"""

normal_passed = run_schema_check(
    name="Normal Answer Schema",
    schema=normal_schema,
    prompt=normal_prompt,
    expected_fields=[
        "answer_text",
        "grounding_status",
        "insufficient_evidence",
        "claims",
    ],
)


# --------------------------------------------------
# TEST 2: Actual company batch schema
# --------------------------------------------------

batch_tickers = ["MSFT", "GOOGL"]

batch_schema = AnswerGenerator._company_batch_schema(
    batch_tickers
)

batch_prompt = """
Prepare a compact research summary for these two companies:
MSFT and GOOGL.

Return exactly one company summary for each ticker.

Each summary must contain:
- ticker
- evidence_status
- summary
- findings
- evidence_chunk_ids

Use "TEST_EVIDENCE_001" as a placeholder evidence ID.
Do not invent financial figures.
This is only a schema compatibility test.
"""

batch_passed = run_schema_check(
    name="Company Batch Schema",
    schema=batch_schema,
    prompt=batch_prompt,
    expected_fields=["company_summaries"],
)


# --------------------------------------------------
# FINAL RESULT
# --------------------------------------------------

print("\n" + "=" * 65)
print("FINAL TEST RESULTS")
print("=" * 65)

print(f"Normal answer schema : {'PASS' if normal_passed else 'FAIL'}")
print(f"Company batch schema : {'PASS' if batch_passed else 'FAIL'}")

if normal_passed and batch_passed:
    print("\nBoth actual schemas passed the Groq strict-mode test.")
else:
    print("\nAt least one schema needs further investigation.")
