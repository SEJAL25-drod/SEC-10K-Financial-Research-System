
import json
from groq import Groq

from config.companies import GROQ_API_KEY, GROQ_MODEL

if not GROQ_API_KEY:
    raise ValueError("GROQ_API_KEY is missing. Check your configuration.")

client = Groq(api_key=GROQ_API_KEY)

schema = {
    "type": "object",
    "properties": {
        "answer": {
            "type": "string"
        },
        "companies": {
            "type": "array",
            "items": {
                "type": "string"
            }
        }
    },
    "required": ["answer", "companies"],
    "additionalProperties": False
}

response = client.chat.completions.create(
    model=GROQ_MODEL,
    messages=[
        {
            "role": "system",
            "content": "Return a JSON answer matching the supplied schema."
        },
        {
            "role": "user",
            "content": "Compare Microsoft and Alphabet revenue drivers."
        }
    ],
    response_format={
        "type": "json_schema",
        "json_schema": {
            "name": "financial_answer",
            "strict": True,
            "schema": schema
        }
    },
    max_completion_tokens=500
)

content = response.choices[0].message.content

if not content:
    raise RuntimeError("Groq returned an empty response.")

result = json.loads(content)

print(json.dumps(result, indent=2))
