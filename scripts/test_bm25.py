from pathlib import Path
import json

from schemas.embedding_metadata_record import EmbeddingMetadataRecord
from retrieval.bm25_retriever import BM25Retriever


METADATA_PATH = Path("vector_index/embedding_metadata.json")


with METADATA_PATH.open("r", encoding="utf-8") as f:
    payload = json.load(f)

metadata = [
    EmbeddingMetadataRecord.model_validate(item)
    for item in payload
]

print(f"Loaded metadata records: {len(metadata):,}")

retriever = BM25Retriever(metadata)

results = retriever.search(
    "Microsoft total revenue 2023",
    top_k=20,
)

for rank, (record, score) in enumerate(results, start=1):
    print(
        f"{rank:2d}. "
        f"score={score:.4f} | "
        f"chunk={record.chunk_id} | "
        f"ticker={record.ticker} | "
        f"year={record.fiscal_year} | "
        f"type={record.chunk_type}"
    )
    print(f"    {record.content[:250]}")