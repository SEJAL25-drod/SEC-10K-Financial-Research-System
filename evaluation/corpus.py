"""Optional corpus-reference validation for real evaluation datasets."""

from __future__ import annotations

import json
from pathlib import Path


def load_corpus_chunk_ids(path: Path | None) -> set[str] | None:
    """Load indexed chunk IDs from an optional JSONL metadata export.

    Each non-empty record must contain either ``chunk_id`` at its root or a
    nested ``chunk.chunk_id`` field. The evaluator never downloads filings.
    """
    if path is None:
        return None
    if not path.is_file():
        raise FileNotFoundError(f"Corpus metadata export not found: {path}")
    output: set[str] = set()
    for line_number, raw_line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        line = raw_line.strip()
        if not line:
            continue
        payload = json.loads(line)
        chunk_id = payload.get("chunk_id")
        if chunk_id is None and isinstance(payload.get("chunk"), dict):
            chunk_id = payload["chunk"].get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise ValueError(
                f"Corpus metadata record {line_number} has no valid chunk_id."
            )
        output.add(chunk_id.strip())
    return output
