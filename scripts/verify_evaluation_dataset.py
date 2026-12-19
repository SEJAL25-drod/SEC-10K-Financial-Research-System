"""Verify SEC 10-K evaluation dataset structure and evidence references."""

from __future__ import annotations

import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from evaluation.corpus import load_corpus_chunk_ids
from evaluation.ground_truth import load_evaluation_cases


def main() -> int:
    dataset_path = PROJECT_ROOT / "evaluation" / "datasets" / "sec_10k_questions.jsonl"
    corpus_env = os.getenv("EVALUATION_CORPUS_METADATA_JSONL")
    corpus_path = Path(corpus_env) if corpus_env else None
    try:
        cases = load_evaluation_cases(dataset_path)
        corpus_ids = load_corpus_chunk_ids(corpus_path)
        referenced = {
            chunk_id
            for case in cases
            for chunk_id in case.expected_evidence_ids
        }
        if referenced and corpus_ids is None:
            raise RuntimeError(
                "Expected evidence IDs exist, but EVALUATION_CORPUS_METADATA_JSONL "
                "was not configured."
            )
        missing = sorted(referenced.difference(corpus_ids or set()))
        if missing:
            raise RuntimeError(
                "Dataset references unknown corpus chunk IDs: " + ", ".join(missing)
            )
        real_cases = sum(case.dataset_kind == "real_sec_10k" for case in cases)
        synthetic_cases = sum(
            case.dataset_kind == "synthetic_fixture" for case in cases
        )
        print(f"Dataset records: {len(cases)}")
        print(f"Real SEC 10-K records: {real_cases}")
        print(f"Synthetic fixture records: {synthetic_cases}")
        if not cases:
            print(
                "NOTICE: Dataset is structurally valid but empty. Real SEC 10-K "
                "questions must be authored from the indexed corpus."
            )
    except Exception as exc:
        print(f"[FAIL] {type(exc).__name__}: {exc}")
        print("EVALUATION DATASET VERIFICATION FAILED")
        return 1
    print("EVALUATION DATASET VERIFICATION PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
