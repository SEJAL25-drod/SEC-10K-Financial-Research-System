"""
Global project configuration.

This module contains all configurable paths and constants used
throughout the Financial Research Agent.

Nothing outside this file should hardcode directory paths.
"""

from pathlib import Path


# ============================================================================
# Project Paths
# ============================================================================

# Root directory of the project
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Data directory
DATA_DIR = PROJECT_ROOT / "data"

# Raw SEC extraction output
RAW_DATA_DIR = DATA_DIR / "raw"

# Processed unified documents
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Chunk storage
CHUNK_DIR = DATA_DIR / "chunks"

# Embeddings
EMBEDDING_DIR = DATA_DIR / "embeddings"

# Retrieval indexes
INDEX_DIR = DATA_DIR / "indexes"

# Logs
LOG_DIR = PROJECT_ROOT / "logs"

# Evaluation
EVALUATION_DIR = PROJECT_ROOT / "evaluation"

# Documentation
DOCS_DIR = PROJECT_ROOT / "docs"


# ============================================================================
# Models
# ============================================================================

EMBEDDING_MODEL = "BAAI/bge-m3"

RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

QUERY_MODEL = "Qwen/Qwen3-8B-Instruct"

ANSWER_MODEL = "Qwen/Qwen3-32B-Instruct"


# ============================================================================
# Retrieval
# ============================================================================

DENSE_TOP_K = 50

BM25_TOP_K = 50

RERANK_TOP_K = 15

FINAL_CONTEXT_SIZE = 10


# ============================================================================
# Chunking
# ============================================================================

TARGET_CHUNK_SIZE = 450

CHUNK_OVERLAP = 75


# ============================================================================
# Supported SEC Filing
# ============================================================================

SUPPORTED_FILING = "10-K"


# ============================================================================
# Logging
# ============================================================================

LOG_LEVEL = "INFO"


# ============================================================================
# Create Required Directories
# ============================================================================

for directory in [
    DATA_DIR,
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    CHUNK_DIR,
    EMBEDDING_DIR,
    INDEX_DIR,
    LOG_DIR,
    EVALUATION_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)