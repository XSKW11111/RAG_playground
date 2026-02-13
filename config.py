"""
Centralized configuration for the RAG Playground application.

This module loads configuration from environment variables and provides
default values for all settings.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Base paths
BASE_DIR = Path(__file__).parent
DOCS_DIR = BASE_DIR / "docs"
EMBEDDINGS_DIR = BASE_DIR / "embeddings"
INDEX_PATH = BASE_DIR / "index.faiss"

# OpenAI Configuration
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "text-embedding-3-small")
EMBEDDING_DIMENSIONS = int(os.getenv("EMBEDDING_DIMENSIONS", "768"))
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))

# Effect House crawling configuration
EFFECTHOUSE_SITEMAP_URL = os.getenv(
    "EFFECTHOUSE_SITEMAP_URL",
    "https://effecthouse.tiktok.com/learn/sitemap.xml",
)
FETCH_REQUEST_DELAY = float(os.getenv("FETCH_REQUEST_DELAY", "0.5"))
FETCH_TIMEOUT = int(os.getenv("FETCH_TIMEOUT", "30"))
FETCH_MAX_RETRIES = int(os.getenv("FETCH_MAX_RETRIES", "3"))

# RAG dataset persistence
RAG_DATASET_NAME = os.getenv("RAG_DATASET_NAME", "effecthouse_learn")
RAG_METADATA_PATH = BASE_DIR / os.getenv("RAG_METADATA_FILE", "index_metadata.json")

# Flask Configuration
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "False").lower() == "true"
FLASK_HOST = os.getenv("FLASK_HOST", "127.0.0.1")
FLASK_PORT = int(os.getenv("FLASK_PORT", "5000"))

# FAISS Configuration
FAISS_INDEX_TYPE = os.getenv("FAISS_INDEX_TYPE", "IndexHNSWFlat")
FAISS_HNSW_M = int(os.getenv("FAISS_HNSW_M", "32"))

# Query Configuration
DEFAULT_TOP_K = int(os.getenv("DEFAULT_TOP_K", "5"))
MAX_TOP_K = int(os.getenv("MAX_TOP_K", "20"))
MAX_QUERY_LENGTH = int(os.getenv("MAX_QUERY_LENGTH", "2000"))

# Logging Configuration
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE = os.getenv("LOG_FILE", None)


def validate_config():
    """
    Validate that required configuration values are set.

    Raises:
        ValueError: If required configuration is missing or invalid
    """
    if not OPENAI_API_KEY:
        raise ValueError("OPENAI_API_KEY must be set in environment variables")

    if EMBEDDING_DIMENSIONS not in [512, 768, 1024, 1536, 3072]:
        raise ValueError(f"Invalid EMBEDDING_DIMENSIONS: {EMBEDDING_DIMENSIONS}")

    if CHUNK_SIZE < 1:
        raise ValueError(f"CHUNK_SIZE must be positive: {CHUNK_SIZE}")

    if CHUNK_OVERLAP < 0 or CHUNK_OVERLAP >= CHUNK_SIZE:
        raise ValueError(
            f"CHUNK_OVERLAP must be >= 0 and < CHUNK_SIZE (got {CHUNK_OVERLAP})"
        )

    if FLASK_PORT < 1 or FLASK_PORT > 65535:
        raise ValueError(f"Invalid FLASK_PORT: {FLASK_PORT}")

    if FETCH_REQUEST_DELAY < 0:
        raise ValueError(
            f"FETCH_REQUEST_DELAY must be non-negative: {FETCH_REQUEST_DELAY}"
        )

    if FETCH_TIMEOUT < 1:
        raise ValueError(f"FETCH_TIMEOUT must be positive: {FETCH_TIMEOUT}")

    if FETCH_MAX_RETRIES < 0:
        raise ValueError(f"FETCH_MAX_RETRIES must be non-negative: {FETCH_MAX_RETRIES}")


def get_config_summary():
    """
    Get a dictionary with all current configuration values (excluding sensitive data).

    Returns:
        dict: Configuration summary
    """
    return {
        "openai_model": OPENAI_MODEL,
        "embedding_dimensions": EMBEDDING_DIMENSIONS,
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP,
        "effecthouse_sitemap_url": EFFECTHOUSE_SITEMAP_URL,
        "fetch_request_delay": FETCH_REQUEST_DELAY,
        "fetch_timeout": FETCH_TIMEOUT,
        "fetch_max_retries": FETCH_MAX_RETRIES,
        "rag_dataset_name": RAG_DATASET_NAME,
        "rag_metadata_path": str(RAG_METADATA_PATH),
        "flask_host": FLASK_HOST,
        "flask_port": FLASK_PORT,
        "flask_debug": FLASK_DEBUG,
        "default_top_k": DEFAULT_TOP_K,
        "max_top_k": MAX_TOP_K,
        "max_query_length": MAX_QUERY_LENGTH,
        "log_level": LOG_LEVEL,
        "index_path": str(INDEX_PATH),
    }


if __name__ == "__main__":
    # When run directly, validate config and print summary
    try:
        validate_config()
        print("Configuration validation successful!")
        print("\nConfiguration Summary:")
        for key, value in get_config_summary().items():
            print(f"  {key}: {value}")
    except ValueError as e:
        print(f"Configuration error: {e}")
        exit(1)
