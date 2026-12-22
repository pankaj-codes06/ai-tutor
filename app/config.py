"""Central configuration loaded from environment variables."""

import os

OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "mxbai-embed-large")
CHAT_MODEL = os.getenv("CHAT_MODEL", "llama3.2:3b")
FAKE_MODELS = os.getenv("FAKE_MODELS", "0") == "1"  # offline dry-run for plumbing tests

TOP_K = int(os.getenv("TOP_K", "4"))
MIN_SIM = float(os.getenv("MIN_SIM", "0.56"))  # calibrated for mxbai-embed-large; re-run scripts/calibrate.py for other models
IMG_MIN_SIM = float(os.getenv("IMG_MIN_SIM", "0.65"))
HYBRID_ALPHA = float(os.getenv("HYBRID_ALPHA", "0.75"))  # 1.0 = pure vector, <1 blends BM25
MAX_PDF_MB = int(os.getenv("MAX_PDF_MB", "20"))
MAX_HISTORY_TURNS = int(os.getenv("MAX_HISTORY_TURNS", "2"))
DATA_DIR = os.getenv("DATA_DIR", "data")
IMAGES_JSON = os.getenv("IMAGES_JSON", "data/images.json")
IMAGES_DIR = os.getenv("IMAGES_DIR", "static/images")

# Chunking defaults (tune with scripts/eval.py on your golden set)
CHUNK_TARGET_WORDS = int(os.getenv("CHUNK_TARGET_WORDS", "140"))
CHUNK_OVERLAP_WORDS = int(os.getenv("CHUNK_OVERLAP_WORDS", "30"))

# Task prefixes for asymmetric embedding models (nomic-embed-text uses these).
# Override via env vars if switching to another embedding model.
EMBED_DOC_PREFIX = os.getenv("EMBED_DOC_PREFIX", "search_document: ")
EMBED_QUERY_PREFIX = os.getenv("EMBED_QUERY_PREFIX", "search_query: ")
