from pathlib import Path

APP_TITLE = "Chroma Vector Store"
APP_SUBTITLE = "Store embeddings locally and search them with semantic similarity."

BASE_DIR = Path(__file__).resolve().parent
PERSIST_DIR = BASE_DIR / "chroma_db"
DEFAULT_COLLECTION_NAME = "vector_documents"
DEFAULT_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
DEFAULT_TOP_K = 5
