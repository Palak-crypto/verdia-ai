"""Central configuration. Importing this module also locks down telemetry and network use,
so it must be imported before chromadb, langchain or sentence_transformers."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Privacy switches (set unconditionally so a user's global environment cannot re-enable them).
os.environ["ANONYMIZED_TELEMETRY"] = "False"      # ChromaDB
os.environ["LANGCHAIN_TRACING_V2"] = "false"      # LangChain / LangSmith
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"                # never contact Hugging Face at run time
os.environ["TRANSFORMERS_OFFLINE"] = "1"

DATA_DIR = Path(os.getenv("PRIVATEDOC_DATA_DIR", BASE_DIR / "data"))
PDF_DIR = DATA_DIR / "uploaded_pdfs"
TEXT_DIR = DATA_DIR / "extracted_text"
MANIFEST_PATH = DATA_DIR / "documents.json"
VECTOR_DB_DIR = Path(os.getenv("PRIVATEDOC_DB_DIR", BASE_DIR / "vector_db"))

EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_MODEL_DIR = BASE_DIR / "models" / "all-MiniLM-L6-v2"

OLLAMA_URL = os.getenv("PRIVATEDOC_OLLAMA_URL", "http://127.0.0.1:11434")
DEFAULT_LLM = os.getenv("PRIVATEDOC_LLM", "llama3.2")
LLM_CONTEXT_TOKENS = 4096

CHUNK_SIZE = 500          # characters
CHUNK_OVERLAP = 100
TOP_K = 5
MIN_SIMILARITY = 0.25     # cosine similarity; chunks below this are ignored
HISTORY_TURNS = 3         # previous Q/A pairs used to understand follow-ups

MAX_FILE_MB = 50          # keep in step with .streamlit/config.toml
MAX_PAGES = 2000

NOT_FOUND_MESSAGE = "I couldn't find this information in your uploaded documents."


def ensure_dirs() -> None:
    for path in (PDF_DIR, TEXT_DIR, VECTOR_DB_DIR):
        path.mkdir(parents=True, exist_ok=True)
