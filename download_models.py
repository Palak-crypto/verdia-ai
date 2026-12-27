"""One-time download of the embedding model (needs internet). Nothing of yours is sent."""
import os

os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ.pop("HF_HUB_OFFLINE", None)

from pathlib import Path
from sentence_transformers import SentenceTransformer

NAME = "sentence-transformers/all-MiniLM-L6-v2"
TARGET = Path(__file__).resolve().parent / "models" / "all-MiniLM-L6-v2"

if __name__ == "__main__":
    SentenceTransformer(NAME).save(str(TARGET))
    print(f"Saved to {TARGET}. The app can now run offline.")
