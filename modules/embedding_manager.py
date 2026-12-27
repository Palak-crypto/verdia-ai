"""Local Sentence Transformer embeddings exposed through LangChain's interface."""
from langchain_core.embeddings import Embeddings

import config


class EmbeddingError(Exception):
    pass


class LocalEmbeddings(Embeddings):
    def __init__(self, model_dir=config.EMBEDDING_MODEL_DIR):
        if not (model_dir / "modules.json").exists():
            raise EmbeddingError(
                f"The embedding model is not downloaded yet (expected in {model_dir}). "
                "While online, run once:  python download_models.py"
            )
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(str(model_dir), local_files_only=True)
        except Exception as exc:
            raise EmbeddingError(f"The embedding model could not be loaded: {exc}") from exc

    def embed_documents(self, texts: list) -> list:
        try:
            return self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                     show_progress_bar=False).tolist()
        except MemoryError:
            raise
        except Exception as exc:
            raise EmbeddingError(f"Embedding generation failed: {exc}") from exc

    def embed_query(self, text: str) -> list:
        return self.embed_documents([text])[0]
