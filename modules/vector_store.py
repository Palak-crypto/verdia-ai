"""Persistent ChromaDB storage plus a small JSON manifest describing each document."""
import hashlib
import json
import os
import threading
from datetime import datetime

import chromadb
from chromadb.config import Settings
from langchain_chroma import Chroma
from langchain_core.documents import Document

import config
from modules.pdf_processor import extract_pdf
from modules.text_chunker import chunk_pages

COLLECTION = "privatedoc"
BATCH = 64


def document_id(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


class VectorStore:
    def __init__(self, embeddings):
        config.ensure_dirs()
        self.client = chromadb.PersistentClient(
            path=str(config.VECTOR_DB_DIR), settings=Settings(anonymized_telemetry=False))
        self.db = Chroma(client=self.client, collection_name=COLLECTION,
                         embedding_function=embeddings,
                         collection_metadata={"hnsw:space": "cosine"})
        self.lock = threading.RLock()

    # ---- manifest -------------------------------------------------------
    def documents(self) -> dict:
        try:
            return json.loads(config.MANIFEST_PATH.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            # Keep the damaged file for inspection; re-uploading rebuilds the entries.
            os.replace(config.MANIFEST_PATH, config.MANIFEST_PATH.with_suffix(".bad"))
            return {}

    def _save(self, manifest: dict) -> None:
        tmp = config.MANIFEST_PATH.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, config.MANIFEST_PATH)

    # ---- indexing -------------------------------------------------------
    def add_document(self, data: bytes, name: str, chunk_size: int = config.CHUNK_SIZE,
                     overlap: int = config.CHUNK_OVERLAP, progress=None, force: bool = False) -> tuple:
        """Index one PDF. Returns (info, was_new). Identical content is never embedded twice."""
        report = progress or (lambda fraction, message: None)
        with self.lock:
            doc_id = document_id(data)
            manifest = self.documents()
            old = manifest.get(doc_id)
            if old and not force and (old["chunk_size"], old["overlap"]) == (chunk_size, overlap):
                return old, False

            report(0.05, "Extracting text")
            pdf = extract_pdf(data, name)
            chunks = chunk_pages(pdf.pages, doc_id, name, chunk_size, overlap)
            self.db._collection.delete(where={"doc_id": doc_id})  # clears partial earlier runs
            try:
                for start in range(0, len(chunks), BATCH):
                    batch = chunks[start:start + BATCH]
                    self.db.add_documents(batch, ids=[c.metadata["chunk_id"] for c in batch])
                    done = min(start + BATCH, len(chunks))
                    report(0.1 + 0.85 * done / len(chunks), f"Embedding chunk {done} of {len(chunks)}")
                (config.PDF_DIR / f"{doc_id}.pdf").write_bytes(data)
                (config.TEXT_DIR / f"{doc_id}.json").write_text(
                    json.dumps(pdf.pages, ensure_ascii=False), encoding="utf-8")
            except BaseException:  # never leave a half-indexed document behind
                self.db._collection.delete(where={"doc_id": doc_id})
                manifest.pop(doc_id, None)
                self._save(manifest)
                raise
            info = {"id": doc_id, "name": name, "size": len(data), "pages": pdf.page_count,
                    "empty_pages": pdf.empty_pages, "chunks": len(chunks),
                    "chunk_size": chunk_size, "overlap": overlap,
                    "added": datetime.now().isoformat(timespec="seconds")}
            manifest[doc_id] = info
            self._save(manifest)
            report(1.0, "Indexed")
            return info, True

    # ---- reading and removal -------------------------------------------
    def pages(self, doc_id: str) -> list:
        try:
            return json.loads((config.TEXT_DIR / f"{doc_id}.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []

    def count(self) -> int:
        return self.db._collection.count()

    def search(self, query: str, k: int, doc_ids: list = None) -> list:
        """Return [(Document, cosine_similarity)], best first."""
        if not self.count():
            return []
        only = {"doc_id": {"$in": list(doc_ids)}} if doc_ids else None
        results = self.db.similarity_search_with_score(query, k=k, filter=only)
        return [(doc, 1.0 - distance) for doc, distance in results]

    def first_chunks(self, doc_id: str, limit: int) -> list:
        got = self.db._collection.get(
            where={"$and": [{"doc_id": doc_id}, {"chunk_index": {"$lt": limit}}]})
        docs = [Document(page_content=t, metadata=m)
                for t, m in zip(got["documents"], got["metadatas"])]
        return sorted(docs, key=lambda d: d.metadata["chunk_index"])

    def remove(self, doc_id: str) -> None:
        with self.lock:
            self.db._collection.delete(where={"doc_id": doc_id})
            (config.PDF_DIR / f"{doc_id}.pdf").unlink(missing_ok=True)
            (config.TEXT_DIR / f"{doc_id}.json").unlink(missing_ok=True)
            manifest = self.documents()
            manifest.pop(doc_id, None)
            self._save(manifest)

    def clear(self) -> None:
        with self.lock:
            for doc_id in list(self.documents()):
                self.remove(doc_id)
            leftover = self.db._collection.get(include=[])["ids"]
            if leftover:
                self.db._collection.delete(ids=leftover)
