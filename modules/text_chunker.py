"""Split pages into overlapping chunks, keeping source and page metadata."""
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

import config


def chunk_pages(pages: list, doc_id: str, doc_name: str,
                chunk_size: int = config.CHUNK_SIZE, overlap: int = config.CHUNK_OVERLAP) -> list:
    """Chunk each page separately so that every chunk has exactly one page number."""
    if overlap >= chunk_size:
        raise ValueError("Chunk overlap must be smaller than the chunk size.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size, chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""], keep_separator="end",
    )
    chunks = []
    for page_number, text in enumerate(pages, 1):
        for piece in splitter.split_text(text):
            index = len(chunks)
            chunks.append(Document(
                page_content=piece,
                metadata={"doc_id": doc_id, "source": doc_name, "page": page_number,
                          "chunk_index": index, "chunk_id": f"{doc_id}-{index}"},
            ))
    return chunks
