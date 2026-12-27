"""Pick the context chunks for a question."""
import re

import config

# Requests about a whole document rather than one passage.
OVERVIEW = re.compile(
    r"\b(summari[sz]e|summary|overview|what (is|are) (this|these|the) (document|pdf|file)s? about"
    r"|(key )?take-?aways|main (concepts|ideas|points)|important definitions|mcqs?|multiple[- ]choice)\b",
    re.I)


def retrieve(store, question: str, top_k: int = config.TOP_K,
             min_similarity: float = config.MIN_SIMILARITY, doc_ids: list = None) -> list:
    """Return the relevant chunks, or an empty list if nothing is relevant enough.

    Whole-document requests ("summarise ...") match no particular passage, so they use
    the opening chunks of the named documents (or of all documents) instead."""
    if OVERVIEW.search(question):
        documents = [d for d in store.documents().values() if not doc_ids or d["id"] in doc_ids]
        named = [d for d in documents if d["name"].lower().rsplit(".", 1)[0] in question.lower()]
        targets = (named or documents)[:8]
        if targets:
            per_document = max(1, 8 // len(targets))
            return [c for d in targets for c in store.first_chunks(d["id"], per_document)]
    return [doc for doc, score in store.search(question, top_k, doc_ids) if score >= min_similarity]
