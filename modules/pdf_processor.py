"""Page-by-page PDF text extraction with clear errors for bad input."""
import io
from dataclasses import dataclass

from pypdf import PdfReader

import config


class PDFError(Exception):
    """A problem with a PDF that can be shown to the user as is."""


@dataclass
class ExtractedPDF:
    pages: list            # one string per page, index 0 = page 1
    empty_pages: list      # 1-based numbers of pages without text

    @property
    def page_count(self) -> int:
        return len(self.pages)


def extract_pdf(data: bytes, name: str) -> ExtractedPDF:
    if not name.lower().endswith(".pdf"):
        raise PDFError("Unsupported file format. Only PDF files are accepted.")
    if not data:
        raise PDFError("The file is empty (0 bytes).")
    if b"%PDF-" not in data[:1024]:
        raise PDFError("This is not a valid PDF file (it may be renamed or corrupted).")
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted and not reader.decrypt(""):
            raise PDFError("This PDF is password-protected. Remove the password and upload it again.")
        total = len(reader.pages)
        if total == 0:
            raise PDFError("This PDF has no pages.")
        if total > config.MAX_PAGES:
            raise PDFError(f"This PDF has {total} pages; the limit is {config.MAX_PAGES}.")
        pages, failed = [], 0
        for page in reader.pages:
            try:
                text = page.extract_text() or ""
            except MemoryError:
                raise
            except Exception:  # one damaged page should not lose the whole file
                text, failed = "", failed + 1
            # Lone surrogates from broken font maps cannot be saved or embedded.
            text = text.encode("utf-8", "ignore").decode("utf-8").replace("\x00", "")
            pages.append(text.strip())
    except (PDFError, MemoryError):
        raise
    except Exception as exc:
        raise PDFError(f"The PDF appears to be corrupted and could not be read ({type(exc).__name__}).") from exc

    if failed == total:
        raise PDFError("The PDF appears to be corrupted: no page could be read.")
    empty = [i for i, t in enumerate(pages, 1) if not t]
    if len(empty) == total:
        raise PDFError(
            "No selectable text found. This looks like a scanned or image-only PDF (or it is blank). "
            "Run OCR on it first (for example with OCRmyPDF), then upload the result."
        )
    return ExtractedPDF(pages=pages, empty_pages=empty)
