import re
from dataclasses import dataclass

from django.conf import settings
from django.core.exceptions import ImproperlyConfigured

from .extraction import ExtractionResult


@dataclass(frozen=True)
class DocumentChunkData:
    """
    A chunk ready for embedding and storage.

    chunk_index is unique within this extraction result.
    page_number is a one-based PDF page number, or None for
    TXT and Markdown documents.
    """

    chunk_index: int
    page_number: int | None
    text: str


def _split_long_text(text, chunk_size, overlap):
    """
    Split a single oversized paragraph into fixed-length,
    overlapping character windows.
    """

    parts = []
    start = 0

    while start < len(text):
        end = min(start + chunk_size, len(text))
        part = text[start:end].strip()

        if part:
            parts.append(part)

        if end == len(text):
            break

        start = end - overlap

    return parts


def _split_page_into_chunks(text, chunk_size, overlap):
    """
    Split one page by paragraph boundaries where possible.

    Oversized paragraphs fall back to overlapping character windows.
    """

    # Blank lines may use Windows CRLF or Unix LF line endings.
    paragraphs = [
        paragraph.strip()
        for paragraph in re.split(r"\r?\n\s*\r?\n", text)
        if paragraph.strip()
    ]

    page_chunks = []
    current = ""

    for paragraph in paragraphs:
        if len(paragraph) > chunk_size:
            # Finish the current group before splitting a long paragraph.
            if current:
                page_chunks.append(current)
                current = ""

            page_chunks.extend(
                _split_long_text(
                    paragraph,
                    chunk_size,
                    overlap,
                )
            )

            continue

        if not current:
            current = paragraph
            continue

        candidate = f"{current}\n\n{paragraph}"

        if len(candidate) <= chunk_size:
            current = candidate
        else:
            page_chunks.append(current)
            current = paragraph

    if current:
        page_chunks.append(current)

    return page_chunks


def chunk_extraction_result(
    extraction_result: ExtractionResult,
) -> list[DocumentChunkData]:
    """
    Split extracted pages into paragraph-aware chunks.

    Chunks are returned in document order.
    """

    chunk_size = settings.DOCUMENT_CHUNK_SIZE
    overlap = settings.DOCUMENT_CHUNK_OVERLAP

    if chunk_size <= 0:
        raise ImproperlyConfigured(
            "DOCUMENT_CHUNK_SIZE must be greater than zero."
        )

    if overlap < 0:
        raise ImproperlyConfigured(
            "DOCUMENT_CHUNK_OVERLAP cannot be negative."
        )

    if overlap >= chunk_size:
        raise ImproperlyConfigured(
            "DOCUMENT_CHUNK_OVERLAP must be smaller than "
            "DOCUMENT_CHUNK_SIZE."
        )

    chunks = []

    for page in extraction_result.pages:
        page_chunks = _split_page_into_chunks(
            text=page.text,
            chunk_size=chunk_size,
            overlap=overlap,
        )

        for chunk_text in page_chunks:
            chunks.append(
                DocumentChunkData(
                    chunk_index=len(chunks),
                    page_number=page.page_number,
                    text=chunk_text,
                )
            )

    return chunks