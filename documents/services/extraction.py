from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader
from pypdf.errors import PyPdfError


@dataclass(frozen=True)
class ExtractedPage:
    """
    Text extracted from one source page.

    For non-PDF files, page_number is None.
    """

    page_number: int | None
    text: str


@dataclass(frozen=True)
class ExtractionResult:
    """
    Extracted text plus warnings useful for the ingestion workflow.
    """

    pages: list[ExtractedPage]
    warnings: list[str]


class DocumentExtractionError(Exception):
    """
    A document cannot be extracted using the supported methods.
    """


def extract_document(document):
    """
    Extract text from an uploaded Document.

    The document file is read through Django's storage system.

    Supported formats:
        - .txt
        - .md
        - .pdf

    Returns:
        ExtractionResult containing extracted pages and warnings.

    Raises:
        DocumentExtractionError for expected extraction failures.
    """

    original_ext = Path((document.original_filename or "").strip()).suffix.lower()
    stored_ext = Path((getattr(document.file, "name", "") or "").strip()).suffix.lower()
    extension = original_ext or stored_ext
    
    if extension not in {".txt", ".md", ".pdf"}:
        raise DocumentExtractionError(
            "This document format is not supported."
        )

    try:
        with document.file.open("rb") as source_file:
            if extension in {".txt", ".md"}:
                result = _extract_text_file(source_file)
            else:
                result = _extract_pdf(source_file)

    except DocumentExtractionError:
        raise

    except OSError as exc:
        raise DocumentExtractionError(
            "The document file could not be read."
        ) from exc

    if not result.pages:
        raise DocumentExtractionError(
            "No readable text was found in the document."
        )

    return result


def _extract_text_file(source_file):
    """
    Decode a TXT or Markdown file as UTF-8.
    """

    try:
        text = source_file.read().decode("utf-8-sig")

    except UnicodeDecodeError as exc:
        raise DocumentExtractionError(
            "The text file must be encoded as UTF-8."
        ) from exc

    text = text.strip()

    if not text:
        raise DocumentExtractionError(
            "The text file contains no readable text."
        )

    return ExtractionResult(
        pages=[
            ExtractedPage(
                page_number=None,
                text=text,
            )
        ],
        warnings=[],
    )


def _extract_pdf(source_file):
    """
    Extract text from each PDF page.

    Empty pages are skipped, and their page numbers are reported
    in a warning.
    """

    try:
        reader = PdfReader(source_file)

        if reader.is_encrypted:
            raise DocumentExtractionError(
                "Encrypted PDFs are not supported."
            )

        pages = []
        empty_pages = []

        for page_number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()

            if not text:
                empty_pages.append(page_number)
                continue

            pages.append(
                ExtractedPage(
                    page_number=page_number,
                    text=text,
                )
            )

    except DocumentExtractionError:
        raise

    except (PyPdfError, ValueError) as exc:
        raise DocumentExtractionError(
            "The PDF could not be read. It may be corrupt or unsupported."
        ) from exc

    if not pages:
        raise DocumentExtractionError(
            "No extractable text was found in the PDF. "
            "It may be scanned or image-based."
        )

    warnings = []

    if empty_pages:
        warnings.append(
            "No text was extracted from PDF page(s): "
            + ", ".join(str(number) for number in empty_pages)
            + "."
        )

    return ExtractionResult(
        pages=pages,
        warnings=warnings,
    )