import logging

from django.conf import settings
from django.db import transaction

from documents.models import Document, DocumentChunk

from .chunking import chunk_extraction_result
from .embeddings import EmbeddingError, embed_texts
from .extraction import DocumentExtractionError, extract_document
from .token_chunking import split_chunks_for_embedding

logger = logging.getLogger(__name__)


class DocumentProcessingError(Exception):
    """
    A document could not be processed.
    """


class DocumentProcessingConflict(Exception):
    """
    The document cannot start processing in its current state.
    """


def process_document(*, document_id, user):
    """
    Extract, chunk, embed, and store one owned document.

    Returns:
        A dictionary containing document ID, chunk count, and warnings.

    Raises:
        Document.DoesNotExist:
            The document does not exist for this user.

        DocumentProcessingConflict:
            Processing is already running or the document is ready.

        DocumentProcessingError:
            Extraction, chunking, embedding, or storage failed.
    """

    # Claim the document in a short transaction.
    with transaction.atomic():
        document = (
            Document.objects.select_for_update()
            .get(
                id=document_id,
                user=user,
            )
        )

        if document.status == Document.Status.PROCESSING:
            raise DocumentProcessingConflict(
                "This document is already being processed."
            )

        if document.status == Document.Status.READY:
            raise DocumentProcessingConflict(
                "This document is already ready."
            )

        document.status = Document.Status.PROCESSING
        document.error_message = ""

        document.save(
            update_fields=[
                "status",
                "error_message",
                "updated_at",
            ]
        )

    try:
        # File and model work happens outside the database transaction.
        extraction_result = extract_document(document)

        chunks = chunk_extraction_result(extraction_result)

        if not chunks:
            raise DocumentProcessingError(
                "No usable text chunks were created."
            )

        # Ensure every chunk fits the embedding model's token limit.
        chunks = split_chunks_for_embedding(chunks)

        if not chunks:
            raise DocumentProcessingError(
                "No usable text chunks were created."
            )

        vectors = embed_texts(
            [chunk.text for chunk in chunks]
        )

        if len(vectors) != len(chunks):
            raise DocumentProcessingError(
                "The number of embeddings does not match "
                "the number of chunks."
            )

        # Save the complete chunk set and READY status together.
        with transaction.atomic():
            locked_document = (
                Document.objects.select_for_update()
                .get(
                    id=document_id,
                    user=user,
                )
            )

            if locked_document.status != Document.Status.PROCESSING:
                raise DocumentProcessingConflict(
                    "The document is no longer being processed."
                )

            # Remove any existing chunks from an earlier incomplete
            # attempt before saving the new complete set.
            locked_document.chunks.all().delete()

            chunk_objects = [
                DocumentChunk(
                    document=locked_document,
                    chunk_index=chunk.chunk_index,
                    page_number=chunk.page_number,
                    text=chunk.text,
                    embedding=vector,
                    embedding_model=settings.EMBEDDING_MODEL_NAME,
                )
                for chunk, vector in zip(chunks, vectors)
            ]

            DocumentChunk.objects.bulk_create(
                chunk_objects,
                batch_size=100,
            )

            locked_document.status = Document.Status.READY
            locked_document.error_message = ""

            locked_document.save(
                update_fields=[
                    "status",
                    "error_message",
                    "updated_at",
                ]
            )

        return {
            "document_id": document_id,
            "status": Document.Status.READY,
            "chunk_count": len(chunks),
            "warnings": extraction_result.warnings,
        }

    except DocumentProcessingConflict:
        # Do not overwrite a status changed by another operation.
        raise

    except Document.DoesNotExist as exc:
        # The document could have been deleted while file/model work
        # was running.
        raise DocumentProcessingError(
            "The document is no longer available."
        ) from exc

    except (
        DocumentExtractionError,
        EmbeddingError,
        DocumentProcessingError,
    ) as exc:
        _mark_document_failed(
            document_id=document_id,
            user=user,
            message=str(exc),
        )

        raise DocumentProcessingError(str(exc)) from exc

    except Exception as exc:
        # Log the class, not document text or exception contents.
        logger.error(
            "Document processing failed for document %s: %s",
            document_id,
            type(exc).__name__,
        )

        _mark_document_failed(
            document_id=document_id,
            user=user,
            message="An unexpected processing error occurred.",
        )

        raise DocumentProcessingError(
            "An unexpected processing error occurred."
        ) from exc


def _mark_document_failed(*, document_id, user, message):
    """
    Mark a document failed only while it is still processing.
    """

    with transaction.atomic():
        document = (
            Document.objects.select_for_update()
            .filter(
                id=document_id,
                user=user,
                status=Document.Status.PROCESSING,
            )
            .first()
        )

        if document is None:
            return

        document.status = Document.Status.FAILED
        document.error_message = message[:1000]

        document.save(
            update_fields=[
                "status",
                "error_message",
                "updated_at",
            ]
        )