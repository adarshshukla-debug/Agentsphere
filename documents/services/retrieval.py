from django.conf import settings
from pgvector.django import CosineDistance

from documents.models import Document, DocumentChunk

from .embeddings import EmbeddingError, embed_texts


class DocumentSelectionError(Exception):
    """
    One or more selected documents cannot be searched.
    """


class RetrievalError(Exception):
    """
    The question could not be embedded or searched.
    """


def search_document_chunks(
    *,
    user,
    question,
    document_ids,
    top_k=4,
):
    """
    Search chunks from the user's selected ready documents.

    Args:
        user:
            The authenticated Django user.

        question:
            The question to embed and search.

        document_ids:
            A non-empty list of document IDs.

        top_k:
            Maximum number of chunks to return.

    Returns:
        A list of dictionaries containing source metadata,
        chunk text, and cosine distance.

    Raises:
        DocumentSelectionError:
            A selected document is unavailable, not owned by the user,
            or not ready.

        RetrievalError:
            The question could not be embedded.
    """

    # Confirm that every requested document belongs to the user
    # and has finished processing.
    ready_document_count = Document.objects.filter(
        id__in=document_ids,
        user=user,
        status=Document.Status.READY,
    ).count()

    if ready_document_count != len(document_ids):
        raise DocumentSelectionError(
            "One or more selected documents are unavailable "
            "or not ready."
        )

    try:
        question_vector = embed_texts([question])[0]

    except EmbeddingError as exc:
        raise RetrievalError(str(exc)) from exc

    # Filter by owner again in the chunk query. This keeps the
    # authorization condition close to the data access itself.
    chunks = (
        DocumentChunk.objects.filter(
            document_id__in=document_ids,
            document__user=user,
            document__status=Document.Status.READY,
            embedding_model=settings.EMBEDDING_MODEL_NAME,
        )
        .select_related("document")
        .annotate(
            cosine_distance=CosineDistance(
                "embedding",
                question_vector,
            )
        )
        .order_by("cosine_distance", "id")[:top_k]
    )

    return [
        {
            "chunk_id": chunk.id,
            "document_id": chunk.document_id,
            "filename": chunk.document.original_filename,
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "cosine_distance": float(chunk.cosine_distance),
        }
        for chunk in chunks
        if chunk.cosine_distance is not None
    ]