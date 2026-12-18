from documents.models import Document
from documents.services.answering import (
    GroundedAnswerError,
    generate_grounded_answer,
)
from documents.services.retrieval import (
    DocumentSelectionError,
    RetrievalError,
    search_document_chunks,
)
from .contextualize import make_standalone_question
from .llm import LLMServiceError, generate_assistant_reply


def build_reply(*, conversation, user, question, history,selected_document_ids=None):
    """
    Generate either a normal chat reply or a document-grounded reply.

    Returns:
        {
            "content": str,
            "answer_status": str,
            "source_chunk_ids": list[int],
        }

    Raises:
        LLMServiceError for expected generation or retrieval failures.
    """

    # Inspect all associations, including invalid cross-owner links.
    # Do not silently fall back to normal chat when documents were
    # selected but are no longer available.
    if selected_document_ids is None:
        selected_ids = list(
            conversation.documents.values_list("id", flat=True)
        )
    else:
        selected_ids = list(selected_document_ids)

    if not selected_ids:
        content = generate_assistant_reply(history)

        return {
            "content": content,
            "answer_status": "",
            "source_chunk_ids": [],
        }

    try:
        retrieval_question = make_standalone_question(
            question=question,
            history=history,
        )

        chunks = search_document_chunks(
            user=user,
            question=retrieval_question,
            document_ids=selected_ids,
            top_k=4,
        )

        result = generate_grounded_answer(
            question=retrieval_question,
            chunks=chunks,
        )

    except (
        DocumentSelectionError,
        RetrievalError,
        GroundedAnswerError,
    ) as exc:
        raise LLMServiceError(
            "The selected documents could not be used."
        ) from exc

    source_chunk_ids = [
        source["chunk_id"]
        for source in result["sources"]
    ]

    return {
        "content": result["answer"],
        "answer_status": result["status"],
        "source_chunk_ids": source_chunk_ids,
    }