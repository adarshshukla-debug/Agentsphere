from .chunking import DocumentChunkData
from .embeddings import (
    EmbeddingError,
    count_embedding_tokens,
    get_embedding_model,
)


def split_chunks_for_embedding(chunks):
    """
    Split oversized chunks until each piece fits the embedding model.

    Page numbers are preserved. Chunk indices are reassigned
    sequentially for the final output.

    This function does not truncate text.
    """

    model = get_embedding_model()
    token_limit = model.max_seq_length

    if not isinstance(token_limit, int) or token_limit < 1:
        raise EmbeddingError(
            "The embedding model has an invalid token limit."
        )

    final_chunks = []

    for chunk in chunks:
        # A stack allows us to split long pieces repeatedly.
        pending = [chunk.text]

        while pending:
            text = pending.pop()

            if not text.strip():
                continue

            token_count = count_embedding_tokens(text)

            if token_count <= token_limit:
                final_chunks.append(
                    DocumentChunkData(
                        chunk_index=len(final_chunks),
                        page_number=chunk.page_number,
                        text=text,
                    )
                )

                continue

            # Try to split near the middle at a space. If no suitable
            # space exists, split at the midpoint.
            midpoint = len(text) // 2

            split_at = text.rfind(
                " ",
                max(1, len(text) // 4),
                max(2, (len(text) * 3) // 4),
            )

            if split_at <= 0:
                split_at = midpoint

            left = text[:split_at]
            right = text[split_at:]

            # Avoid an endless loop if the text cannot be split into
            # two usable pieces.
            if not left.strip() or not right.strip():
                raise EmbeddingError(
                    "An oversized chunk could not be split safely."
                )

            # The stack is last-in-first-out. Push right first so that
            # the left piece is processed first and document order is
            # preserved.
            pending.append(right)
            pending.append(left)

    return final_chunks