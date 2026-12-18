from functools import lru_cache
import numpy as np
from django.conf import settings
from sentence_transformers import SentenceTransformer


class EmbeddingError(Exception):
    """
    Raised when embeddings cannot be created or validated.
    """


@lru_cache(maxsize=1)
def get_embedding_model():
    """
    Load the configured model once per Python process.

    The first load may download the model if it is not cached.
    """

    return SentenceTransformer(settings.EMBEDDING_MODEL_NAME)

def count_embedding_tokens(text):
    """
    Count the tokens that the embedding model would receive,
    including special tokens.
    """

    model = get_embedding_model()

    token_ids = model.tokenizer(
        text,
        add_special_tokens=True,
        truncation=False,
    )["input_ids"]

    return len(token_ids)

def embed_texts(texts):
    """
    Convert a list of texts into normalized embedding vectors.

    Args:
        texts: A non-empty list of non-empty strings.

    Returns:
        A list of vectors. Each vector is a list of Python floats.

        Example shape for three texts:

            [3, 384]

    Raises:
        EmbeddingError if input or output validation fails.
    """

    if not isinstance(texts, list) or not texts:
        raise EmbeddingError(
            "Provide a non-empty list of texts."
        )

    for index, text in enumerate(texts):
        if not isinstance(text, str) or not text.strip():
            raise EmbeddingError(
                f"Text at index {index} must be a non-empty string."
            )

    model = get_embedding_model()

    # Count tokens without truncation so we can detect inputs that
    # the model would otherwise shorten.
    for index, text in enumerate(texts):
        token_ids = model.tokenizer(
            text,
            add_special_tokens=True,
            truncation=False,
        )["input_ids"]

        if len(token_ids) > model.max_seq_length:
            raise EmbeddingError(
                f"Text at index {index} exceeds the embedding "
                f"model's token limit: {len(token_ids)} tokens "
                f"> {model.max_seq_length}."
            )

    embeddings = model.encode(
        texts,
        batch_size=settings.EMBEDDING_BATCH_SIZE,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )

    embeddings = np.asarray(embeddings)

    expected_shape = (
        len(texts),
        settings.EMBEDDING_DIMENSION,
    )

    if embeddings.shape != expected_shape:
        raise EmbeddingError(
            f"Expected embedding shape {expected_shape}, "
            f"received {embeddings.shape}."
        )

    if not np.isfinite(embeddings).all():
        raise EmbeddingError(
            "Embedding output contains non-finite values."
        )

    return embeddings.tolist()