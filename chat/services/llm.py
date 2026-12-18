import logging

import groq
from django.conf import settings
from groq import Groq


logger = logging.getLogger(__name__)


class LLMServiceError(Exception):
    """
    Raised when the configured LLM cannot generate a usable response.
    """


def generate_assistant_reply(history):
    """
    Generate one assistant reply using Groq.

    Args:
        history: A list of dictionaries with this structure:

            [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi!"},
                {"role": "user", "content": "What is RAG?"},
            ]

    Returns:
        The assistant's reply as a string.

    Raises:
        LLMServiceError: If configuration is missing, the provider
        fails, or the provider returns an empty response.
    """

    if not settings.GROQ_API_KEY:
        raise LLMServiceError(
            "The language model service is not configured."
        )

    system_message = {
        "role": "system",
        "content": (
            "You are AgentSphere, a helpful AI assistant. "
            "Answer clearly and honestly. "
            "If you are uncertain, say so."
        ),
    }

    messages = [system_message, *history]

    try:
        client = Groq(
            api_key=settings.GROQ_API_KEY,
            timeout=20.0,
            max_retries=0,
        )

        completion = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            temperature=0.3,
            max_completion_tokens=512,
        )

    except groq.APIError as exc:
        # Avoid logging the API key, conversation content, or provider
        # response body. Keep the error category for troubleshooting.
        logger.warning(
            "Groq request failed: %s",
            type(exc).__name__,
        )

        raise LLMServiceError(
            "The language model service is temporarily unavailable."
        ) from exc

    if not completion.choices:
        raise LLMServiceError(
            "The language model returned an empty response."
        )

    content = completion.choices[0].message.content

    if not isinstance(content, str) or not content.strip():
        raise LLMServiceError(
            "The language model returned an empty response."
        )

    return content.strip()