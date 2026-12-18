import logging

import groq
from django.conf import settings
from groq import Groq


logger = logging.getLogger(__name__)


def make_standalone_question(*, question, history):
    """
    Rewrite a follow-up question into a standalone retrieval query.

    If rewriting fails, return the original question.
    """

    # No earlier messages: there is nothing to contextualize.
    # The history passed by generate_reply includes the current
    # question as its final message.
    previous_messages = history[:-1]

    if not previous_messages:
        return question

    if not settings.GROQ_API_KEY:
        return question

    system_prompt = (
        "Rewrite the user's latest question as a standalone question "
        "for document retrieval, using the conversation only to "
        "resolve references such as 'it', 'that', or 'they'. "
        "Do not answer the question. "
        "Do not add facts or assumptions. "
        "If it is already standalone, return it unchanged. "
        "Return only the rewritten question."
    )

    # Keep the rewrite prompt small. The full history has already
    # been bounded by our history service.
    recent_history = previous_messages[-6:]

    messages = [
        {
            "role": "system",
            "content": system_prompt,
        },
        *recent_history,
        {
            "role": "user",
            "content": f"Latest question: {question}",
        },
    ]

    try:
        client = Groq(
            api_key=settings.GROQ_API_KEY,
            timeout=10.0,
            max_retries=0,
        )

        completion = client.chat.completions.create(
            model=settings.GROQ_MODEL,
            messages=messages,
            temperature=0,
            max_completion_tokens=128,
        )

        rewritten = completion.choices[0].message.content

        if not isinstance(rewritten, str):
            return question

        rewritten = rewritten.strip()

        # Avoid passing empty or unusually long rewrites to retrieval.
        if not rewritten or len(rewritten) > 2000:
            return question

        return rewritten

    except (groq.APIError, IndexError, TypeError) as exc:
        logger.warning(
            "Question rewrite failed; using original question: %s",
            type(exc).__name__,
        )

        return question