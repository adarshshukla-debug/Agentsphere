from django.conf import settings
from django.core.exceptions import ImproperlyConfigured
from django.db.models import Q


def build_conversation_history(user_message):
    """
    Build a bounded, chronological history ending at user_message.

    The current message is always included. Older messages are included
    as a contiguous sequence until the message-count or character
    budget would be exceeded.

    Returns:
        A list suitable for a chat-completions API:

        [
            {"role": "user", "content": "..."},
            {"role": "assistant", "content": "..."},
            {"role": "user", "content": "..."},
        ]
    """

    max_messages = settings.CHAT_HISTORY_MAX_MESSAGES
    max_chars = settings.CHAT_HISTORY_MAX_CHARS

    if max_messages < 1:
        raise ImproperlyConfigured(
            "CHAT_HISTORY_MAX_MESSAGES must be at least 1."
        )

    if max_chars < 10000:
        raise ImproperlyConfigured(
            "CHAT_HISTORY_MAX_CHARS must be at least 10000 "
            "to accommodate a valid user message."
        )

    conversation = user_message.conversation

    # Fetch messages at or before the selected message.
    #
    # The timestamp is the primary ordering value; ID is a tie-breaker.
    recent_messages = (
        conversation.messages.filter(
            Q(created_at__lt=user_message.created_at)
            | Q(
                created_at=user_message.created_at,
                id__lte=user_message.id,
            )
        )
        .order_by("-created_at", "-id")[:max_messages]
    )

    selected = []
    total_chars = 0

    # Messages arrive newest first.
    for message in recent_messages:
        message_chars = len(message.content)

        if selected and total_chars + message_chars > max_chars:
            break

        selected.append(message)
        total_chars += message_chars

    # Return the selected messages oldest first.
    selected.reverse()

    return [
        {
            "role": message.role,
            "content": message.content,
        }
        for message in selected
    ]