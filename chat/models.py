from django.conf import settings
from django.db import models
from django.utils import timezone

class Conversation(models.Model):
    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="conversations",
    )

    documents = models.ManyToManyField(
        "documents.Document",
        related_name="selected_in_conversations",
        blank=True,
    )

    title = models.CharField(
        max_length=200,
        default="New conversation",
    )

    created_at = models.DateTimeField(
        auto_now_add=True,
    )

    updated_at = models.DateTimeField(
        auto_now=True,
    )

    class Meta:
        ordering = ["-updated_at", "-id"]

    def __str__(self):
        return f"{self.title} (User ID: {self.user_id})"

class Message(models.Model):
    """
    A message belongs to one conversation.
    """

    class Role(models.TextChoices):
        USER = "user", "User"
        ASSISTANT = "assistant", "Assistant"

    conversation = models.ForeignKey(
        Conversation,
        on_delete=models.CASCADE,
        related_name="messages",
    )

    answer_status = models.CharField(
        max_length=30,
        blank=True,
        default="",
    )

    role = models.CharField(
        max_length=20,
        choices=Role.choices,
    )

    content = models.TextField()

    created_at = models.DateTimeField(
        auto_now_add=True,
    )

    class Meta:
        ordering = ["created_at", "id"]

    def __str__(self):
        return f"{self.role} message in conversation {self.conversation_id}"

class GenerationRun(models.Model):
    """
    Tracks generation for one user message.

    A run can be retried after failure, but a completed run points
    to one saved assistant message.
    """
    class Mode(models.TextChoices):
        AUTO = "auto", "Automatic"
        RESEARCH = "research", "Research"
        TRAVEL = "travel", "Travel"

    mode = models.CharField(
        max_length=20,
        choices=Mode.choices,
        default=Mode.AUTO,)

    class Status(models.TextChoices):
        PROCESSING = "processing", "Processing"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"

    input_message = models.OneToOneField(
        Message,
        on_delete=models.CASCADE,
        related_name="generation_run",
    )

    assistant_message = models.OneToOneField(
        Message,
        on_delete=models.SET_NULL,
        related_name="generated_by_run",
        null=True,
        blank=True,
    )

    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.PROCESSING,
    )

    attempts = models.PositiveIntegerField(default=1)

    error_code = models.CharField(
        max_length=50,
        blank=True,
        default="",
    )
    request_options = models.JSONField(
        default=dict,
        blank=True,
    )
    created_at = models.DateTimeField(auto_now_add=True)

    updated_at = models.DateTimeField(auto_now=True)
    started_at = models.DateTimeField(default=timezone.now)

    finished_at = models.DateTimeField(
        null=True,
        blank=True,
    )

    duration_ms = models.PositiveIntegerField(
        null=True,
        blank=True,
    )

    def __str__(self):
        return (
            f"Run {self.id} for message {self.input_message_id} "
            f"({self.status})"
        )

class MessageCitation(models.Model):
    """
    Links an assistant message to a document chunk used as a source.
    """

    message = models.ForeignKey(
        Message,
        on_delete=models.CASCADE,
        related_name="citations",
    )

    chunk = models.ForeignKey(
        "documents.DocumentChunk",
        on_delete=models.CASCADE,
        related_name="message_citations",
    )

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["message", "chunk"],
                name="unique_message_chunk_citation",
            ),
        ]

    def __str__(self):
        return (
            f"Message {self.message_id} cites "
            f"chunk {self.chunk_id}"
        )

class MessageWebSource(models.Model):
    """
    A web source cited by an assistant message.
    """

    message = models.ForeignKey(
        Message,
        on_delete=models.CASCADE,
        related_name="web_sources",
    )

    title = models.CharField(max_length=500)

    url = models.URLField(max_length=2000)

    snippet = models.TextField(blank=True, default="")

    class Meta:
        constraints = [
            models.UniqueConstraint(
                fields=["message", "url"],
                name="unique_message_web_source_url",
            ),
        ]

    def __str__(self):
        return f"Message {self.message_id}: {self.title}"