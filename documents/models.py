from pathlib import Path
from uuid import uuid4
from pgvector.django import VectorField
from django.conf import settings
from django.db import models


def document_upload_path(instance, filename):
    """
    Create a storage path that does not depend on the original filename.
    """

    extension = Path(filename).suffix.lower()

    return (
        f"documents/user_{instance.user_id}/"
        f"{uuid4().hex}{extension}"
    )


class Document(models.Model):
    class Status(models.TextChoices):
        UPLOADED = "uploaded", "Uploaded"
        PROCESSING = "processing", "Processing"
        READY = "ready", "Ready"
        FAILED = "failed", "Failed"

    user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.CASCADE,
        related_name="documents",
    )

    file = models.FileField(
        upload_to=document_upload_path,
        max_length=500,
    )

    original_filename = models.CharField(
        max_length=255,
    )

    status = models.CharField(
        max_length=20,
        choices=Status.choices,
        default=Status.UPLOADED,
    )

    error_message = models.TextField(
        blank=True,
        default="",
    )

    created_at = models.DateTimeField(
        auto_now_add=True,
    )

    updated_at = models.DateTimeField(
        auto_now=True,
    )

    class Meta:
        ordering = ["-created_at", "-id"]

    def __str__(self):
        return f"{self.original_filename} (User ID: {self.user_id})"

class DocumentChunk(models.Model):
    """
    A text chunk and its embedding for one uploaded document.
    """

    document = models.ForeignKey(
        Document,
        on_delete=models.CASCADE,
        related_name="chunks",
    )

    chunk_index = models.PositiveIntegerField()

    page_number = models.PositiveIntegerField(
        null=True,
        blank=True,
    )

    text = models.TextField()

    embedding = VectorField(
        dimensions=384,
    )

    embedding_model = models.CharField(
        max_length=255,
    )

    created_at = models.DateTimeField(
        auto_now_add=True,
    )

    class Meta:
        ordering = ["chunk_index"]

        constraints = [
            models.UniqueConstraint(
                fields=["document", "chunk_index"],
                name="unique_document_chunk_index",
            ),
        ]

    def __str__(self):
        return (
            f"Document {self.document_id}, "
            f"chunk {self.chunk_index}"
        )