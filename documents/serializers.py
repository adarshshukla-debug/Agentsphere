from pathlib import Path

from rest_framework import serializers

from .models import Document


MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB

ALLOWED_EXTENSIONS = {
    ".pdf",
    ".txt",
    ".md",
}


class DocumentSerializer(serializers.ModelSerializer):
    # The file is accepted for upload but is not returned as a direct URL.
    file = serializers.FileField(write_only=True)

    class Meta:
        model = Document

        fields = [
            "id",
            "file",
            "original_filename",
            "status",
            "error_message",
            "created_at",
            "updated_at",
        ]

        read_only_fields = [
            "id",
            "original_filename",
            "status",
            "error_message",
            "created_at",
            "updated_at",
        ]

    def validate_file(self, uploaded_file):
        if uploaded_file.size == 0:
            raise serializers.ValidationError(
                "The uploaded file is empty."
            )

        if uploaded_file.size > MAX_UPLOAD_BYTES:
            raise serializers.ValidationError(
                "The file must be 10 MiB or smaller."
            )

        extension = Path(uploaded_file.name).suffix.lower()

        if extension not in ALLOWED_EXTENSIONS:
            raise serializers.ValidationError(
                "Only PDF, TXT, and Markdown files are supported."
            )

        if extension == ".pdf":
            # Basic signature check. Full parsing happens later.
            header = uploaded_file.read(5)
            uploaded_file.seek(0)

            if header != b"%PDF-":
                raise serializers.ValidationError(
                    "The file does not have a valid PDF header."
                )

        return uploaded_file

    def create(self, validated_data):
        uploaded_file = validated_data["file"]

        # Store only the final filename component.
        original_filename = Path(
            uploaded_file.name.replace("\\", "/")
        ).name[:255]

        return Document.objects.create(
            original_filename=original_filename,
            **validated_data,
        )

class DocumentSearchSerializer(serializers.Serializer):
    """
    Validates a search question and selected document IDs.
    """

    question = serializers.CharField(
        max_length=2000,
        allow_blank=False,
        trim_whitespace=True,
    )

    document_ids = serializers.ListField(
        child=serializers.IntegerField(min_value=1),
        allow_empty=False,
        max_length=20,
    )

    top_k = serializers.IntegerField(
        min_value=1,
        max_value=10,
        default=4,
    )

    def validate_document_ids(self, value):
        if len(value) != len(set(value)):
            raise serializers.ValidationError(
                "Document IDs must not contain duplicates."
            )

        return value