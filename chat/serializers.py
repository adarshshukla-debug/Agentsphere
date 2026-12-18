from rest_framework import serializers
from decimal import Decimal
from .models import Conversation, Message,GenerationRun,MessageCitation,MessageWebSource
from django.utils import timezone
from rest_framework import serializers

class ConversationSerializer(serializers.ModelSerializer):
    class Meta:
        model = Conversation

        fields = [
            "id",
            "user",
            "title",
            "created_at",
            "updated_at",
        ]

        read_only_fields = [
            "id",
            "user",
            "created_at",
            "updated_at",
        ]

class MessageCitationSerializer(serializers.ModelSerializer):
    chunk_id = serializers.IntegerField(read_only=True)

    document_id = serializers.IntegerField(
        source="chunk.document_id",
        read_only=True,
    )

    filename = serializers.CharField(
        source="chunk.document.original_filename",
        read_only=True,
    )

    page_number = serializers.IntegerField(
        source="chunk.page_number",
        read_only=True,
    )

    chunk_index = serializers.IntegerField(
        source="chunk.chunk_index",
        read_only=True,
    )

    excerpt = serializers.SerializerMethodField()

    class Meta:
        model = MessageCitation
        fields = (
            "chunk_id",
            "document_id",
            "filename",
            "page_number",
            "chunk_index",
            "excerpt",
        )

    def get_excerpt(self, obj):
        return obj.chunk.text[:300]

    
class MessageWebSourceSerializer(serializers.ModelSerializer):
    
    class Meta:
        model = MessageWebSource

        fields = [
            "title",
            "url",
            "snippet",
        ]

        read_only_fields = fields

class MessageSerializer(serializers.ModelSerializer):
    content = serializers.CharField(
        required=True,
        max_length=10000,
        allow_blank=False,
        trim_whitespace=True,
    )
    web_sources = MessageWebSourceSerializer(many=True,read_only=True)

    citations = MessageCitationSerializer(
        many=True,
        read_only=True,
    )

    class Meta:
        model = Message

        fields = (
            "id",
            "conversation",
            "role",
            "content",
            "answer_status",
            "web_sources",
            "citations",
            "created_at",
        )

        read_only_fields = (
            "id",
            "conversation",
            "role",
            "answer_status",
            "citations",
            "created_at",
            "web_sources",
        )

        
class GenerateReplySerializer(serializers.Serializer):
    message_id = serializers.IntegerField(min_value=1)

    mode = serializers.ChoiceField(
        choices=["auto", "research", "travel"],
        default="auto",
    )

    travel_details = serializers.DictField(
        required=False,
    )

    def validate(self, attrs):
        mode = attrs.get("mode", "auto")
        has_travel_details = "travel_details" in attrs

        if mode == "travel" and not has_travel_details:
            raise serializers.ValidationError(
                {
                    "travel_details": (
                        "This field is required for travel mode."
                    )
                }
            )

        if mode != "travel" and has_travel_details:
            raise serializers.ValidationError(
                {
                    "travel_details": (
                        "Travel details are only accepted "
                        "when mode is travel."
                    )
                }
            )

        return attrs

class GenerationRunSerializer(serializers.ModelSerializer):
    """
    Read-only representation of a generation run.
    """

    input_message_id = serializers.IntegerField(read_only=True)
    assistant_message = MessageSerializer(read_only=True)

    class Meta:
        model = GenerationRun

        fields = [
            "id",
            "input_message_id",
            "status",
            "attempts",
            "error_code",
            "started_at",
            "finished_at",
            "duration_ms",
            "created_at",
            "updated_at",
            "assistant_message",
        ]

        read_only_fields = fields

class ConversationDocumentSelectionSerializer(serializers.Serializer):
    """
    Validates the list of documents selected for a conversation.
    """

    document_ids = serializers.ListField(
        child=serializers.IntegerField(min_value=1),
        allow_empty=True,
        max_length=20,
    )

    def validate_document_ids(self, value):
        if len(value) != len(set(value)):
            raise serializers.ValidationError(
                "Document IDs must not contain duplicates."
            )

        return value

class WebSearchRequestSerializer(serializers.Serializer):
    query = serializers.CharField(
        max_length=500,
        allow_blank=False,
        trim_whitespace=True,
    )

    max_results = serializers.IntegerField(
        min_value=1,
        max_value=5,
        default=5,
    )


class WebSearchSourceSerializer(serializers.Serializer):
    title = serializers.CharField()
    url = serializers.URLField()
    snippet = serializers.CharField(allow_blank=True)


class WebSearchResponseSerializer(serializers.Serializer):
    query = serializers.CharField()
    retrieved_at = serializers.DateTimeField()
    sources = WebSearchSourceSerializer(many=True)


class ResearchResponseSerializer(serializers.Serializer):
    query = serializers.CharField()
    retrieved_at = serializers.DateTimeField()

    status = serializers.ChoiceField(
        choices=[
            "answered",
            "insufficient_evidence",
        ]
    )

    answer = serializers.CharField()

    sources = WebSearchSourceSerializer(many=True)

class TravelPrepareSerializer(serializers.Serializer):
    """
    Accepts partial trip details so the API can identify missing fields.
    """

    origin = serializers.CharField(
        max_length=100,
        required=False,
        allow_blank=False,
        trim_whitespace=True,
    )

    destination = serializers.CharField(
        max_length=100,
        required=False,
        allow_blank=False,
        trim_whitespace=True,
    )

    start_date = serializers.DateField(required=False)

    end_date = serializers.DateField(required=False)

    travelers = serializers.IntegerField(
        min_value=1,
        max_value=20,
        required=False,
    )

    budget = serializers.DecimalField(
        max_digits=12,
        decimal_places=2,
        min_value=Decimal("0.01"),
        required=False,
    )

    currency = serializers.RegexField(
        regex=r"^[A-Za-z]{3}$",
        max_length=3,
        min_length=3,
        required=False,
    )
    target_currency = serializers.RegexField(
        regex=r"^[A-Za-z]{3}$",
        max_length=3,
        min_length=3,
        required=False,
        default="INR",
    )
    include_destination_research = serializers.BooleanField(
        default=False,
        required=False,
    )

    include_weather = serializers.BooleanField(
        default=False,
        required=False,
    )
    
    generate_activity_suggestions = serializers.BooleanField(
        default=False,
        required=False,
    )

    def validate_target_currency(self, value):
        return value.upper()

    def validate_currency(self, value):
        return value.upper()

    def validate(self, attrs):
        start_date = attrs.get("start_date")
        end_date = attrs.get("end_date")

        if (
            start_date is not None
            and end_date is not None
            and end_date < start_date
        ):
            raise serializers.ValidationError(
                {
                    "end_date": (
                        "End date cannot be earlier than start date."
                    )
                }
            )
        if (
            start_date is not None
            and end_date is not None
            and (end_date - start_date).days + 1 > 14
        ):
            raise serializers.ValidationError(
                {
                    "end_date": (
                        "Trips can be at most 14 calendar days."
                    )
                }
            )

        if (
            attrs.get("generate_activity_suggestions", False)
            and not attrs.get("include_destination_research", False)
        ):
            raise serializers.ValidationError(
                {
                    "generate_activity_suggestions": (
                        "Enable destination research to generate "
                        "activity suggestions."
                    )
                }
            )

        return attrs

