import logging
import json
from django.db import transaction
from django.utils import timezone
from rest_framework import generics, status, viewsets
from rest_framework.decorators import action
from rest_framework.permissions import IsAuthenticated
from rest_framework.response import Response
from asgiref.sync import async_to_sync
from .services.currency_mcp import (
    CurrencyToolError,
    convert_currency_with_mcp,
)
from .services.weather import (
    WeatherError,
    get_trip_weather,
)
from django.shortcuts import render
from django.core.serializers.json import DjangoJSONEncoder
from .services.itinerary import build_itinerary
from documents.models import Document, DocumentChunk
from documents.serializers import DocumentSerializer
from .graphs.travel_graph import prepare_trip_with_graph
from .graphs.reply_graph import build_graph_reply as build_reply
from .models import Conversation, GenerationRun, Message, MessageCitation,MessageWebSource
from .serializers import (
    ConversationDocumentSelectionSerializer,
    ConversationSerializer,
    GenerateReplySerializer,TravelPrepareSerializer,
    GenerationRunSerializer,ResearchResponseSerializer,
    MessageSerializer,WebSearchRequestSerializer,WebSearchResponseSerializer)
from .services.web_search import (
    WebSearchError,
    search_web,
)
from .services.research import (
    ResearchError,
    research_question,
)
from .services.history import build_conversation_history
from .services.llm import LLMServiceError
from .services.runs import mark_run_failed
from .services.timing import measure_stage
from .services.destination_research import research_destination
from .services.web_search import WebSearchError
from .services.activity_planner import (
    ActivityPlannerError,
    generate_activity_suggestions,
)

logger = logging.getLogger(__name__)

def chat_page(request):
    """
    Render the AgentSphere chat interface.
    """

    return render(request, "chat/index.html")

class ConversationViewSet(viewsets.ModelViewSet):
    """Manage conversations and nested resources owned by the authenticated user."""

    serializer_class = ConversationSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Conversation.objects.filter(user=self.request.user)

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)

    @action(detail=True, methods=["get", "post"])
    def messages(self, request, pk=None):
        """GET: List messages. POST: Append a user message to the conversation."""
        conversation = self.get_object()

        if request.method == "GET":
            messages = conversation.messages.all()
            return Response(
                MessageSerializer(messages, many=True).data,
                status=status.HTTP_200_OK,
            )

        serializer = MessageSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        with transaction.atomic():
            message = serializer.save(
                conversation=conversation,
                role=Message.Role.USER,
            )
            # Refresh updated_at on the parent conversation for activity ordering.
            conversation.save(update_fields=["updated_at"])

        return Response(
            MessageSerializer(message).data,
            status=status.HTTP_201_CREATED,
        )

    @action(detail=True, methods=["post"], url_path="generate-reply")
    def generate_reply(self, request, pk=None):
        """Generate an assistant reply for a user message and record a GenerationRun."""
        conversation = self.get_object()
        serializer = GenerateReplySerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        requested_mode = serializer.validated_data.get(
            "mode", GenerationRun.Mode.AUTO
        )
        travel_details = {}
        request_options = {}

        if requested_mode == GenerationRun.Mode.TRAVEL:
            travel_serializer = TravelPrepareSerializer(
                data=serializer.validated_data[
                    "travel_details"
                ]
            )

            travel_serializer.is_valid(raise_exception=True)

            travel_details = travel_serializer.validated_data

            # Convert dates and Decimal values to JSON-compatible
            # strings for storage and comparison.
            request_options = {
                "travel_details": json.loads(
                    json.dumps(
                        travel_details,
                        cls=DjangoJSONEncoder,
                        sort_keys=True,
                    )
                )
            }

        # Lock the input message so concurrent requests claim the same run.
        with transaction.atomic():
            user_message = self._get_user_message(
                conversation=conversation,
                validated_data=serializer.validated_data,
            )
            if user_message is None:
                return Response(
                    {"detail": "Target user message was not found in this conversation."},
                    status=status.HTTP_404_NOT_FOUND,
                )

            run, created = GenerationRun.objects.select_for_update().get_or_create(
                input_message=user_message,
                defaults={
                    "status": GenerationRun.Status.PROCESSING,
                    "attempts": 1,
                    "started_at": timezone.now(),
                    "mode": requested_mode,
                    "request_options": request_options
                },
                
            )
            if (
                not created
                and requested_mode == GenerationRun.Mode.TRAVEL
                and run.request_options != request_options
            ):
                return Response(
                    {
                        "run_id": run.id,
                        "detail": (
                            "This message already has a travel run "
                            "with different trip details. Create a "
                            "new message to submit another trip."
                        ),
                    },
                    status=status.HTTP_409_CONFLICT,
                )

            if not created:
                if run.mode != requested_mode:
                    return Response(
                        {
                            "run_id": run.pk,
                            "status": run.status,
                            "detail": (
                                "This message already has a generation run "
                                "with a different mode. Send a new message "
                                "to change the mode."
                            ),
                        },
                        status=status.HTTP_409_CONFLICT,
                    )

                if run.status == GenerationRun.Status.COMPLETED:
                    if run.assistant_message_id is None:
                        return Response(
                            {
                                "run_id": run.pk,
                                "status": run.status,
                                "detail": "The saved reply is no longer available.",
                            },
                            status=status.HTTP_409_CONFLICT,
                        )

                    return Response(
                        {
                            "run_id": run.pk,
                            "status": run.status,
                            "reused": True,
                            "assistant_message": MessageSerializer(
                                run.assistant_message
                            ).data,
                        },
                        status=status.HTTP_200_OK,
                    )

                if run.status == GenerationRun.Status.PROCESSING:
                    return Response(
                        {
                            "run_id": run.pk,
                            "status": run.status,
                            "detail": "A reply is already being generated.",
                        },
                        status=status.HTTP_409_CONFLICT,
                    )

                # Retry a failed generation using its existing run.
                run.status = GenerationRun.Status.PROCESSING
                run.attempts += 1
                run.error_code = ""
                run.started_at = timezone.now()
                run.finished_at = None
                run.duration_ms = None
                run.save(
                    update_fields=[
                        "status",
                        "attempts",
                        "error_code",
                        "started_at",
                        "finished_at",
                        "duration_ms",
                        "updated_at",
                    ]
                )

            run_id = run.pk
            attempt = run.attempts

        try:
            with measure_stage(stage="history", run_id=run_id, attempt=attempt):
                history = build_conversation_history(user_message)

            with measure_stage(stage="reply", run_id=run_id, attempt=attempt):
                reply = build_reply(
                    conversation=conversation,
                    user=request.user,
                    question=user_message.content,
                    history=history,
                    mode=requested_mode,
                    travel_details=travel_details
                )

            source_ids = set(reply.get("source_chunk_ids") or ())

            with measure_stage(stage="save_reply", run_id=run_id, attempt=attempt):
                return self._persist_reply(
                    conversation=conversation,
                    user=request.user,
                    run_id=run_id,
                    attempt=attempt,
                    reply=reply,
                    source_ids=source_ids,
                )

        except LLMServiceError:
            logger.exception("AI provider failed for run %s", run_id)
            return self._failed_response(
                run_id=run_id,
                attempt=attempt,
                error_code="provider_error",
                detail="The AI provider is temporarily unavailable. Please try again.",
                http_status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )
        except Exception:
            logger.exception(
                "Reply generation failed for run %s, attempt %s",
                run_id,
                attempt,
            )

            return self._failed_response(
                run_id=run_id,
                attempt=attempt,
                error_code="generation_error",
                detail="Could not generate a reply. Please try again.",
                http_status=status.HTTP_500_INTERNAL_SERVER_ERROR,
            )

    @action(detail=True, methods=["get", "put"])
    def documents(self, request, pk=None):
        """GET: List selected documents. PUT: Replace the conversation's selected documents."""
        conversation = self.get_object()

        if request.method == "GET":
            selected_documents = conversation.documents.filter(user=request.user).order_by("id")
            return Response(
                {
                    "conversation_id": conversation.id,
                    "documents": DocumentSerializer(selected_documents, many=True).data,
                },
                status=status.HTTP_200_OK,
            )

        serializer = ConversationDocumentSelectionSerializer(data=request.data)
        serializer.is_valid(raise_exception=True)
        document_ids = set(serializer.validated_data["document_ids"])

        with transaction.atomic():
            locked_conversation = Conversation.objects.select_for_update().get(
                id=conversation.id,
                user=request.user,
            )
            selected_documents = list(
                Document.objects.select_for_update()
                .filter(
                    id__in=document_ids,
                    user=request.user,
                    status=Document.Status.READY,
                )
                .order_by("id")
            )
            if len(selected_documents) != len(document_ids):
                return Response(
                    {"detail": "One or more selected documents are unavailable or not ready."},
                    status=status.HTTP_400_BAD_REQUEST,
                )

            locked_conversation.documents.set(selected_documents)

        return Response(
            {
                "conversation_id": locked_conversation.id,
                "documents": DocumentSerializer(selected_documents, many=True).data,
            },
            status=status.HTTP_200_OK,
        )

    def _get_user_message(self, conversation, validated_data):
        """Resolve and lock the target user message inside the claim transaction."""
        message_id = validated_data.get("message_id")
        qs = conversation.messages.select_for_update().filter(role=Message.Role.USER)
        if message_id is not None:
            return qs.filter(pk=message_id).first()
        return qs.order_by("-created_at", "-pk").first()

    def _persist_reply(self, conversation, user, run_id, attempt, reply, source_ids):
        """Validate source chunks, save the assistant message and citations, and complete the run."""
        with transaction.atomic():
            run = GenerationRun.objects.select_for_update().filter(pk=run_id).first()

            if (
                run is None
                or run.status != GenerationRun.Status.PROCESSING
                or run.attempts != attempt
            ):
                return Response(
                    {
                        "run_id": run_id,
                        "detail": "This attempt is no longer active.",
                    },
                    status=status.HTTP_409_CONFLICT,
                )

            chunks = []
            if source_ids:
                chunks = list(
                    DocumentChunk.objects.select_for_update()
                    .filter(
                        pk__in=source_ids,
                        document__user=user,
                        document__in=conversation.documents.all(),
                        document__status=Document.Status.READY,
                    )
                    .select_related("document")
                    .order_by("pk")
                )

            if len(chunks) != len(source_ids):
                return self._failed_response(
                    run_id=run_id,
                    attempt=attempt,
                    error_code="sources_changed",
                    detail="The source documents changed. Please try again.",
                    http_status=status.HTTP_409_CONFLICT,
                )

            assistant_message = Message.objects.create(
                conversation=conversation,
                role=Message.Role.ASSISTANT,
                content=reply["content"],
                answer_status=reply["answer_status"],
            )

            if chunks:
                MessageCitation.objects.bulk_create(
                    [MessageCitation(message=assistant_message, chunk=chunk) for chunk in chunks]
                )

            # Persist web citations before completing or serializing the reply.
            sources_by_url = {}
            for source in reply.get("web_sources") or []:
                sources_by_url.setdefault(source["url"], source)

            if sources_by_url:
                MessageWebSource.objects.bulk_create(
                    [
                        MessageWebSource(
                            message=assistant_message,
                            title=source["title"][:500],
                            url=url,
                            snippet=source["snippet"],
                        )
                        for url, source in sources_by_url.items()
                    ]
                )

            finished_at = timezone.now()
            duration_ms = (
                max(0, int((finished_at - run.started_at).total_seconds() * 1000))
                if run.started_at
                else 0
            )

            run.assistant_message = assistant_message
            run.status = GenerationRun.Status.COMPLETED
            run.error_code = ""
            run.finished_at = finished_at
            run.duration_ms = duration_ms
            run.save(
                update_fields=[
                    "assistant_message",
                    "status",
                    "error_code",
                    "finished_at",
                    "duration_ms",
                    "updated_at",
                ]
            )

            Conversation.objects.filter(pk=conversation.pk).update(updated_at=finished_at)
            message_data = MessageSerializer(assistant_message).data

        return Response(
            {
                "run_id": run_id,
                "status": run.status,
                "reused": False,
                "assistant_message": message_data,
            },
            status=status.HTTP_201_CREATED,
        )

    def _failed_response(self, run_id, attempt, error_code, detail, http_status):
        updated = mark_run_failed(run_id=run_id, attempt=attempt, error_code=error_code)
        if not updated:
            return Response(
                {
                    "run_id": run_id,
                    "detail": "This attempt is no longer active.",
                },
                status=status.HTTP_409_CONFLICT,
            )

        return Response(
            {
                "run_id": run_id,
                "status": GenerationRun.Status.FAILED,
                "detail": detail,
            },
            status=http_status,
        )


class GenerationRunDetailView(generics.RetrieveAPIView):
    """Return a generation run only if it belongs to the current user."""

    serializer_class = GenerationRunSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return GenerationRun.objects.filter(
            input_message__conversation__user=self.request.user
        ).select_related("input_message", "assistant_message")
class WebSearchView(generics.GenericAPIView):
    """
    Search the web for an authenticated user.
    """

    serializer_class = WebSearchRequestSerializer
    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        query = serializer.validated_data["query"]
        max_results = serializer.validated_data["max_results"]

        try:
            result = search_web(
                query=query,
                max_results=max_results,
            )

        except WebSearchError:
            return Response(
                {
                    "detail": (
                        "Web search is temporarily unavailable."
                    )
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        response_serializer = WebSearchResponseSerializer(result)

        return Response(
            response_serializer.data,
            status=status.HTTP_200_OK,
        )

class ResearchAnswerView(generics.GenericAPIView):
    """
    Search the web and return a cited research answer.
    """

    serializer_class = WebSearchRequestSerializer
    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        query = serializer.validated_data["query"]
        max_results = serializer.validated_data["max_results"]

        try:
            result = research_question(
                query=query,
                max_results=max_results,
            )

        except ResearchError:
            return Response(
                {
                    "detail": (
                        "Research is temporarily unavailable."
                    )
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        response_serializer = ResearchResponseSerializer(result)

        return Response(
            response_serializer.data,
            status=status.HTTP_200_OK,
        )
class TravelItineraryView(generics.GenericAPIView):
    """
    Create an itinerary with optional destination research
    and AI-generated activity suggestions.
    """

    serializer_class = TravelPrepareSerializer
    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        details = serializer.validated_data
        prepared_trip = prepare_trip_with_graph(details)

        if prepared_trip["status"] == "needs_information":
            return Response(prepared_trip, status=status.HTTP_200_OK)

        itinerary = build_itinerary(prepared_trip)
        if details.get("include_weather", False):
            try:
                itinerary["weather"] = get_trip_weather(
                    destination=details["destination"],
                    start_date=details["start_date"],
                    end_date=details["end_date"],
                )

            except WeatherError:
                itinerary["weather"] = {
                    "status": "unavailable",
                    "coverage": "unavailable",
                    "days": [],
                    "note": (
                        "Weather could not be retrieved. "
                        "Try again later."
                    ),
                }

                itinerary["limitations"].append(
                    "Weather data is currently unavailable."
                )

        if details.get("include_destination_research", False):
            self._add_destination_research(itinerary, details)

        return Response(itinerary, status=status.HTTP_200_OK)

    def _add_destination_research(self, itinerary, details):
        """Fetch and attach destination research."""

        try:
            research = research_destination(
                details["destination"]
            )

        except WebSearchError:
            itinerary["destination_research"] = {
                "status": "unavailable",
                "sources": [],
            }

            itinerary["limitations"].append(
                "Destination research is currently unavailable."
            )
            return

        sources = research["sources"]

        itinerary["destination_research"] = {
            "status": "available" if sources else "no_results",
            "retrieved_at": research["retrieved_at"],
            "sources": sources,
        }

        if details.get("generate_activity_suggestions", False):
            self._add_activity_suggestions(itinerary, sources)

    def _add_activity_suggestions(self, itinerary, sources):
        """Generate activities grounded in destination research."""

        if not sources:
            itinerary["activity_suggestions"] = {
                "status": "insufficient_evidence",
                "days": [],
            }
            return

        try:
            suggestions = generate_activity_suggestions(
                trip=itinerary["trip"],
                itinerary=itinerary["itinerary"],
                sources=sources,
            )

        except ActivityPlannerError:
            itinerary["activity_suggestions"] = {
                "status": "unavailable",
                "days": [],
            }

            itinerary["limitations"].append(
                "Activity suggestions could not be generated."
            )
            return

        itinerary["activity_suggestions"] = suggestions

        if suggestions["status"] == "suggested":
            itinerary["limitations"] = [
                item
                for item in itinerary["limitations"]
                if item != (
                    "The itinerary is a planning outline. "
                    "Activities have not been researched."
                )
            ]

            itinerary["limitations"].append(
                "Activity suggestions are based on search snippets "
                "and are not verified for availability, opening hours, "
                "prices, or travel time."
            )
    
class TravelPrepareView(generics.GenericAPIView):
    """
    Prepare trip details and optionally convert the budget
    using the MCP currency tool.
    """

    serializer_class = TravelPrepareSerializer
    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        details = serializer.validated_data
        target_currency = details.get("target_currency")

        result = prepare_trip_with_graph(details)

        if result["status"] != "ready" or not target_currency:
            return Response(result, status=status.HTTP_200_OK)

        try:
            conversion = async_to_sync(convert_currency_with_mcp)(
                amount=details["budget"],
                from_currency=details["currency"],
                to_currency=target_currency,
            )

        except CurrencyToolError:
            logger.warning("Currency conversion unavailable.")

        except Exception:
            logger.exception("Currency MCP call failed")

        else:
            result["currency_conversion"] = conversion

            return Response(result, status=status.HTTP_200_OK)

        return Response(
            {
                "detail": (
                    "The trip was prepared, but currency "
                    "conversion is currently unavailable."
                )
            },
            status=status.HTTP_503_SERVICE_UNAVAILABLE,
        )