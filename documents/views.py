from rest_framework import mixins, viewsets
from rest_framework.permissions import IsAuthenticated
import logging

from .models import Document
from .serializers import DocumentSerializer,DocumentSearchSerializer
from rest_framework import status,generics
from rest_framework.decorators import action
from rest_framework.response import Response

from .services.processing import (
    DocumentProcessingConflict,
    DocumentProcessingError,
    process_document,
)
from .services.retrieval import (
    DocumentSelectionError,
    RetrievalError,
    search_document_chunks,
)

from .services.answering import (
    GroundedAnswerError,
    generate_grounded_answer,
)

class DocumentViewSet(
    mixins.CreateModelMixin,
    mixins.ListModelMixin,
    mixins.RetrieveModelMixin,
    viewsets.GenericViewSet,
):

    """
    Upload, list, and inspect documents owned by the current user.
    """

    serializer_class = DocumentSerializer
    permission_classes = [IsAuthenticated]

    def get_queryset(self):
        return Document.objects.filter(
            user=self.request.user
        )

    def perform_create(self, serializer):
        serializer.save(user=self.request.user)

    @action(detail=True, methods=["post"])
    def process(self, request, pk=None):
        """
        Process one owned document synchronously.
        """

        # Uses the ownership-filtered queryset.
        document = self.get_object()

        try:
            result = process_document(
                document_id=document.id,
                user=request.user,
            )

        except DocumentProcessingConflict as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_409_CONFLICT,
            )

        except DocumentProcessingError as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_422_UNPROCESSABLE_ENTITY,
            )

        return Response(
            result,
            status=status.HTTP_200_OK,
        )

class DocumentSearchView(generics.GenericAPIView):
    """
    Search the current user's selected ready documents.
    """

    serializer_class = DocumentSearchSerializer
    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        question = serializer.validated_data["question"]
        document_ids = serializer.validated_data["document_ids"]
        top_k = serializer.validated_data["top_k"]

        try:
            results = search_document_chunks(
                user=request.user,
                question=question,
                document_ids=document_ids,
                top_k=top_k,
            )

        except DocumentSelectionError as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        except RetrievalError as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        except Exception as exc:
            # Avoid logging the question or document text.
            logger.error(
                "Document retrieval failed: %s",
                type(exc).__name__,
            )

            return Response(
                {
                    "detail": (
                        "Document search is temporarily unavailable."
                    )
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(
            {
                "question": question,
                "results": results,
            },
            status=status.HTTP_200_OK,
        )

class DocumentAnswerView(generics.GenericAPIView):
    """
    Answer a question using the user's selected documents.
    """

    serializer_class = DocumentSearchSerializer
    permission_classes = [IsAuthenticated]

    def post(self, request):
        serializer = self.get_serializer(data=request.data)
        serializer.is_valid(raise_exception=True)

        question = serializer.validated_data["question"]
        document_ids = serializer.validated_data["document_ids"]
        top_k = serializer.validated_data["top_k"]

        try:
            chunks = search_document_chunks(
                user=request.user,
                question=question,
                document_ids=document_ids,
                top_k=top_k,
            )

            result = generate_grounded_answer(
                question=question,
                chunks=chunks,
            )

        except DocumentSelectionError as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        except RetrievalError as exc:
            return Response(
                {"detail": str(exc)},
                status=status.HTTP_400_BAD_REQUEST,
            )

        except GroundedAnswerError:
            return Response(
                {
                    "detail": (
                        "Unable to generate a document answer right now."
                    )
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        except Exception as exc:
            # Do not log the question or document content.
            logger.error(
                "Document answer failed: %s",
                type(exc).__name__,
            )

            return Response(
                {
                    "detail": (
                        "Document answering is temporarily unavailable."
                    )
                },
                status=status.HTTP_503_SERVICE_UNAVAILABLE,
            )

        return Response(
            result,
            status=status.HTTP_200_OK,
        )