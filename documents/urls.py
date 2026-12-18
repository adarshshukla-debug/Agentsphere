from rest_framework.routers import DefaultRouter
from .views import DocumentSearchView, DocumentViewSet
from django.urls import path
from .views import DocumentViewSet,DocumentAnswerView,DocumentSearchView


router = DefaultRouter()

router.register(
    r"documents",
    DocumentViewSet,
    basename="document",
)

urlpatterns = [
    path(
        "documents/search/",
        DocumentSearchView.as_view(),
        name="document-search",
    ),
    path(
        "documents/answer/",
        DocumentAnswerView.as_view(),
        name="document-answer",
    ),
]

urlpatterns += router.urls