from rest_framework.routers import DefaultRouter
from django.urls import path

from .views import ConversationViewSet,GenerationRunDetailView,ConversationViewSet,GenerationRunDetailView,WebSearchView,ResearchAnswerView,TravelPrepareView,TravelItineraryView
from .views import chat_page

router = DefaultRouter()

router.register(
    r"conversations",
    ConversationViewSet,
    basename="conversation",
)

urlpatterns = [
    path(
        "runs/<int:pk>/",
        GenerationRunDetailView.as_view(),
        name="generation-run-detail",
    ),
    path(
        "research/search/",
        WebSearchView.as_view(),
        name="research-search",
    ),
    path(
        "research/answer/",
        ResearchAnswerView.as_view(),
        name="research-answer",
    ),
    path(
        "travel/prepare/",
        TravelPrepareView.as_view(),
        name="travel-prepare",
    ),
    path(
    "travel/itinerary/",
    TravelItineraryView.as_view(),
    name="travel-itinerary",
),

]

urlpatterns += router.urls