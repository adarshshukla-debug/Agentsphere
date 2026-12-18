from django.contrib import admin
from django.urls import include, path
from chat.views import chat_page

urlpatterns = [
    path("admin/", admin.site.urls),

    path("api/accounts/", include("accounts.urls")),
    path("api/", include("chat.urls")),
    path("api/", include("documents.urls")),
    path("", chat_page, name="chat-page"),
]
