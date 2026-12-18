from django.contrib import admin

from .models import Conversation, Message,GenerationRun


@admin.register(Conversation)
class ConversationAdmin(admin.ModelAdmin):
    list_display = [
        "id",
        "title",
        "user",
        "created_at",
        "updated_at",
    ]

    list_filter = [
        "created_at",
        "updated_at",
    ]

    search_fields = [
        "title",
        "user__username",
    ]


@admin.register(Message)
class MessageAdmin(admin.ModelAdmin):
    list_display = [
        "id",
        "conversation",
        "role",
        "created_at",
    ]

    list_filter = [
        "role",
        "created_at",
    ]

    search_fields = [
        "content",
        "conversation__title",
        "conversation__user__username",
    ]


@admin.register(GenerationRun)
class GenerationRunAdmin(admin.ModelAdmin):
    list_display = [
        "id",
        "input_message",
        "status",
        "attempts",
        "duration_ms",
        "created_at",
    ]

    list_filter = [
        "status",
        "created_at",
    ]

    readonly_fields = [
        "created_at",
        "updated_at",
        "started_at",
        "finished_at",
        "duration_ms",
    ]