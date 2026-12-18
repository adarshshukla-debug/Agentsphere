from django.contrib.auth import get_user_model
from django.test import TestCase,override_settings
from django.urls import reverse
from unittest.mock import patch
from rest_framework.test import APIClient
from chat.services.llm import LLMServiceError
from .models import Conversation, Message,GenerationRun,MessageWebSource
from chat.services.history import build_conversation_history
from django.core.exceptions import ImproperlyConfigured
from chat.services.runs import mark_run_failed
import logging
from chat.services.timing import measure_stage
from documents.models import Document
from chat.services.reply import build_reply
from unittest.mock import patch,Mock
import json
import httpx
from chat.services.travel_enrichment import (
    enrich_travel_itinerary,
)
from chat.services.weather import (
    WeatherError,
    get_trip_weather,
)
from chat.services.contextualize import make_standalone_question
from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import TestCase,SimpleTestCase,override_settings
from django.urls import reverse
from chat.graphs.reply_graph import build_graph_reply
from rest_framework.test import APIClient
from django.utils import timezone
from decimal import Decimal
from datetime import date
from chat.graphs.travel_graph import prepare_trip_with_graph
from chat.services.travel import prepare_trip
from chat.services.research import (
    ResearchError,
    research_question,
)
from chat.services.currency_mcp import CurrencyToolError
from mcp_servers.currency_server import convert_currency
from chat.models import (
    Conversation,
    GenerationRun,
    Message,
    MessageCitation,
)
from chat.services.web_search import (
    WebSearchError,
    search_web,
)
from documents.models import Document, DocumentChunk
from chat.services.itinerary import build_itinerary
User = get_user_model()


class ConversationAPITests(TestCase):
    """
    Tests authentication, ownership, and conversation CRUD behavior.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="user_b",
            password="SecurePass@123",
        )

        cls.conversation_a = Conversation.objects.create(
            user=cls.user_a,
            title="User A conversation",
        )

        cls.conversation_b = Conversation.objects.create(
            user=cls.user_b,
            title="User B private conversation",
        )

    def setUp(self):
        self.client = APIClient()

        self.list_url = reverse("conversation-list")

        self.own_detail_url = reverse(
            "conversation-detail",
            args=[self.conversation_a.id],
        )

        self.other_detail_url = reverse(
            "conversation-detail",
            args=[self.conversation_b.id],
        )

    def authenticate_as_user_a(self):
        """
        Authenticate as user A for tests focused on conversation behavior.
        """

        self.client.force_authenticate(user=self.user_a)

    def test_unauthenticated_user_cannot_list_conversations(self):
        response = self.client.get(self.list_url)

        self.assertEqual(response.status_code, 403)

    def test_user_sees_only_their_own_conversations(self):
        self.authenticate_as_user_a()

        response = self.client.get(self.list_url)

        self.assertEqual(response.status_code, 200)

        # Assumes default DRF pagination is not enabled.
        returned_ids = [item["id"] for item in response.data]

        self.assertIn(self.conversation_a.id, returned_ids)
        self.assertNotIn(self.conversation_b.id, returned_ids)

    def test_create_assigns_authenticated_user_as_owner(self):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.list_url,
            {
                "title": "New conversation from API",
                "user": self.user_b.id,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 201)

        conversation = Conversation.objects.get(id=response.data["id"])

        # Even though the request included user B's ID,
        # the owner must be the authenticated user A.
        self.assertEqual(conversation.user_id, self.user_a.id)
        self.assertEqual(response.data["user"], self.user_a.id)

    def test_create_without_title_uses_model_default(self):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.list_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.data["title"], "New conversation")

    def test_user_can_retrieve_own_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.get(self.own_detail_url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.data["title"],
            "User A conversation",
        )

    def test_user_cannot_retrieve_another_users_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.get(self.other_detail_url)

        self.assertEqual(response.status_code, 404)

    def test_user_can_update_own_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.patch(
            self.own_detail_url,
            {"title": "Updated title"},
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.conversation_a.refresh_from_db()

        self.assertEqual(
            self.conversation_a.title,
            "Updated title",
        )

    def test_user_cannot_change_conversation_owner(self):
        self.authenticate_as_user_a()

        response = self.client.patch(
            self.own_detail_url,
            {
                "title": "Same owner",
                "user": self.user_b.id,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.conversation_a.refresh_from_db()

        self.assertEqual(self.conversation_a.user_id, self.user_a.id)

    def test_user_cannot_update_another_users_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.patch(
            self.other_detail_url,
            {"title": "Unauthorized change"},
            format="json",
        )

        self.assertEqual(response.status_code, 404)

        self.conversation_b.refresh_from_db()

        self.assertEqual(
            self.conversation_b.title,
            "User B private conversation",
        )

    def test_user_cannot_delete_another_users_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.delete(self.other_detail_url)

        self.assertEqual(response.status_code, 404)

        self.assertTrue(
            Conversation.objects.filter(
                id=self.conversation_b.id
            ).exists()
        )

    def test_deleting_own_conversation_deletes_its_messages(self):
        self.authenticate_as_user_a()

        message = Message.objects.create(
            conversation=self.conversation_a,
            role=Message.Role.USER,
            content="A message to delete",
        )

        response = self.client.delete(self.own_detail_url)

        self.assertEqual(response.status_code, 204)

        self.assertFalse(
            Conversation.objects.filter(
                id=self.conversation_a.id
            ).exists()
        )

        self.assertFalse(
            Message.objects.filter(id=message.id).exists()
        )
class ConversationSessionCSRFTests(TestCase):
    """
    Verifies conversation creation using the real session and CSRF flow.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="session_user",
            password="SecurePass@123",
        )

    def setUp(self):
        self.client = APIClient(enforce_csrf_checks=True)

        self.csrf_url = reverse("accounts:csrf")
        self.login_url = reverse("accounts:login")
        self.list_url = reverse("conversation-list")

    def test_session_user_needs_csrf_to_create_conversation(self):
        # 1. Obtain the initial CSRF cookie.
        csrf_response = self.client.get(self.csrf_url)

        self.assertEqual(csrf_response.status_code, 200)

        initial_token = self.client.cookies["csrftoken"].value

        # 2. Log in through the actual login endpoint.
        login_response = self.client.post(
            self.login_url,
            {
                "username": "session_user",
                "password": "SecurePass@123",
            },
            format="json",
            HTTP_X_CSRFTOKEN=initial_token,
        )

        self.assertEqual(login_response.status_code, 200)

        # 3. A session-authenticated POST without the CSRF header fails.
        rejected_response = self.client.post(
            self.list_url,
            {"title": "Should be rejected"},
            format="json",
        )

        self.assertEqual(rejected_response.status_code, 403)

        self.assertFalse(
            Conversation.objects.filter(
                title="Should be rejected"
            ).exists()
        )

        # 4. Read the current token because login rotates it.
        current_token = self.client.cookies["csrftoken"].value

        # 5. The same type of request succeeds with the valid token.
        accepted_response = self.client.post(
            self.list_url,
            {"title": "CSRF protected conversation"},
            format="json",
            HTTP_X_CSRFTOKEN=current_token,
        )

        self.assertEqual(accepted_response.status_code, 201)

        conversation = Conversation.objects.get(
            id=accepted_response.data["id"]
        )

        self.assertEqual(conversation.user_id, self.user.id)

class MessageAPITests(TestCase):
    """
    Tests message creation, listing, validation, and ownership.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="message_user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="message_user_b",
            password="SecurePass@123",
        )

        cls.conversation_a = Conversation.objects.create(
            user=cls.user_a,
            title="User A chat",
        )

        cls.conversation_b = Conversation.objects.create(
            user=cls.user_b,
            title="User B private chat",
        )

    def setUp(self):
        self.client = APIClient()

        self.own_messages_url = reverse(
            "conversation-messages",
            args=[self.conversation_a.id],
        )

        self.other_messages_url = reverse(
            "conversation-messages",
            args=[self.conversation_b.id],
        )

    def authenticate_as_user_a(self):
        self.client.force_authenticate(user=self.user_a)

    def test_unauthenticated_user_cannot_list_messages(self):
        response = self.client.get(self.own_messages_url)

        self.assertEqual(response.status_code, 403)

    def test_unauthenticated_user_cannot_create_message(self):
        response = self.client.post(
            self.own_messages_url,
            {"content": "Hello"},
            format="json",
        )

        self.assertEqual(response.status_code, 403)

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_a,
                content="Hello",
            ).exists()
        )

    def test_user_can_create_message_in_own_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.own_messages_url,
            {"content": "What is LangGraph?"},
            format="json",
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.data["role"], Message.Role.USER)
        self.assertEqual(
            response.data["conversation"],
            self.conversation_a.id,
        )
        self.assertEqual(
            response.data["content"],
            "What is LangGraph?",
        )

        self.assertTrue(
            Message.objects.filter(
                conversation=self.conversation_a,
                role=Message.Role.USER,
                content="What is LangGraph?",
            ).exists()
        )

    def test_server_ignores_client_supplied_role_and_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.own_messages_url,
            {
                "content": "Testing server-assigned fields",
                "role": "assistant",
                "conversation": self.conversation_b.id,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 201)

        message = Message.objects.get(id=response.data["id"])

        self.assertEqual(message.role, Message.Role.USER)
        self.assertEqual(
            message.conversation_id,
            self.conversation_a.id,
        )

    def test_user_can_list_own_conversation_messages_in_order(self):
        self.authenticate_as_user_a()

        first = Message.objects.create(
            conversation=self.conversation_a,
            role=Message.Role.USER,
            content="First message",
        )

        second = Message.objects.create(
            conversation=self.conversation_a,
            role=Message.Role.ASSISTANT,
            content="Second message",
        )

        # A message in another conversation must not appear.
        Message.objects.create(
            conversation=self.conversation_b,
            role=Message.Role.USER,
            content="Private message",
        )

        response = self.client.get(self.own_messages_url)

        self.assertEqual(response.status_code, 200)

        returned_ids = [item["id"] for item in response.data]

        self.assertEqual(
            returned_ids,
            [first.id, second.id],
        )

    def test_user_cannot_list_another_users_messages(self):
        self.authenticate_as_user_a()

        Message.objects.create(
            conversation=self.conversation_b,
            role=Message.Role.USER,
            content="Private message",
        )

        response = self.client.get(self.other_messages_url)

        self.assertEqual(response.status_code, 404)

    def test_user_cannot_create_message_in_another_users_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.other_messages_url,
            {"content": "Unauthorized message"},
            format="json",
        )

        self.assertEqual(response.status_code, 404)

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_b,
                content="Unauthorized message",
            ).exists()
        )

    def test_blank_message_is_rejected(self):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.own_messages_url,
            {"content": "    "},
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("content", response.data)

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_a
            ).exists()
        )

    def test_message_over_maximum_length_is_rejected(self):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.own_messages_url,
            {"content": "x" * 10001},
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("content", response.data)

    def test_creating_message_updates_conversation_timestamp(self):
        self.authenticate_as_user_a()

        previous_timestamp = self.conversation_a.updated_at

        response = self.client.post(
            self.own_messages_url,
            {"content": "A new message"},
            format="json",
        )

        self.assertEqual(response.status_code, 201)

        self.conversation_a.refresh_from_db()

        self.assertGreater(
            self.conversation_a.updated_at,
            previous_timestamp,
        )

class MessageSessionCSRFTests(TestCase):
    """
    Tests message creation through a real login session with CSRF checks.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="message_session_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="Session test chat",
        )

    def setUp(self):
        self.client = APIClient(enforce_csrf_checks=True)

        self.csrf_url = reverse("accounts:csrf")
        self.login_url = reverse("accounts:login")

        self.messages_url = reverse(
            "conversation-messages",
            args=[self.conversation.id],
        )

    def test_message_post_requires_csrf_for_session_user(self):
        # Obtain a CSRF cookie.
        csrf_response = self.client.get(self.csrf_url)

        self.assertEqual(csrf_response.status_code, 200)

        initial_token = self.client.cookies["csrftoken"].value

        # Log in using the real login endpoint.
        login_response = self.client.post(
            self.login_url,
            {
                "username": "message_session_user",
                "password": "SecurePass@123",
            },
            format="json",
            HTTP_X_CSRFTOKEN=initial_token,
        )

        self.assertEqual(login_response.status_code, 200)

        # Without the CSRF header, the message must not be created.
        rejected_response = self.client.post(
            self.messages_url,
            {"content": "Missing CSRF"},
            format="json",
        )

        self.assertEqual(rejected_response.status_code, 403)

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation,
                content="Missing CSRF",
            ).exists()
        )

        # Login rotates the CSRF token. Use the current cookie value.
        current_token = self.client.cookies["csrftoken"].value

        accepted_response = self.client.post(
            self.messages_url,
            {"content": "Valid CSRF"},
            format="json",
            HTTP_X_CSRFTOKEN=current_token,
        )

        self.assertEqual(accepted_response.status_code, 201)

        self.assertTrue(
            Message.objects.filter(
                conversation=self.conversation,
                role=Message.Role.USER,
                content="Valid CSRF",
            ).exists()
        )
class GenerateReplyAPITests(TestCase):
    """
    Tests reply generation without making real provider calls.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="reply_user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="reply_user_b",
            password="SecurePass@123",
        )

        cls.conversation_a = Conversation.objects.create(
            user=cls.user_a,
            title="User A chat",
        )

        cls.conversation_b = Conversation.objects.create(
            user=cls.user_b,
            title="User B private chat",
        )

        cls.user_message = Message.objects.create(
            conversation=cls.conversation_a,
            role=Message.Role.USER,
            content="What is LangGraph?",
        )

        cls.other_user_message = Message.objects.create(
            conversation=cls.conversation_b,
            role=Message.Role.USER,
            content="Private question",
        )

    def setUp(self):
        self.client = APIClient()

        self.own_url = reverse(
            "conversation-generate-reply",
            args=[self.conversation_a.id],
        )

        self.other_url = reverse(
            "conversation-generate-reply",
            args=[self.conversation_b.id],
        )

    def authenticate_as_user_a(self):
        self.client.force_authenticate(user=self.user_a)

    @patch("chat.views.build_reply")
    @patch("chat.views.build_conversation_history")
    def test_history_failure_marks_run_failed(
        self,
        mock_build_history,
        mock_generate,
    ):
        self.authenticate_as_user_a()

        mock_build_history.side_effect = RuntimeError(
            "History selection failed"
        )

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 500)

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(
            run.status,
            GenerationRun.Status.FAILED,
        )

        self.assertEqual(
            run.error_code,
            "generation_error",
        )

        self.assertIsNotNone(run.finished_at)
        self.assertIsNotNone(run.duration_ms)

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_a,
                role=Message.Role.ASSISTANT,
            ).exists()
        )

        mock_generate.assert_not_called()

    @patch("chat.views.build_reply")
    def test_generates_and_saves_assistant_reply(self, mock_generate):
        self.authenticate_as_user_a()

        mock_generate.return_value = {
            "content": "LangGraph manages stateful workflows.",
            "answer_status": "",
            "source_chunk_ids": [],
        }

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.data["status"], "completed")
        self.assertFalse(response.data["reused"])

        assistant_data = response.data["assistant_message"]

        self.assertEqual(
            assistant_data["role"],
            Message.Role.ASSISTANT,
        )

        self.assertEqual(
            assistant_data["content"],
            "LangGraph manages stateful workflows.",
        )

        assistant_message = Message.objects.get(
            id=assistant_data["id"]
        )

        self.assertEqual(
            assistant_message.conversation_id,
            self.conversation_a.id,
        )

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )
        self.assertIsNotNone(run.started_at)
        self.assertIsNotNone(run.finished_at)
        self.assertIsNotNone(run.duration_ms)
        self.assertGreaterEqual(run.duration_ms, 0)

        self.assertEqual(
            run.status,
            GenerationRun.Status.COMPLETED,
        )

        self.assertEqual(
            run.assistant_message_id,
            assistant_message.id,
        )

        mock_generate.assert_called_once_with(
            conversation=self.conversation_a,
            user=self.user_a,
            question="What is LangGraph?",
            history=[
                {
                    "role": "user",
                    "content": "What is LangGraph?",
                }
            ],
            mode="auto",
            travel_details={},
        )

    @patch("chat.views.build_reply")
    def test_user_cannot_generate_in_another_users_conversation(
        self,
        mock_generate,
    ):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.other_url,
            {"message_id": self.other_user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 404)
        mock_generate.assert_not_called()

    @patch("chat.views.build_reply")
    def test_message_from_another_conversation_is_rejected(
        self,
        mock_generate,
    ):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.own_url,
            {"message_id": self.other_user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 404)
        mock_generate.assert_not_called()

    @patch("chat.views.build_reply")
    def test_assistant_message_cannot_be_used_as_trigger(
        self,
        mock_generate,
    ):
        self.authenticate_as_user_a()

        assistant_message = Message.objects.create(
            conversation=self.conversation_a,
            role=Message.Role.ASSISTANT,
            content="An existing reply.",
        )

        response = self.client.post(
            self.own_url,
            {"message_id": assistant_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 404)
        mock_generate.assert_not_called()

    @patch("chat.views.build_reply")
    def test_provider_failure_does_not_create_assistant_message(
        self, mock_generate
    ):
        self.authenticate_as_user_a()

        mock_generate.side_effect = LLMServiceError(
            "Provider unavailable"
        )

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 503)

        self.assertTrue(
            Message.objects.filter(id=self.user_message.id).exists()
        )

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_a,
                role=Message.Role.ASSISTANT,
            ).exists()
        )

    @patch("chat.views.build_reply")
    def test_unauthenticated_request_is_rejected(self, mock_generate):
        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 403)
        mock_generate.assert_not_called()

    @patch("chat.views.build_reply")
    def test_completed_request_reuses_existing_reply(self, mock_generate):
        self.authenticate_as_user_a()

        mock_generate.return_value = {
            "content": "A generated reply.",
            "answer_status": "",
            "source_chunk_ids": [],
        }

        first_response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        second_response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(first_response.status_code, 201)
        self.assertEqual(second_response.status_code, 200)

        self.assertFalse(first_response.data["reused"])
        self.assertTrue(second_response.data["reused"])

        self.assertEqual(
            first_response.data["assistant_message"]["id"],
            second_response.data["assistant_message"]["id"],
        )

        self.assertEqual(
            Message.objects.filter(
                conversation=self.conversation_a,
                role=Message.Role.ASSISTANT,
            ).count(),
            1,
        )

        # The second request must not call the provider again.
        self.assertEqual(mock_generate.call_count, 1)

    @patch("chat.views.build_reply")
    def test_processing_run_returns_conflict(self, mock_generate):
        self.authenticate_as_user_a()

        GenerationRun.objects.create(
            input_message=self.user_message,
            status=GenerationRun.Status.PROCESSING,
        )

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 409)
        self.assertEqual(response.data["status"], "processing")

        mock_generate.assert_not_called()

    @patch("chat.views.build_reply")
    def test_failed_run_can_be_retried(self, mock_generate):
        self.authenticate_as_user_a()

        mock_generate.side_effect = [
            LLMServiceError("Provider unavailable"),
            {
                "content": "Reply after retry.",
                "answer_status": "",
                "source_chunk_ids": [],
            },
        ]

        first_response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(first_response.status_code, 503)

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(
            run.status,
            GenerationRun.Status.FAILED,
        )

        self.assertEqual(run.attempts, 1)
        self.assertEqual(run.error_code, "provider_error")

        second_response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(second_response.status_code, 201)

        run.refresh_from_db()
        self.assertIsNotNone(run.finished_at)
        self.assertIsNotNone(run.duration_ms)
        self.assertGreaterEqual(run.duration_ms, 0)

        self.assertEqual(
            run.status,
            GenerationRun.Status.COMPLETED,
        )

        self.assertEqual(run.attempts, 2)
        self.assertEqual(run.error_code, "")

        self.assertEqual(
            second_response.data["assistant_message"]["content"],
            "Reply after retry.",
        )

        self.assertEqual(mock_generate.call_count, 2)

    @patch("chat.views.build_reply")
    def test_completed_run_without_reply_returns_conflict(
        self,
        mock_generate,
    ):
        self.authenticate_as_user_a()

        GenerationRun.objects.create(
            input_message=self.user_message,
            status=GenerationRun.Status.COMPLETED,
            assistant_message=None,
        )

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 409)
        mock_generate.assert_not_called()

    @patch("chat.views.build_reply")
    def test_unexpected_llm_error_marks_run_failed(
        self, mock_generate
    ):
        self.authenticate_as_user_a()

        mock_generate.side_effect = RuntimeError(
            "Unexpected generation error"
        )

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 500)

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(
            run.status,
            GenerationRun.Status.FAILED,
        )

        self.assertEqual(
            run.error_code,
            "generation_error",
        )

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_a,
                role=Message.Role.ASSISTANT,
            ).exists()
        )

    @patch("chat.views.build_reply")
    @patch("chat.views.build_conversation_history")
    def test_history_failure_can_be_retried(
        self,
        mock_build_history,
        mock_generate,
    ):
        self.authenticate_as_user_a()

        mock_build_history.side_effect = [
            RuntimeError("Temporary history error"),
            [
                {
                    "role": "user",
                    "content": "What is LangGraph?",
                }
            ],
        ]

        mock_generate.return_value = {
            "content": "A successful reply.",
            "answer_status": "",
            "source_chunk_ids": [],
        }

        first_response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(first_response.status_code, 500)

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(
            run.status,
            GenerationRun.Status.FAILED,
        )

        self.assertEqual(run.attempts, 1)

        second_response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(second_response.status_code, 201)

        run.refresh_from_db()

        self.assertEqual(
            run.status,
            GenerationRun.Status.COMPLETED,
        )

        self.assertEqual(run.attempts, 2)

        self.assertEqual(
            second_response.data["assistant_message"]["content"],
            "A successful reply.",
        )

        # The provider is called only during the successful second attempt.
        mock_generate.assert_called_once()

    @patch("chat.views.build_reply")
    def test_stale_attempt_does_not_save_reply(self, mock_generate):
        self.authenticate_as_user_a()

        def simulate_stale_attempt(**kwargs):
            """
            Simulate the run moving to attempt 2 while the provider
            response for attempt 1 is still being generated.
            """

            run = GenerationRun.objects.get(
                input_message=self.user_message
            )

            run.attempts = 2
            run.save(update_fields=["attempts", "updated_at"])

            return {
                "content": "Reply from the old attempt.",
                "answer_status": "",
                "source_chunk_ids": [],
            }

        mock_generate.side_effect = simulate_stale_attempt

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 409)

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(run.attempts, 2)

        self.assertEqual(
            run.status,
            GenerationRun.Status.PROCESSING,
        )

        self.assertIsNone(run.assistant_message)

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_a,
                role=Message.Role.ASSISTANT,
                content="Reply from the old attempt.",
            ).exists()
        )

        mock_generate.assert_called_once()

    @patch("chat.views.build_reply")
    def test_non_processing_run_does_not_save_reply(
        self,
        mock_generate,
    ):
        self.authenticate_as_user_a()

        def simulate_run_failure(**kwargs):
            """
            Simulate the run being marked failed before the provider
            call returns.
            """

            run = GenerationRun.objects.get(
                input_message=self.user_message
            )

            run.status = GenerationRun.Status.FAILED
            run.error_code = "generation_error"

            run.save(
                update_fields=[
                    "status",
                    "error_code",
                    "updated_at",
                ]
            )

            return {
                "content": "A response that should not be saved.",
                "answer_status": "",
                "source_chunk_ids": [],
            }

        mock_generate.side_effect = simulate_run_failure

        response = self.client.post(
            self.own_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 409)

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(
            run.status,
            GenerationRun.Status.FAILED,
        )

        self.assertIsNone(run.assistant_message)

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation_a,
                role=Message.Role.ASSISTANT,
                content="A response that should not be saved.",
            ).exists()
        )

        mock_generate.assert_called_once()


class GenerationRunDetailAPITests(TestCase):
    """
    Tests run-status visibility and response data.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="run_user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="run_user_b",
            password="SecurePass@123",
        )

        cls.conversation_a = Conversation.objects.create(
            user=cls.user_a,
            title="User A conversation",
        )

        cls.conversation_b = Conversation.objects.create(
            user=cls.user_b,
            title="User B conversation",
        )

        cls.input_a = Message.objects.create(
            conversation=cls.conversation_a,
            role=Message.Role.USER,
            content="What is RAG?",
        )

        cls.input_b = Message.objects.create(
            conversation=cls.conversation_b,
            role=Message.Role.USER,
            content="Private question",
        )

        cls.assistant_a = Message.objects.create(
            conversation=cls.conversation_a,
            role=Message.Role.ASSISTANT,
            content="RAG combines retrieval and generation.",
        )

        cls.run_a = GenerationRun.objects.create(
            input_message=cls.input_a,
            assistant_message=cls.assistant_a,
            status=GenerationRun.Status.COMPLETED,
            attempts=1,
            duration_ms=1250,
        )

        cls.run_b = GenerationRun.objects.create(
            input_message=cls.input_b,
            status=GenerationRun.Status.PROCESSING,
        )

    def setUp(self):
        self.client = APIClient()

        self.own_url = reverse(
            "generation-run-detail",
            args=[self.run_a.id],
        )

        self.other_url = reverse(
            "generation-run-detail",
            args=[self.run_b.id],
        )

    def test_unauthenticated_user_cannot_retrieve_run(self):
        response = self.client.get(self.own_url)

        self.assertEqual(response.status_code, 403)

    def test_user_can_retrieve_own_run(self):
        self.client.force_authenticate(user=self.user_a)

        response = self.client.get(self.own_url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["id"], self.run_a.id)
        self.assertEqual(
            response.data["input_message_id"],
            self.input_a.id,
        )
        self.assertEqual(
            response.data["status"],
            GenerationRun.Status.COMPLETED,
        )
        self.assertEqual(response.data["attempts"], 1)
        self.assertEqual(response.data["duration_ms"], 1250)

        self.assertEqual(
            response.data["assistant_message"]["id"],
            self.assistant_a.id,
        )

    def test_user_cannot_retrieve_another_users_run(self):
        self.client.force_authenticate(user=self.user_a)

        response = self.client.get(self.other_url)

        self.assertEqual(response.status_code, 404)

    def test_status_endpoint_does_not_allow_update(self):
        self.client.force_authenticate(user=self.user_a)

        response = self.client.patch(
            self.own_url,
            {"status": "failed"},
            format="json",
        )

        self.assertEqual(response.status_code, 405)

        self.run_a.refresh_from_db()

        self.assertEqual(
            self.run_a.status,
            GenerationRun.Status.COMPLETED,
        )

    def test_processing_run_has_no_assistant_message(self):
        self.client.force_authenticate(user=self.user_b)

        response = self.client.get(self.other_url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.data["status"],
            GenerationRun.Status.PROCESSING,
        )
        self.assertIsNone(response.data["assistant_message"])
        self.assertIsNone(response.data["finished_at"])
        self.assertIsNone(response.data["duration_ms"])

class ConversationHistoryTests(TestCase):
    """
    Tests bounded history selection for LLM calls.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="history_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="History test conversation",
        )

    def create_message(self, role, content):
        return Message.objects.create(
            conversation=self.conversation,
            role=role,
            content=content,
        )

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=20,
        CHAT_HISTORY_MAX_CHARS=30000,
    )
    def test_history_is_returned_in_chronological_order(self):
        self.create_message(
            Message.Role.USER,
            "First question",
        )

        self.create_message(
            Message.Role.ASSISTANT,
            "First answer",
        )

        current = self.create_message(
            Message.Role.USER,
            "Second question",
        )

        history = build_conversation_history(current)

        self.assertEqual(
            history,
            [
                {
                    "role": "user",
                    "content": "First question",
                },
                {
                    "role": "assistant",
                    "content": "First answer",
                },
                {
                    "role": "user",
                    "content": "Second question",
                },
            ],
        )

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=2,
        CHAT_HISTORY_MAX_CHARS=30000,
    )
    def test_history_respects_message_count_limit(self):
        self.create_message(
            Message.Role.USER,
            "Older question",
        )

        self.create_message(
            Message.Role.ASSISTANT,
            "Recent answer",
        )

        current = self.create_message(
            Message.Role.USER,
            "Current question",
        )

        history = build_conversation_history(current)

        self.assertEqual(len(history), 2)

        self.assertEqual(
            [item["content"] for item in history],
            [
                "Recent answer",
                "Current question",
            ],
        )

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=20,
        CHAT_HISTORY_MAX_CHARS=10000,
    )
    def test_history_stops_when_character_budget_is_exceeded(self):
        self.create_message(
            Message.Role.USER,
            "Older message",
        )

        self.create_message(
            Message.Role.ASSISTANT,
            "a" * 9000,
        )

        current = self.create_message(
            Message.Role.USER,
            "b" * 2000,
        )

        history = build_conversation_history(current)

        # The current message fits. The immediately preceding message
        # would exceed the remaining budget, so selection stops there.
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["content"], "b" * 2000)

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=0,
        CHAT_HISTORY_MAX_CHARS=30000,
    )
    def test_invalid_message_limit_raises_configuration_error(self):
        current = self.create_message(
            Message.Role.USER,
            "Hello",
        )

        with self.assertRaises(ImproperlyConfigured):
            build_conversation_history(current)

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=20,
        CHAT_HISTORY_MAX_CHARS=9999,
    )
    def test_character_budget_below_message_limit_is_rejected(self):
        current = self.create_message(
            Message.Role.USER,
            "Hello",
        )

        with self.assertRaises(ImproperlyConfigured):
            build_conversation_history(current)

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=20,
        CHAT_HISTORY_MAX_CHARS=30000,
    )
    def test_messages_after_selected_message_are_excluded(self):
        selected = self.create_message(
            Message.Role.USER,
            "Selected question",
        )

        self.create_message(
            Message.Role.ASSISTANT,
            "A later answer",
        )

        history = build_conversation_history(selected)

        self.assertEqual(
            history,
            [
                {
                    "role": "user",
                    "content": "Selected question",
                }
            ],
        )

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=20,
        CHAT_HISTORY_MAX_CHARS=30000,
    )
    def test_messages_from_other_conversations_are_excluded(self):
        other_conversation = Conversation.objects.create(
            user=self.user,
            title="Other conversation",
        )

        Message.objects.create(
            conversation=other_conversation,
            role=Message.Role.USER,
            content="Other conversation message",
        )

        current = self.create_message(
            Message.Role.USER,
            "Current conversation message",
        )

        history = build_conversation_history(current)

        self.assertEqual(len(history), 1)

        self.assertEqual(
            history[0]["content"],
            "Current conversation message",
        )

    @override_settings(
        CHAT_HISTORY_MAX_MESSAGES=1,
        CHAT_HISTORY_MAX_CHARS=10000,
    )
    def test_current_message_is_included_at_character_limit(self):
        current = self.create_message(
            Message.Role.USER,
            "x" * 10000,
        )

        history = build_conversation_history(current)

        self.assertEqual(len(history), 1)
        self.assertEqual(history[0]["content"], "x" * 10000)

class GenerationRunFailureServiceTests(TestCase):
    """
    Tests the helper that marks a generation attempt as failed.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="run_failure_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="Failure service test",
        )

        cls.message = Message.objects.create(
            conversation=cls.conversation,
            role=Message.Role.USER,
            content="Hello",
        )

    def test_matching_attempt_is_marked_failed(self):
        run = GenerationRun.objects.create(
            input_message=self.message,
            status=GenerationRun.Status.PROCESSING,
            attempts=2,
        )

        updated = mark_run_failed(
            run_id=run.id,
            attempt=2,
            error_code="generation_error",
        )

        self.assertTrue(updated)

        run.refresh_from_db()

        self.assertEqual(
            run.status,
            GenerationRun.Status.FAILED,
        )

        self.assertEqual(
            run.error_code,
            "generation_error",
        )

        self.assertIsNotNone(run.finished_at)
        self.assertIsNotNone(run.duration_ms)

    def test_old_attempt_does_not_change_current_attempt(self):
        run = GenerationRun.objects.create(
            input_message=self.message,
            status=GenerationRun.Status.PROCESSING,
            attempts=2,
        )

        updated = mark_run_failed(
            run_id=run.id,
            attempt=1,
            error_code="generation_error",
        )

        self.assertFalse(updated)

        run.refresh_from_db()

        self.assertEqual(
            run.status,
            GenerationRun.Status.PROCESSING,
        )

        self.assertEqual(run.attempts, 2)
        self.assertEqual(run.error_code, "")

    def test_completed_run_is_not_marked_failed(self):
        run = GenerationRun.objects.create(
            input_message=self.message,
            status=GenerationRun.Status.COMPLETED,
            attempts=1,
        )

        updated = mark_run_failed(
            run_id=run.id,
            attempt=1,
            error_code="generation_error",
        )

        self.assertFalse(updated)

        run.refresh_from_db()

        self.assertEqual(
            run.status,
            GenerationRun.Status.COMPLETED,
        )

class TimingServiceTests(TestCase):
    """
    Tests that timing is logged on success and failure.
    """

    def test_successful_stage_is_logged(self):
        with self.assertLogs(
            "agentsphere.timing",
            level=logging.INFO,
        ) as captured:
            with measure_stage(
                stage="history",
                run_id=10,
                attempt=1,
            ):
                pass

        self.assertEqual(len(captured.output), 1)

        log_entry = captured.output[0]

        self.assertIn("run_id=10", log_entry)
        self.assertIn("attempt=1", log_entry)
        self.assertIn("stage=history", log_entry)
        self.assertIn("outcome=success", log_entry)
        self.assertIn("duration_ms=", log_entry)

    def test_failed_stage_is_logged_and_exception_is_reraised(self):
        with self.assertLogs(
            "agentsphere.timing",
            level=logging.INFO,
        ) as captured:
            with self.assertRaises(RuntimeError):
                with measure_stage(
                    stage="provider",
                    run_id=10,
                    attempt=2,
                ):
                    raise RuntimeError("Simulated failure")

        self.assertEqual(len(captured.output), 1)

        log_entry = captured.output[0]

        self.assertIn("run_id=10", log_entry)
        self.assertIn("attempt=2", log_entry)
        self.assertIn("stage=provider", log_entry)
        self.assertIn("outcome=error", log_entry)

        # The exception text should not be included by this helper.
        self.assertNotIn("Simulated failure", log_entry)

class ConversationDocumentSelectionTests(TestCase):
    """
    Tests selecting documents for conversations.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="selection_user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="selection_user_b",
            password="SecurePass@123",
        )

        cls.conversation_a = Conversation.objects.create(
            user=cls.user_a,
            title="User A conversation",
        )

        cls.conversation_b = Conversation.objects.create(
            user=cls.user_b,
            title="User B conversation",
        )

        cls.ready_document_a = Document.objects.create(
            user=cls.user_a,
            file="documents/ready_a.txt",
            original_filename="ready_a.txt",
            status=Document.Status.READY,
        )

        cls.second_ready_document_a = Document.objects.create(
            user=cls.user_a,
            file="documents/ready_a_2.txt",
            original_filename="ready_a_2.txt",
            status=Document.Status.READY,
        )

        cls.unready_document_a = Document.objects.create(
            user=cls.user_a,
            file="documents/unready_a.txt",
            original_filename="unready_a.txt",
            status=Document.Status.UPLOADED,
        )

        cls.document_b = Document.objects.create(
            user=cls.user_b,
            file="documents/ready_b.txt",
            original_filename="ready_b.txt",
            status=Document.Status.READY,
        )

    def setUp(self):
        self.client = APIClient()

        self.own_url = reverse(
            "conversation-documents",
            args=[self.conversation_a.id],
        )

        self.other_url = reverse(
            "conversation-documents",
            args=[self.conversation_b.id],
        )

    def authenticate_as_user_a(self):
        self.client.force_authenticate(user=self.user_a)

    def test_user_can_select_owned_ready_documents(self):
        self.authenticate_as_user_a()

        response = self.client.put(
            self.own_url,
            {
                "document_ids": [
                    self.ready_document_a.id,
                    self.second_ready_document_a.id,
                ]
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        selected_ids = set(
            self.conversation_a.documents.values_list(
                "id",
                flat=True,
            )
        )

        self.assertEqual(
            selected_ids,
            {
                self.ready_document_a.id,
                self.second_ready_document_a.id,
            },
        )

    def test_user_can_list_selected_documents(self):
        self.conversation_a.documents.add(self.ready_document_a)

        self.authenticate_as_user_a()

        response = self.client.get(self.own_url)

        self.assertEqual(response.status_code, 200)

        returned_ids = [
            item["id"]
            for item in response.data["documents"]
        ]

        self.assertEqual(
            returned_ids,
            [self.ready_document_a.id],
        )

    def test_user_can_clear_selection(self):
        self.conversation_a.documents.add(self.ready_document_a)

        self.authenticate_as_user_a()

        response = self.client.put(
            self.own_url,
            {"document_ids": []},
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.assertFalse(
            self.conversation_a.documents.exists()
        )

    def test_other_users_document_is_rejected(self):
        self.authenticate_as_user_a()

        response = self.client.put(
            self.own_url,
            {"document_ids": [self.document_b.id]},
            format="json",
        )

        self.assertEqual(response.status_code, 400)

        self.assertFalse(
            self.conversation_a.documents.exists()
        )

    def test_unready_document_is_rejected(self):
        self.authenticate_as_user_a()

        response = self.client.put(
            self.own_url,
            {"document_ids": [self.unready_document_a.id]},
            format="json",
        )

        self.assertEqual(response.status_code, 400)

    def test_invalid_selection_does_not_replace_existing_selection(self):
        self.conversation_a.documents.add(self.ready_document_a)

        self.authenticate_as_user_a()

        response = self.client.put(
            self.own_url,
            {
                "document_ids": [
                    self.second_ready_document_a.id,
                    self.document_b.id,
                ]
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)

        selected_ids = list(
            self.conversation_a.documents.values_list(
                "id",
                flat=True,
            )
        )

        self.assertEqual(
            selected_ids,
            [self.ready_document_a.id],
        )

    def test_duplicate_document_ids_are_rejected(self):
        self.authenticate_as_user_a()

        response = self.client.put(
            self.own_url,
            {
                "document_ids": [
                    self.ready_document_a.id,
                    self.ready_document_a.id,
                ]
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("document_ids", response.data)

    def test_user_cannot_modify_another_users_conversation(self):
        self.authenticate_as_user_a()

        response = self.client.put(
            self.other_url,
            {"document_ids": [self.ready_document_a.id]},
            format="json",
        )

        self.assertEqual(response.status_code, 404)

    def test_get_filters_an_invalid_cross_owner_association(self):
        # Simulate an invalid association created outside this API.
        self.conversation_a.documents.add(self.document_b)

        self.authenticate_as_user_a()

        response = self.client.get(self.own_url)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["documents"], [])

    def test_unauthenticated_user_cannot_view_selection(self):
        response = self.client.get(self.own_url)

        self.assertEqual(response.status_code, 403)

class ConversationReplyServiceTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="reply_service_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="Document chat",
        )

        cls.document = Document.objects.create(
            user=cls.user,
            file="documents/policy.txt",
            original_filename="policy.txt",
            status=Document.Status.READY,
        )

    @patch("chat.services.reply.generate_assistant_reply")
    def test_no_selected_documents_uses_normal_chat(
        self,
        mock_chat,
    ):
        mock_chat.return_value = "Hello!"

        history = [
            {
                "role": "user",
                "content": "Hi",
            }
        ]

        result = build_reply(
            conversation=self.conversation,
            user=self.user,
            question="Hi",
            history=history,
        )

        self.assertEqual(result["content"], "Hello!")
        self.assertEqual(result["answer_status"], "")
        self.assertEqual(result["source_chunk_ids"], [])

        mock_chat.assert_called_once()
        args, kwargs = mock_chat.call_args
        actual_history = kwargs["history"] if "history" in kwargs else args[0]
        self.assertEqual(actual_history, history)


    @patch("chat.services.reply.generate_grounded_answer")
    @patch("chat.services.reply.search_document_chunks")
    def test_selected_document_uses_grounded_reply(
        self,
        mock_search,
        mock_answer,
    ):
        self.conversation.documents.add(self.document)

        mock_search.return_value = [
            {
                "chunk_id": 10,
                "document_id": self.document.id,
                "filename": "policy.txt",
                "page_number": None,
                "chunk_index": 0,
                "text": "The hotel limit is INR 5,000.",
                "cosine_distance": 0.2,
            }
        ]

        mock_answer.return_value = {
            "status": "answered",
            "answer": "The hotel limit is INR 5,000.",
            "sources": [
                {
                    "chunk_id": 10,
                }
            ],
        }

        result = build_reply(
            conversation=self.conversation,
            user=self.user,
            question="What is the hotel limit?",
            history=[],
        )

        self.assertEqual(
            result["content"],
            "The hotel limit is INR 5,000.",
        )

        self.assertEqual(
            result["answer_status"],
            "answered",
        )

        self.assertEqual(
            result["source_chunk_ids"],
            [10],
        )

        mock_search.assert_called_once()
        mock_answer.assert_called_once()

class ConversationRAGIntegrationTests(TestCase):
    """
    Tests grounded replies through the conversation generation API.

    The reply service is mocked. Message, run, and citation records
    are stored in the test database.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user = get_user_model().objects.create_user(
            username="rag_chat_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="Travel policy chat",
        )

        cls.document = Document.objects.create(
            user=cls.user,
            file="documents/travel_policy.txt",
            original_filename="travel_policy.txt",
            status=Document.Status.READY,
        )

        cls.conversation.documents.add(cls.document)

        cls.chunk = DocumentChunk.objects.create(
            document=cls.document,
            chunk_index=0,
            page_number=None,
            text=(
                "Employees may claim hotel costs up to "
                "INR 5,000 per night."
            ),
            embedding=[0.1] * 384,
            embedding_model=settings.EMBEDDING_MODEL_NAME,
        )

        cls.user_message = Message.objects.create(
            conversation=cls.conversation,
            role=Message.Role.USER,
            content="What is the hotel limit?",
        )

    def setUp(self):
        self.client = APIClient()

        self.client.force_authenticate(user=self.user)

        self.generate_url = reverse(
            "conversation-generate-reply",
            args=[self.conversation.id],
        )

        self.messages_url = reverse(
            "conversation-messages",
            args=[self.conversation.id],
        )

    @patch("chat.views.build_reply")
    def test_grounded_reply_and_citation_are_saved(
        self,
        mock_build_reply,
    ):
        mock_build_reply.return_value = {
            "content": "The hotel limit is INR 5,000 per night.",
            "answer_status": "answered",
            "source_chunk_ids": [self.chunk.id],
        }

        response = self.client.post(
            self.generate_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.data["status"], "completed")

        assistant_data = response.data["assistant_message"]

        self.assertEqual(
            assistant_data["role"],
            Message.Role.ASSISTANT,
        )

        self.assertEqual(
            assistant_data["answer_status"],
            "answered",
        )

        self.assertEqual(
            assistant_data["citations"][0]["chunk_id"],
            self.chunk.id,
        )

        self.assertEqual(
            assistant_data["citations"][0]["filename"],
            "travel_policy.txt",
        )

        assistant_message = Message.objects.get(
            id=assistant_data["id"]
        )

        self.assertTrue(
            MessageCitation.objects.filter(
                message=assistant_message,
                chunk=self.chunk,
            ).exists()
        )

        # Reopen the conversation and verify that the citation
        # is returned from the database.
        history_response = self.client.get(self.messages_url)

        self.assertEqual(history_response.status_code, 200)

        saved_assistant = next(
            item
            for item in history_response.data
            if item["id"] == assistant_message.id
        )

        self.assertEqual(
            saved_assistant["citations"][0]["chunk_id"],
            self.chunk.id,
        )

        self.assertIn(
            "INR 5,000",
            saved_assistant["citations"][0]["excerpt"],
        )

    @patch("chat.views.build_reply")
    def test_repeated_request_reuses_grounded_reply(
        self,
        mock_build_reply,
    ):
        mock_build_reply.return_value = {
            "content": "The hotel limit is INR 5,000 per night.",
            "answer_status": "answered",
            "source_chunk_ids": [self.chunk.id],
        }

        first_response = self.client.post(
            self.generate_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        second_response = self.client.post(
            self.generate_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(first_response.status_code, 201)
        self.assertEqual(second_response.status_code, 200)

        self.assertFalse(first_response.data["reused"])
        self.assertTrue(second_response.data["reused"])

        self.assertEqual(
            first_response.data["assistant_message"]["id"],
            second_response.data["assistant_message"]["id"],
        )

        self.assertEqual(mock_build_reply.call_count, 1)

        self.assertEqual(
            MessageCitation.objects.filter(
                message_id=first_response.data[
                    "assistant_message"
                ]["id"]
            ).count(),
            1,
        )

    @patch("chat.views.build_reply")
    def test_deselected_source_is_rejected(
        self,
        mock_build_reply,
    ):
        def remove_selection(**kwargs):
            # Simulate the document being deselected while generation
            # is in progress.
            self.conversation.documents.clear()

            return {
                "content": "The hotel limit is INR 5,000 per night.",
                "answer_status": "answered",
                "source_chunk_ids": [self.chunk.id],
            }

        mock_build_reply.side_effect = remove_selection

        response = self.client.post(
            self.generate_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 409)

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(
            run.status,
            GenerationRun.Status.FAILED,
        )

        self.assertEqual(
            run.error_code,
            "sources_changed",
        )

        self.assertFalse(
            Message.objects.filter(
                conversation=self.conversation,
                role=Message.Role.ASSISTANT,
            ).exists()
        )

    @patch("chat.views.build_reply")
    def test_insufficient_evidence_is_saved_without_citations(
        self,
        mock_build_reply,
    ):
        mock_build_reply.return_value = {
            "content": (
                "The selected documents do not provide enough "
                "information to answer this question."
            ),
            "answer_status": "insufficient_evidence",
            "source_chunk_ids": [],
        }

        response = self.client.post(
            self.generate_url,
            {"message_id": self.user_message.id},
            format="json",
        )

        self.assertEqual(response.status_code, 201)

        assistant_data = response.data["assistant_message"]

        self.assertEqual(
            assistant_data["answer_status"],
            "insufficient_evidence",
        )

        self.assertEqual(
            assistant_data["citations"],
            [],
        )

class ContextualizeQuestionTests(TestCase):
    def test_first_message_does_not_call_groq(self):
        question = "What is the hotel limit?"

        with patch("chat.services.contextualize.Groq") as mock_groq:
            result = make_standalone_question(
                question=question,
                history=[
                    {
                        "role": "user",
                        "content": question,
                    }
                ],
            )

        self.assertEqual(result, question)
        mock_groq.assert_not_called()

    @patch("chat.services.reply.generate_grounded_answer")
    @patch("chat.services.reply.search_document_chunks")
    @patch("chat.services.reply.make_standalone_question")
    def test_document_search_uses_rewritten_question(
        self,
        mock_rewrite,
        mock_search,
        mock_answer,
    ):
        user = User.objects.create_user(
            username="followup_test_user",
            password="SecurePass@123",
        )

        conversation = Conversation.objects.create(
            user=user,
            title="Policy chat",
        )

        document = Document.objects.create(
            user=user,
            file="documents/policy.txt",
            original_filename="policy.txt",
            status=Document.Status.READY,
        )

        conversation.documents.add(document)

        mock_rewrite.return_value = (
            "Does hotel reimbursement require a receipt?"
        )

        mock_search.return_value = []

        mock_answer.return_value = {
            "status": "insufficient_evidence",
            "answer": "Not enough evidence.",
            "sources": [],
        }

        build_reply(
            conversation=conversation,
            user=user,
            question="Does that require a receipt?",
            history=[
                {
                    "role": "user",
                    "content": "What is the hotel limit?",
                },
                {
                    "role": "assistant",
                    "content": "INR 5,000 per night.",
                },
                {
                    "role": "user",
                    "content": "Does that require a receipt?",
                },
            ],
        )

        self.assertEqual(
            mock_search.call_args.kwargs["question"],
            "Does hotel reimbursement require a receipt?",
        )

class ReplyGraphTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="graph_test_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="Graph test",
        )

        cls.document = Document.objects.create(
            user=cls.user,
            file="documents/graph_policy.txt",
            original_filename="graph_policy.txt",
            status=Document.Status.READY,
        )
    @patch("chat.graphs.reply_graph.research_question")
    @patch("chat.graphs.reply_graph.generate_assistant_reply")
    def test_explicit_research_mode_routes_to_research(
        self,
        mock_chat,
        mock_research,
    ):
        mock_research.return_value = {
            "query": "What is RAG?",
            "status": "answered",
            "answer": "RAG combines retrieval and generation.",
            "sources": [
                {
                    "title": "RAG source",
                    "url": "https://example.com/rag",
                    "snippet": "A supporting excerpt.",
                }
            ],
        }

        result = build_graph_reply(
            conversation=self.conversation,
            user=self.user,
            question="What is RAG?",
            history=[],
            mode="research",
        )

        self.assertEqual(
            result["content"],
            "RAG combines retrieval and generation.",
        )

        self.assertEqual(
            result["web_sources"][0]["url"],
            "https://example.com/rag",
        )

        mock_research.assert_called_once_with(
            query="What is RAG?",
            max_results=5,
        )

        mock_chat.assert_not_called()

    @patch("chat.graphs.reply_graph.build_reply")
    @patch("chat.graphs.reply_graph.generate_assistant_reply")
    def test_no_documents_routes_to_chat(
        self,
        mock_chat,
        mock_document_reply,
    ):
        mock_chat.return_value = "Hello from normal chat."

        history = [
            {
                "role": "user",
                "content": "Hello",
            }
        ]

        result = build_graph_reply(
            conversation=self.conversation,
            user=self.user,
            question="Hello",
            history=history,
        )

        self.assertEqual(
            result["content"],
            "Hello from normal chat.",
        )

        self.assertEqual(result["answer_status"], "")
        self.assertEqual(result["source_chunk_ids"], [])

        mock_chat.assert_called_once_with(history)
        mock_document_reply.assert_not_called()

    @patch("chat.graphs.reply_graph.build_reply")
    @patch("chat.graphs.reply_graph.generate_assistant_reply")
    def test_selected_document_routes_to_rag(
        self,
        mock_chat,
        mock_document_reply,
    ):
        self.conversation.documents.add(self.document)

        mock_document_reply.return_value = {
            "content": "The hotel limit is INR 5,000.",
            "answer_status": "answered",
            "source_chunk_ids": [10],
        }

        result = build_graph_reply(
            conversation=self.conversation,
            user=self.user,
            question="What is the hotel limit?",
            history=[],
        )

        self.assertEqual(
            result["content"],
            "The hotel limit is INR 5,000.",
        )

        self.assertEqual(
            result["answer_status"],
            "answered",
        )

        mock_chat.assert_not_called()
        mock_document_reply.assert_called_once()

        self.assertEqual(
            mock_document_reply.call_args.kwargs[
                "selected_document_ids"
            ],
            [self.document.id],
        )
@override_settings(TAVILY_API_KEY="test-key")
class WebSearchServiceTests(SimpleTestCase):
    @patch("chat.services.web_search.TavilyClient")
    def test_normalizes_search_results(self, mock_client_class):
        client = mock_client_class.return_value

        client.search.return_value = {
            "results": [
                {
                    "title": "Example source",
                    "url": "https://example.com/article",
                    "content": "A useful snippet.",
                },
                {
                    "title": "Invalid source",
                    "url": "javascript:alert(1)",
                    "content": "Should not be returned.",
                },
            ]
        }

        result = search_web(
            query="What is RAG?",
            max_results=5,
        )

        self.assertEqual(result["query"], "What is RAG?")
        self.assertEqual(len(result["sources"]), 1)

        self.assertEqual(
            result["sources"][0]["url"],
            "https://example.com/article",
        )

        self.assertEqual(
            result["sources"][0]["snippet"],
            "A useful snippet.",
        )

        client.search.assert_called_once_with(
            query="What is RAG?",
            search_depth="basic",
            max_results=5,
            include_answer=False,
            include_raw_content=False,
            timeout=10,
        )

    @patch("chat.services.web_search.TavilyClient")
    def test_provider_failure_raises_controlled_error(
        self,
        mock_client_class,
    ):
        client = mock_client_class.return_value
        client.search.side_effect = RuntimeError("Provider failed")

        with self.assertRaises(WebSearchError):
            search_web(
                query="What is RAG?",
                max_results=5,
            )

    @patch("chat.services.web_search.TavilyClient")
    def test_empty_results_are_returned_as_empty_list(
        self,
        mock_client_class,
    ):
        client = mock_client_class.return_value
        client.search.return_value = {"results": []}

        result = search_web(
            query="An uncommon query",
            max_results=5,
        )

        self.assertEqual(result["sources"], [])


class WebSearchAPITests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="research_user",
            password="SecurePass@123",
        )

    def setUp(self):
        self.client = APIClient()
        self.url = reverse("research-search")

    @patch("chat.views.search_web")
    def test_authenticated_user_can_search(self, mock_search):
        from django.utils import timezone

        self.client.force_authenticate(user=self.user)

        mock_search.return_value = {
            "query": "What is RAG?",
            "retrieved_at": timezone.now(),
            "sources": [
                {
                    "title": "Example source",
                    "url": "https://example.com/article",
                    "snippet": "A useful snippet.",
                }
            ],
        }

        response = self.client.post(
            self.url,
            {
                "query": "What is RAG?",
                "max_results": 3,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.data["sources"]), 1)

        mock_search.assert_called_once_with(
            query="What is RAG?",
            max_results=3,
        )

    @patch("chat.views.search_web")
    def test_unauthenticated_user_cannot_search(self, mock_search):
        response = self.client.post(
            self.url,
            {"query": "What is RAG?"},
            format="json",
        )

        self.assertEqual(response.status_code, 403)
        mock_search.assert_not_called()

    @patch("chat.views.search_web")
    def test_provider_error_returns_503(self, mock_search):
        self.client.force_authenticate(user=self.user)

        mock_search.side_effect = WebSearchError(
            "Provider unavailable"
        )

        response = self.client.post(
            self.url,
            {"query": "What is RAG?"},
            format="json",
        )

        self.assertEqual(response.status_code, 503)

    @patch("chat.views.search_web")
    def test_result_limit_above_five_is_rejected(self, mock_search):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(
            self.url,
            {
                "query": "What is RAG?",
                "max_results": 6,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        mock_search.assert_not_called()

class ResearchServiceTests(SimpleTestCase):
    @patch("chat.services.research.generate_grounded_answer")
    @patch("chat.services.research.search_web")
    def test_research_returns_cited_search_source(
        self,
        mock_search,
        mock_answer,
    ):
        mock_search.return_value = {
            "query": "What is RAG?",
            "retrieved_at": timezone.now(),
            "sources": [
                {
                    "title": "RAG source",
                    "url": "https://example.com/rag",
                    "snippet": "RAG combines retrieval and generation.",
                }
            ],
        }

        mock_answer.return_value = {
            "status": "answered",
            "answer": "RAG combines retrieval and generation.",
            "sources": [
                {
                    "chunk_id": 1,
                }
            ],
        }

        result = research_question(
            query="What is RAG?",
            max_results=3,
        )

        self.assertEqual(result["status"], "answered")

        self.assertEqual(
            result["sources"][0]["url"],
            "https://example.com/rag",
        )

        mock_search.assert_called_once_with(
            query="What is RAG?",
            max_results=3,
        )

    @patch("chat.services.research.generate_grounded_answer")
    @patch("chat.services.research.search_web")
    def test_no_search_results_skips_generation(
        self,
        mock_search,
        mock_answer,
    ):
        mock_search.return_value = {
            "query": "Unknown topic",
            "retrieved_at": timezone.now(),
            "sources": [],
        }

        result = research_question(
            query="Unknown topic",
        )

        self.assertEqual(
            result["status"],
            "insufficient_evidence",
        )

        self.assertEqual(result["sources"], [])
        mock_answer.assert_not_called()

    @patch("chat.services.research.search_web")
    def test_search_failure_becomes_research_error(
        self,
        mock_search,
    ):
        mock_search.side_effect = WebSearchError(
            "Provider unavailable"
        )

        with self.assertRaises(ResearchError):
            research_question(
                query="What is RAG?",
            )

class ResearchAnswerAPITests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="research_answer_user",
            password="SecurePass@123",
        )

    def setUp(self):
        self.client = APIClient()
        self.url = reverse("research-answer")

    @patch("chat.views.research_question")
    def test_authenticated_user_can_request_research(
        self,
        mock_research,
    ):
        self.client.force_authenticate(user=self.user)

        mock_research.return_value = {
            "query": "What is RAG?",
            "retrieved_at": timezone.now(),
            "status": "answered",
            "answer": "RAG combines retrieval and generation.",
            "sources": [
                {
                    "title": "RAG source",
                    "url": "https://example.com/rag",
                    "snippet": "A supporting excerpt.",
                }
            ],
        }

        response = self.client.post(
            self.url,
            {
                "query": "What is RAG?",
                "max_results": 3,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["status"],
            "answered",
        )

        self.assertEqual(
            response.data["sources"][0]["url"],
            "https://example.com/rag",
        )

    @patch("chat.views.research_question")
    def test_unauthenticated_request_is_rejected(
        self,
        mock_research,
    ):
        response = self.client.post(
            self.url,
            {"query": "What is RAG?"},
            format="json",
        )

        self.assertEqual(response.status_code, 403)
        mock_research.assert_not_called()

    @patch("chat.views.research_question")
    def test_research_failure_returns_503(self, mock_research):
        self.client.force_authenticate(user=self.user)

        mock_research.side_effect = ResearchError(
            "Provider unavailable"
        )

        response = self.client.post(
            self.url,
            {"query": "What is RAG?"},
            format="json",
        )

        self.assertEqual(response.status_code, 503)


class ResearchConversationTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="research_chat_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="Research chat",
        )

        cls.user_message = Message.objects.create(
            conversation=cls.conversation,
            role=Message.Role.USER,
            content="What is RAG?",
        )

    def setUp(self):
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)

        self.generate_url = reverse(
            "conversation-generate-reply",
            args=[self.conversation.id],
        )

        self.messages_url = reverse(
            "conversation-messages",
            args=[self.conversation.id],
        )

    @patch("chat.views.build_reply")
    def test_research_sources_are_saved_and_returned(
        self,
        mock_build_reply,
    ):
        mock_build_reply.return_value = {
            "content": "RAG combines retrieval and generation.",
            "answer_status": "answered",
            "source_chunk_ids": [],
            "web_sources": [
                {
                    "title": "RAG source",
                    "url": "https://example.com/rag",
                    "snippet": "A supporting excerpt.",
                }
            ],
        }

        response = self.client.post(
            self.generate_url,
            {
                "message_id": self.user_message.id,
                "mode": "research",
            },
            format="json",
        )

        self.assertEqual(response.status_code, 201)

        assistant_data = response.data["assistant_message"]

        self.assertEqual(
            assistant_data["web_sources"][0]["url"],
            "https://example.com/rag",
        )

        run = GenerationRun.objects.get(
            input_message=self.user_message
        )

        self.assertEqual(
            run.mode,
            GenerationRun.Mode.RESEARCH,
        )

        self.assertTrue(
            MessageWebSource.objects.filter(
                message_id=assistant_data["id"],
                url="https://example.com/rag",
            ).exists()
        )

        history_response = self.client.get(self.messages_url)

        self.assertEqual(history_response.status_code, 200)

        saved_message = next(
            item
            for item in history_response.data
            if item["id"] == assistant_data["id"]
        )

        self.assertEqual(
            saved_message["web_sources"][0]["title"],
            "RAG source",
        )

    @patch("chat.views.build_reply")
    def test_existing_run_cannot_be_reused_with_another_mode(
        self,
        mock_build_reply,
    ):
        GenerationRun.objects.create(
            input_message=self.user_message,
            mode=GenerationRun.Mode.AUTO,
            status=GenerationRun.Status.PROCESSING,
        )

        response = self.client.post(
            self.generate_url,
            {
                "message_id": self.user_message.id,
                "mode": "research",
            },
            format="json",
        )

        self.assertEqual(response.status_code, 409)
        mock_build_reply.assert_not_called()

class TravelPreparationTests(SimpleTestCase):
    def test_missing_fields_are_returned(self):
        result = prepare_trip(
            {
                "destination": "Goa",
                "travelers": 2,
            }
        )

        self.assertEqual(
            result["status"],
            "needs_information",
        )

        self.assertIn("origin", result["missing_fields"])
        self.assertIn("budget", result["missing_fields"])
        self.assertNotIn("destination", result["missing_fields"])

    def test_complete_trip_calculates_budget(self):
        result = prepare_trip(
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": date(2027, 1, 10),
                "end_date": date(2027, 1, 13),
                "travelers": 2,
                "budget": Decimal("30000.00"),
                "currency": "INR",
            }
        )

        self.assertEqual(result["status"], "ready")

        self.assertEqual(
            result["budget_breakdown"]["trip_days"],
            4,
        )

        self.assertEqual(
            result["budget_breakdown"]["nights"],
            3,
        )

        self.assertEqual(
            result["budget_breakdown"]["budget_per_day"],
            "7500.00",
        )

        self.assertEqual(
            result["budget_breakdown"][
                "budget_per_person_per_day"
            ],
            "3750.00",
        )

class TravelPrepareAPITests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="travel_test_user",
            password="SecurePass@123",
        )

    def setUp(self):
        self.client = APIClient()
        self.url = reverse("travel-prepare")

    def test_unauthenticated_request_is_rejected(self):
        response = self.client.post(
            self.url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 403)

    def test_incomplete_trip_returns_missing_fields(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(
            self.url,
            {
                "destination": "Goa",
                "travelers": 2,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["status"],
            "needs_information",
        )

        self.assertIn(
            "origin",
            response.data["missing_fields"],
        )

    def test_end_date_before_start_date_is_rejected(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(
            self.url,
            {
                "start_date": "2027-01-13",
                "end_date": "2027-01-10",
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("end_date", response.data)

    def test_complete_trip_returns_budget_breakdown(self):
        self.client.force_authenticate(user=self.user)

        response = self.client.post(
            self.url,
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": "2027-01-10",
                "end_date": "2027-01-13",
                "travelers": 2,
                "budget": "30000.00",
                "currency": "inr",
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "ready")

        self.assertEqual(
            response.data["trip"]["currency"],
            "INR",
        )

        self.assertEqual(
            response.data["budget_breakdown"]["nights"],
            3,
        )

        self.assertEqual(
            response.data["budget_breakdown"]["budget_per_day"],
            "7500.00",
        )

class TravelGraphTests(SimpleTestCase):
    def test_missing_details_produce_follow_up(self):
        result = prepare_trip_with_graph(
            {
                "destination": "Goa",
                "travelers": 2,
            }
        )

        self.assertEqual(
            result["status"],
            "needs_information",
        )

        self.assertEqual(
            result["follow_up"],
            "Where will you be traveling from?",
        )

        self.assertIn(
            "origin",
            result["missing_fields"],
        )

    def test_complete_details_return_budget(self):
        result = prepare_trip_with_graph(
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": date(2027, 1, 10),
                "end_date": date(2027, 1, 13),
                "travelers": 2,
                "budget": Decimal("30000.00"),
                "currency": "INR",
            }
        )

        self.assertEqual(
            result["status"],
            "ready",
        )

        self.assertEqual(
            result["budget_breakdown"]["trip_days"],
            4,
        )

        self.assertEqual(
            result["budget_breakdown"]["nights"],
            3,
        )

        self.assertEqual(
            result["budget_breakdown"]["budget_per_day"],
            "7500.00",
        )

        self.assertNotIn("follow_up", result)

class CurrencyToolTests(SimpleTestCase):
    @patch("mcp_servers.currency_server.httpx.get")
    def test_converts_using_reference_rate(self, mock_get):
        response = Mock()

        response.json.return_value = {
            "date": "2027-01-01",
            "rate": 0.5,
        }

        mock_get.return_value = response

        result = convert_currency(
            amount="100.00",
            from_currency="USD",
            to_currency="EUR",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["converted_amount"], "50.00")
        self.assertEqual(result["rate"], "0.5")
        self.assertEqual(result["rate_date"], "2027-01-01")

    @patch("mcp_servers.currency_server.httpx.get")
    def test_same_currency_does_not_call_provider(self, mock_get):
        result = convert_currency(
            amount="100.00",
            from_currency="INR",
            to_currency="INR",
        )

        self.assertTrue(result["ok"])
        self.assertEqual(result["converted_amount"], "100.00")
        self.assertEqual(result["rate_type"], "identity")

        mock_get.assert_not_called()

    def test_invalid_amount_is_rejected(self):
        result = convert_currency(
            amount="-10",
            from_currency="USD",
            to_currency="EUR",
        )

        self.assertFalse(result["ok"])

class TravelCurrencyAPITests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="travel_currency_user",
            password="SecurePass@123",
        )

    def setUp(self):
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)

        self.url = reverse("travel-prepare")

        self.trip = {
            "origin": "Ahmedabad",
            "destination": "London",
            "start_date": "2027-02-10",
            "end_date": "2027-02-13",
            "travelers": 2,
            "budget": "30000.00",
            "currency": "INR",
            "target_currency": "GBP",
        }

    @patch("chat.views.convert_currency_with_mcp")
    def test_complete_trip_includes_currency_conversion(
        self,
        mock_convert,
    ):
        async def fake_conversion(**kwargs):
            return {
                "ok": True,
                "amount": "30000.00",
                "from_currency": "INR",
                "to_currency": "GBP",
                "rate": "0.01",
                "rate_date": "2027-01-01",
                "converted_amount": "300.00",
                "source": "Frankfurter",
                "source_url": (
                    "https://api.frankfurter.dev/"
                    "v2/rate/inr/gbp"
                ),
                "rate_type": "reference",
            }

        mock_convert.side_effect = fake_conversion

        response = self.client.post(
            self.url,
            self.trip,
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["currency_conversion"]["to_currency"],
            "GBP",
        )

        self.assertEqual(
            response.data["currency_conversion"]["converted_amount"],
            "300.00",
        )

    @patch("chat.views.convert_currency_with_mcp")
    def test_currency_failure_returns_503(self, mock_convert):
        async def fake_failure(**kwargs):
            raise CurrencyToolError("Unavailable")

        mock_convert.side_effect = fake_failure

        response = self.client.post(
            self.url,
            self.trip,
            format="json",
        )

        self.assertEqual(response.status_code, 503)

class TravelItineraryTests(SimpleTestCase):
    def test_itinerary_dates_and_budget_total(self):
        prepared_trip = {
            "status": "ready",
            "trip": {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": "2027-01-10",
                "end_date": "2027-01-13",
                "travelers": 2,
                "budget": "30000.00",
                "currency": "INR",
            },
            "budget_breakdown": {
                "trip_days": 4,
                "nights": 3,
                "budget_per_day": "7500.00",
                "budget_per_person": "15000.00",
                "budget_per_person_per_day": "3750.00",
            },
        }

        result = build_itinerary(prepared_trip)

        self.assertEqual(len(result["itinerary"]), 4)

        self.assertEqual(
            result["itinerary"][0]["date"],
            "2027-01-10",
        )

        self.assertEqual(
            result["itinerary"][-1]["date"],
            "2027-01-13",
        )

        self.assertEqual(
            result["budget_allocation"]["total"],
            "30000.00",
        )

        self.assertTrue(
            result["budget_allocation"]["within_budget"]
        )

        self.assertEqual(
            result["budget_allocation"]["type"],
            "illustrative_allocation",
        )

    def test_rounding_preserves_total_budget(self):
        prepared_trip = {
            "status": "ready",
            "trip": {
                "origin": "A",
                "destination": "B",
                "start_date": "2027-01-10",
                "end_date": "2027-01-10",
                "travelers": 1,
                "budget": "100.01",
                "currency": "INR",
            },
            "budget_breakdown": {
                "trip_days": 1,
                "nights": 0,
                "budget_per_day": "100.01",
                "budget_per_person": "100.01",
                "budget_per_person_per_day": "100.01",
            },
        }

        result = build_itinerary(prepared_trip)

        self.assertEqual(
            result["budget_allocation"]["total"],
            "100.01",
        )

class TravelItineraryAPITests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="itinerary_test_user",
            password="SecurePass@123",
        )

    def setUp(self):
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)

        self.url = reverse("travel-itinerary")

    @patch("chat.views.get_trip_weather")
    def test_weather_failure_keeps_basic_itinerary(
        self,
        mock_weather,
    ):
        mock_weather.side_effect = WeatherError(
            "Provider unavailable"
        )

        response = self.client.post(
            self.url,
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": "2027-01-10",
                "end_date": "2027-01-13",
                "travelers": 2,
                "budget": "30000.00",
                "currency": "INR",
                "include_weather": True,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["weather"]["status"],
            "unavailable",
        )

        self.assertEqual(
            response.data["budget_allocation"]["total"],
            "30000.00",
        )

    def test_complete_trip_returns_daily_outline(self):
        response = self.client.post(
            self.url,
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": "2027-01-10",
                "end_date": "2027-01-13",
                "travelers": 2,
                "budget": "30000.00",
                "currency": "INR",
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "ready")
        self.assertEqual(len(response.data["itinerary"]), 4)

        self.assertEqual(
            response.data["budget_allocation"]["total"],
            "30000.00",
        )

    def test_long_trip_is_rejected(self):
        response = self.client.post(
            self.url,
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": "2027-01-01",
                "end_date": "2027-01-20",
                "travelers": 2,
                "budget": "30000.00",
                "currency": "INR",
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("end_date", response.data)

    @patch("chat.views.research_destination")
    def test_itinerary_can_include_destination_sources(
        self,
        mock_research,
    ):
        from django.utils import timezone

        mock_research.return_value = {
            "query": "visitor information Goa",
            "retrieved_at": timezone.now(),
            "sources": [
                {
                    "title": "Goa visitor information",
                    "url": "https://example.com/goa",
                    "snippet": "Visitor information for Goa.",
                }
            ],
        }

        response = self.client.post(
            self.url,
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": "2027-01-10",
                "end_date": "2027-01-13",
                "travelers": 2,
                "budget": "30000.00",
                "currency": "INR",
                "include_destination_research": True,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["destination_research"]["status"],
            "available",
        )

        self.assertEqual(
            response.data["destination_research"]["sources"][0]["url"],
            "https://example.com/goa",
        )

        mock_research.assert_called_once_with("Goa")

    @patch("chat.views.generate_activity_suggestions")
    @patch("chat.views.research_destination")
    def test_itinerary_can_include_activity_suggestions(
        self,
        mock_research,
        mock_suggestions,
    ):
        from django.utils import timezone

        mock_research.return_value = {
            "query": "visitor information Goa",
            "retrieved_at": timezone.now(),
            "sources": [
                {
                    "title": "Goa visitor information",
                    "url": "https://example.com/goa",
                    "snippet": "Visitors can explore local beaches.",
                }
            ],
        }

        mock_suggestions.return_value = {
            "status": "suggested",
            "days": [
                {
                    "day": 1,
                    "date": "2027-01-10",
                    "suggestion": "Explore a local beach.",
                    "sources": [
                        {
                            "title": "Goa visitor information",
                            "url": "https://example.com/goa",
                        }
                    ],
                }
            ],
        }

        response = self.client.post(
            self.url,
            {
                "origin": "Ahmedabad",
                "destination": "Goa",
                "start_date": "2027-01-10",
                "end_date": "2027-01-10",
                "travelers": 2,
                "budget": "10000.00",
                "currency": "INR",
                "include_destination_research": True,
                "generate_activity_suggestions": True,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        self.assertEqual(
            response.data["activity_suggestions"]["status"],
            "suggested",
        )

        self.assertEqual(
            response.data["activity_suggestions"]["days"][0]["date"],
            "2027-01-10",
        )

        mock_research.assert_called_once_with("Goa")
        mock_suggestions.assert_called_once()

        def test_activity_suggestions_require_research(self):
            response = self.client.post(
                self.url,
                {
                    "origin": "Ahmedabad",
                    "destination": "Goa",
                    "start_date": "2027-01-10",
                    "end_date": "2027-01-10",
                    "travelers": 2,
                    "budget": "10000.00",
                    "currency": "INR",
                    "include_destination_research": False,
                    "generate_activity_suggestions": True,
                },
                format="json",
            )

            self.assertEqual(response.status_code, 400)

            self.assertIn(
                "generate_activity_suggestions",
                response.data,
            )

class TravelConversationTests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="travel_conversation_user",
            password="SecurePass@123",
        )

        cls.conversation = Conversation.objects.create(
            user=cls.user,
            title="Trip planning",
        )

        cls.message = Message.objects.create(
            conversation=cls.conversation,
            role=Message.Role.USER,
            content="Help me plan a Goa trip.",
        )

    def setUp(self):
        self.client = APIClient()
        self.client.force_authenticate(user=self.user)

        self.url = reverse(
            "conversation-generate-reply",
            args=[self.conversation.id],
        )

    def test_travel_mode_returns_missing_field_question(self):
        response = self.client.post(
            self.url,
            {
                "message_id": self.message.id,
                "mode": "travel",
                "travel_details": {
                    "destination": "Goa",
                    "travelers": 2,
                },
            },
            format="json",
        )

        self.assertEqual(response.status_code, 201)

        assistant_message = response.data["assistant_message"]

        self.assertEqual(
            assistant_message["answer_status"],
            "needs_information",
        )

        travel_result = json.loads(
            assistant_message["content"]
        )

        self.assertEqual(
            travel_result["status"],
            "needs_information",
        )

        self.assertIn(
            "origin",
            travel_result["missing_fields"],
        )

    def test_same_message_with_different_trip_details_is_rejected(self):
        first_response = self.client.post(
            self.url,
            {
                "message_id": self.message.id,
                "mode": "travel",
                "travel_details": {
                    "destination": "Goa",
                },
            },
            format="json",
        )

        self.assertEqual(first_response.status_code, 201)

        second_response = self.client.post(
            self.url,
            {
                "message_id": self.message.id,
                "mode": "travel",
                "travel_details": {
                    "destination": "London",
                },
            },
            format="json",
        )

        self.assertEqual(second_response.status_code, 409)


class WeatherServiceTests(SimpleTestCase):
    @patch("chat.services.weather.httpx.Client")
    def test_returns_only_weather_for_trip_dates(
        self,
        mock_client_class,
    ):
        client = mock_client_class.return_value.__enter__.return_value

        geocoding_response = Mock()

        geocoding_response.json.return_value = {
            "results": [
                {
                    "name": "Goa",
                    "admin1": "Goa",
                    "country": "India",
                    "latitude": 15.49,
                    "longitude": 73.82,
                }
            ]
        }

        forecast_response = Mock()

        forecast_response.json.return_value = {
            "timezone": "Asia/Kolkata",
            "daily": {
                "time": [
                    "2027-01-10",
                    "2027-01-11",
                    "2027-01-12",
                ],
                "temperature_2m_max": [30.0, 31.0, 32.0],
                "temperature_2m_min": [20.0, 21.0, 22.0],
                "precipitation_sum": [0.0, 1.0, 2.0],
            },
        }

        client.get.side_effect = [
            geocoding_response,
            forecast_response,
        ]

        result = get_trip_weather(
            destination="Goa",
            start_date=date(2027, 1, 11),
            end_date=date(2027, 1, 12),
        )

        self.assertEqual(result["status"], "available")
        self.assertEqual(result["coverage"], "complete")

        self.assertEqual(
            [day["date"] for day in result["days"]],
            ["2027-01-11", "2027-01-12"],
        )

        self.assertEqual(
            result["location"]["country"],
            "India",
        )

    @patch("chat.services.weather.httpx.Client")
    def test_outside_forecast_window_is_unavailable(
        self,
        mock_client_class,
    ):
        client = mock_client_class.return_value.__enter__.return_value

        geocoding_response = Mock()

        geocoding_response.json.return_value = {
            "results": [
                {
                    "name": "Goa",
                    "latitude": 15.49,
                    "longitude": 73.82,
                }
            ]
        }

        forecast_response = Mock()

        forecast_response.json.return_value = {
            "timezone": "Asia/Kolkata",
            "daily": {
                "time": ["2027-01-10"],
                "temperature_2m_max": [30.0],
                "temperature_2m_min": [20.0],
                "precipitation_sum": [0.0],
            },
        }

        client.get.side_effect = [
            geocoding_response,
            forecast_response,
        ]

        result = get_trip_weather(
            destination="Goa",
            start_date=date(2027, 2, 1),
            end_date=date(2027, 2, 3),
        )

        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["coverage"], "unavailable")
        self.assertEqual(result["days"], [])

    @patch("chat.services.weather.httpx.Client")
    def test_provider_failure_raises_weather_error(
        self,
        mock_client_class,
    ):
        client = mock_client_class.return_value.__enter__.return_value

        client.get.side_effect = httpx.ConnectError(
            "Connection failed"
        )

        with self.assertRaises(WeatherError):
            get_trip_weather(
                destination="Goa",
                start_date=date(2027, 1, 10),
                end_date=date(2027, 1, 11),
            )

class TravelEnrichmentTests(SimpleTestCase):
    def setUp(self):
        self.details = {
            "origin": "Ahmedabad",
            "destination": "Goa",
            "start_date": date(2027, 1, 10),
            "end_date": date(2027, 1, 13),
            "travelers": 2,
            "budget": Decimal("30000.00"),
            "currency": "INR",
        }

        self.itinerary = {
            "trip": {
                "destination": "Goa",
                "travelers": 2,
            },
            "itinerary": [
                {
                    "day": 1,
                    "date": "2027-01-10",
                    "plan": "Arrival day.",
                }
            ],
            "limitations": [
                (
                    "The itinerary is a planning outline. "
                    "Activities have not been researched."
                )
            ],
        }

    @patch("chat.services.travel_enrichment.get_trip_weather")
    def test_weather_is_added_when_requested(self, mock_weather):
        mock_weather.return_value = {
            "status": "available",
            "coverage": "partial",
            "days": [],
        }

        details = {
            **self.details,
            "include_weather": True,
        }

        result = enrich_travel_itinerary(
            itinerary=self.itinerary,
            details=details,
        )

        self.assertEqual(
            result["weather"]["status"],
            "available",
        )

        mock_weather.assert_called_once()

    @patch("chat.services.travel_enrichment.research_destination")
    def test_research_is_added_when_requested(self, mock_research):
        mock_research.return_value = {
            "query": "Goa visitor information",
            "retrieved_at": timezone.now(),
            "sources": [
                {
                    "title": "Goa source",
                    "url": "https://example.com/goa",
                    "snippet": "Visitor information.",
                }
            ],
        }

        details = {
            **self.details,
            "include_destination_research": True,
        }

        result = enrich_travel_itinerary(
            itinerary=self.itinerary,
            details=details,
        )

        self.assertEqual(
            result["destination_research"]["status"],
            "available",
        )

        self.assertEqual(
            result["destination_research"]["sources"][0]["url"],
            "https://example.com/goa",
        )

    @patch("chat.services.travel_enrichment.convert_currency_with_mcp")
    def test_currency_conversion_is_added(self, mock_conversion):
        async def fake_conversion(**kwargs):
            return {
                "ok": True,
                "from_currency": "INR",
                "to_currency": "GBP",
                "converted_amount": "300.00",
            }

        mock_conversion.side_effect = fake_conversion

        details = {
            **self.details,
            "target_currency": "GBP",
        }

        result = enrich_travel_itinerary(
            itinerary=self.itinerary,
            details=details,
        )

        self.assertEqual(
            result["currency_conversion"]["to_currency"],
            "GBP",
        )

    @patch("chat.services.travel_enrichment.convert_currency_with_mcp")
    def test_none_currency_result_is_reported_unavailable(
        self,
        mock_conversion,
    ):
        async def fake_conversion(**kwargs):
            return None

        mock_conversion.side_effect = fake_conversion

        details = {
            **self.details,
            "target_currency": "GBP",
        }

        result = enrich_travel_itinerary(
            itinerary=self.itinerary,
            details=details,
        )

        self.assertFalse(
            result["currency_conversion"]["ok"]
        )