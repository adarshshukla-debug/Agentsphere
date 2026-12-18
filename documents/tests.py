from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch
from django.test import SimpleTestCase
from documents.services.chunking import DocumentChunkData
from documents.services.token_chunking import (
    split_chunks_for_embedding,
)
from django.contrib.auth import get_user_model
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import TestCase, override_settings,SimpleTestCase
from django.urls import reverse

from rest_framework.test import APIClient
from documents.services.chunking import chunk_extraction_result
from django.core.exceptions import ImproperlyConfigured

from .models import Document
from types import SimpleNamespace
from unittest.mock import patch,Mock

from django.core.files.base import ContentFile
from django.db import IntegrityError, transaction

from documents.services.chunking import DocumentChunkData
from .models import Document, DocumentChunk
from documents.services.extraction import (
    DocumentExtractionError,
    extract_document,ExtractedPage,
    ExtractionResult
)

import numpy as np
from documents.services.embeddings import (
    EmbeddingError,
    embed_texts,
)
from django.conf import settings
from documents.models import Document, DocumentChunk

import json
from types import SimpleNamespace
from unittest.mock import patch

from django.test import SimpleTestCase, override_settings

from documents.services.answering import (
    GroundedAnswerError,
    generate_grounded_answer,
)

User = get_user_model()


class DocumentAPITests(TestCase):
    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="document_user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="document_user_b",
            password="SecurePass@123",
        )

    def setUp(self):
        self.client = APIClient()
        self.list_url = reverse("document-list")

        # Keep test uploads out of the real development media directory.
        self.media_dir = TemporaryDirectory()
        self.addCleanup(self.media_dir.cleanup)

        self.media_override = override_settings(
            MEDIA_ROOT=self.media_dir.name
        )
        self.media_override.enable()
        self.addCleanup(self.media_override.disable)

    def test_unauthenticated_user_cannot_list_documents(self):
        response = self.client.get(self.list_url)

        self.assertEqual(response.status_code, 403)

    def test_user_can_upload_text_document(self):
        self.client.force_authenticate(user=self.user_a)

        uploaded_file = SimpleUploadedFile(
            "notes.txt",
            b"AgentSphere document content.",
            content_type="text/plain",
        )

        response = self.client.post(
            self.list_url,
            {"file": uploaded_file},
            format="multipart",
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(
            response.data["original_filename"],
            "notes.txt",
        )
        self.assertEqual(response.data["status"], "uploaded")
        self.assertNotIn("file", response.data)

        document = Document.objects.get(id=response.data["id"])

        self.assertEqual(document.user_id, self.user_a.id)
        self.assertTrue(Path(document.file.path).exists())

    def test_user_cannot_choose_another_owner(self):
        self.client.force_authenticate(user=self.user_a)

        uploaded_file = SimpleUploadedFile(
            "notes.txt",
            b"Some content.",
            content_type="text/plain",
        )

        response = self.client.post(
            self.list_url,
            {
                "file": uploaded_file,
                "user": self.user_b.id,
            },
            format="multipart",
        )

        self.assertEqual(response.status_code, 201)

        document = Document.objects.get(id=response.data["id"])

        self.assertEqual(document.user_id, self.user_a.id)

    def test_user_sees_only_own_documents(self):
        Document.objects.create(
            user=self.user_a,
            file="documents/example_a.txt",
            original_filename="example_a.txt",
        )

        other_document = Document.objects.create(
            user=self.user_b,
            file="documents/example_b.txt",
            original_filename="example_b.txt",
        )

        self.client.force_authenticate(user=self.user_a)

        response = self.client.get(self.list_url)

        self.assertEqual(response.status_code, 200)

        returned_ids = [item["id"] for item in response.data]

        self.assertEqual(len(returned_ids), 1)
        self.assertNotIn(other_document.id, returned_ids)

    def test_user_cannot_retrieve_another_users_document(self):
        document = Document.objects.create(
            user=self.user_b,
            file="documents/private.txt",
            original_filename="private.txt",
        )

        self.client.force_authenticate(user=self.user_a)

        url = reverse(
            "document-detail",
            args=[document.id],
        )

        response = self.client.get(url)

        self.assertEqual(response.status_code, 404)

    def test_unsupported_extension_is_rejected(self):
        self.client.force_authenticate(user=self.user_a)

        uploaded_file = SimpleUploadedFile(
            "script.exe",
            b"Not an allowed document.",
            content_type="application/octet-stream",
        )

        response = self.client.post(
            self.list_url,
            {"file": uploaded_file},
            format="multipart",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("file", response.data)

    def test_invalid_pdf_header_is_rejected(self):
        self.client.force_authenticate(user=self.user_a)

        uploaded_file = SimpleUploadedFile(
            "fake.pdf",
            b"This is not a PDF.",
            content_type="application/pdf",
        )

        response = self.client.post(
            self.list_url,
            {"file": uploaded_file},
            format="multipart",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("file", response.data)

    def test_empty_file_is_rejected(self):
        self.client.force_authenticate(user=self.user_a)

        uploaded_file = SimpleUploadedFile(
            "empty.txt",
            b"",
            content_type="text/plain",
        )

        response = self.client.post(
            self.list_url,
            {"file": uploaded_file},
            format="multipart",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("file", response.data)

class DocumentExtractionTests(TestCase):
    """
    Tests document extraction using temporary storage.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="extraction_user",
            password="SecurePass@123",
        )

    def setUp(self):
        self.media_dir = TemporaryDirectory()
        self.addCleanup(self.media_dir.cleanup)

        self.media_override = override_settings(
            MEDIA_ROOT=self.media_dir.name
        )
        self.media_override.enable()
        self.addCleanup(self.media_override.disable)

    def create_document(self, filename, content):
        """
        Create a document whose file is stored in temporary media.
        """

        document = Document(
            user=self.user,
            original_filename=filename,
        )

        document.file.save(
            filename,
            ContentFile(content),
            save=False,
        )

        document.save()

        return document

    def test_extracts_utf8_text_file(self):
        document = self.create_document(
            "notes.txt",
            "Hello, AgentSphere!".encode("utf-8"),
        )

        result = extract_document(document)

        self.assertEqual(len(result.pages), 1)
        self.assertIsNone(result.pages[0].page_number)
        self.assertEqual(
            result.pages[0].text,
            "Hello, AgentSphere!",
        )
        self.assertEqual(result.warnings, [])

    def test_extracts_markdown_file(self):
        document = self.create_document(
            "guide.md",
            b"# AgentSphere\n\nA document assistant.",
        )

        result = extract_document(document)

        self.assertEqual(len(result.pages), 1)

        self.assertEqual(
            result.pages[0].text,
            "# AgentSphere\n\nA document assistant.",
        )

    def test_rejects_invalid_utf8(self):
        document = self.create_document(
            "invalid.txt",
            b"\xff\xfe\xfa",
        )

        with self.assertRaisesMessage(
            DocumentExtractionError,
            "The text file must be encoded as UTF-8.",
        ):
            extract_document(document)

    def test_rejects_whitespace_only_text(self):
        document = self.create_document(
            "empty.txt",
            b"   \n\t  ",
        )

        with self.assertRaisesMessage(
            DocumentExtractionError,
            "The text file contains no readable text.",
        ):
            extract_document(document)

    @patch("documents.services.extraction.PdfReader")
    def test_extracts_pdf_pages_and_preserves_numbers(
        self,
        mock_pdf_reader,
    ):
        document = self.create_document(
            "policy.pdf",
            b"%PDF-test",
        )

        mock_pdf_reader.return_value = SimpleNamespace(
            is_encrypted=False,
            pages=[
                SimpleNamespace(
                    extract_text=lambda: "First page text"
                ),
                SimpleNamespace(
                    extract_text=lambda: "Second page text"
                ),
            ],
        )

        result = extract_document(document)

        self.assertEqual(len(result.pages), 2)

        self.assertEqual(result.pages[0].page_number, 1)
        self.assertEqual(
            result.pages[0].text,
            "First page text",
        )

        self.assertEqual(result.pages[1].page_number, 2)
        self.assertEqual(
            result.pages[1].text,
            "Second page text",
        )

        self.assertEqual(result.warnings, [])

    @patch("documents.services.extraction.PdfReader")
    def test_reports_pdf_pages_with_no_extracted_text(
        self,
        mock_pdf_reader,
    ):
        document = self.create_document(
            "mixed.pdf",
            b"%PDF-test",
        )

        mock_pdf_reader.return_value = SimpleNamespace(
            is_encrypted=False,
            pages=[
                SimpleNamespace(
                    extract_text=lambda: "Readable page"
                ),
                SimpleNamespace(
                    extract_text=lambda: ""
                ),
                SimpleNamespace(
                    extract_text=lambda: "Another readable page"
                ),
            ],
        )

        result = extract_document(document)

        self.assertEqual(
            [page.page_number for page in result.pages],
            [1, 3],
        )

        self.assertEqual(len(result.warnings), 1)
        self.assertIn("2", result.warnings[0])

    @patch("documents.services.extraction.PdfReader")
    def test_rejects_pdf_with_no_extractable_text(
        self,
        mock_pdf_reader,
    ):
        document = self.create_document(
            "scanned.pdf",
            b"%PDF-test",
        )

        mock_pdf_reader.return_value = SimpleNamespace(
            is_encrypted=False,
            pages=[
                SimpleNamespace(extract_text=lambda: ""),
            ],
        )

        with self.assertRaisesMessage(
            DocumentExtractionError,
            "No extractable text was found",
        ):
            extract_document(document)

    @patch("documents.services.extraction.PdfReader")
    def test_rejects_encrypted_pdf(self, mock_pdf_reader):
        document = self.create_document(
            "encrypted.pdf",
            b"%PDF-test",
        )

        mock_pdf_reader.return_value = SimpleNamespace(
            is_encrypted=True,
        )

        with self.assertRaisesMessage(
            DocumentExtractionError,
            "Encrypted PDFs are not supported.",
        ):
            extract_document(document)

    def test_rejects_unsupported_extension(self):
        document = self.create_document(
            "data.csv",
            b"name,value",
        )

        with self.assertRaisesMessage(
            DocumentExtractionError,
            "This document format is not supported.",
        ):
            extract_document(document)

class DocumentChunkingTests(TestCase):
    """
    Tests chunk size, overlap, ordering, and page metadata.
    """

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=2,
    )
    def test_short_page_produces_one_chunk(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Hello",
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(len(chunks), 1)

        self.assertEqual(chunks[0].chunk_index, 0)
        self.assertEqual(chunks[0].page_number, 1)
        self.assertEqual(chunks[0].text, "Hello")

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=2,
    )
    def test_chunks_have_expected_overlap(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="abcdefghijklmnopqr",
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(len(chunks), 2)

        self.assertEqual(
            chunks[0].text,
            "abcdefghij",
        )

        self.assertEqual(
            chunks[1].text,
            "ijklmnopqr",
        )

        self.assertEqual(
            chunks[0].text[-2:],
            chunks[1].text[:2],
        )

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=2,
    )
    def test_preserves_page_numbers_and_global_indices(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Page one",
                ),
                ExtractedPage(
                    page_number=2,
                    text="Page two",
                ),
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(
            [chunk.chunk_index for chunk in chunks],
            [0, 1],
        )

        self.assertEqual(
            [chunk.page_number for chunk in chunks],
            [1, 2],
        )

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=2,
    )
    def test_text_file_chunk_has_no_page_number(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=None,
                    text="Text file",
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(len(chunks), 1)
        self.assertIsNone(chunks[0].page_number)

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=2,
    )
    def test_whitespace_only_segments_are_skipped(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text=" " * 15,
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(chunks, [])

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=10,
    )
    def test_overlap_equal_to_chunk_size_is_rejected(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Some text",
                )
            ],
            warnings=[],
        )

        with self.assertRaises(ImproperlyConfigured):
            chunk_extraction_result(result)

    @override_settings(
        DOCUMENT_CHUNK_SIZE=0,
        DOCUMENT_CHUNK_OVERLAP=0,
    )
    def test_zero_chunk_size_is_rejected(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Some text",
                )
            ],
            warnings=[],
        )

        with self.assertRaises(ImproperlyConfigured):
            chunk_extraction_result(result)

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=-1,
    )
    def test_negative_overlap_is_rejected(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Some text",
                )
            ],
            warnings=[],
        )

        with self.assertRaises(ImproperlyConfigured):
            chunk_extraction_result(result)


    @override_settings(
        DOCUMENT_CHUNK_SIZE=25,
        DOCUMENT_CHUNK_OVERLAP=5,
    )
    def test_combines_short_paragraphs_when_they_fit(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="First paragraph.\n\nSecond.",
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(len(chunks), 1)

        self.assertEqual(
            chunks[0].text,
            "First paragraph.\n\nSecond.",
        )

    @override_settings(
        DOCUMENT_CHUNK_SIZE=20,
        DOCUMENT_CHUNK_OVERLAP=5,
    )
    def test_starts_new_chunk_at_paragraph_boundary(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text=(
                        "Hotel policy.\n\n"
                        "Meal policy.\n\n"
                        "Flight policy."
                    ),
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            [
                "Hotel policy.",
                "Meal policy.",
                "Flight policy.",
            ],
        )

    @override_settings(
        DOCUMENT_CHUNK_SIZE=10,
        DOCUMENT_CHUNK_OVERLAP=2,
    )
    def test_oversized_paragraph_uses_overlapping_windows(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="abcdefghijklmnopqr",
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            [
                "abcdefghij",
                "ijklmnopqr",
            ],
        )

        self.assertEqual(
            chunks[0].text[-2:],
            chunks[1].text[:2],
        )

    @override_settings(
        DOCUMENT_CHUNK_SIZE=20,
        DOCUMENT_CHUNK_OVERLAP=5,
    )
    def test_supports_windows_line_endings(self):
        result = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Hotel policy.\r\n\r\nMeal policy.",
                )
            ],
            warnings=[],
        )

        chunks = chunk_extraction_result(result)

        self.assertEqual(
            [chunk.text for chunk in chunks],
            [
                "Hotel policy.",
                "Meal policy.",
            ],
        )


class DocumentChunkModelTests(TestCase):
    """
    Tests vector storage and chunk constraints.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user = User.objects.create_user(
            username="chunk_model_user",
            password="SecurePass@123",
        )

        cls.document = Document.objects.create(
            user=cls.user,
            file="documents/example.txt",
            original_filename="example.txt",
        )

    def test_saves_and_retrieves_384_dimensional_vector(self):
        chunk = DocumentChunk.objects.create(
            document=self.document,
            chunk_index=0,
            page_number=None,
            text="A test chunk.",
            embedding=[0.1] * 384,
            embedding_model=(
                "sentence-transformers/all-MiniLM-L6-v2"
            ),
        )

        saved = DocumentChunk.objects.get(id=chunk.id)

        self.assertEqual(len(saved.embedding), 384)
        self.assertEqual(saved.document_id, self.document.id)
        self.assertEqual(saved.chunk_index, 0)

    def test_duplicate_chunk_index_for_document_is_rejected(self):
        DocumentChunk.objects.create(
            document=self.document,
            chunk_index=0,
            page_number=None,
            text="First chunk.",
            embedding=[0.1] * 384,
            embedding_model="test-model",
        )

        with self.assertRaises(IntegrityError):
            with transaction.atomic():
                DocumentChunk.objects.create(
                    document=self.document,
                    chunk_index=0,
                    page_number=None,
                    text="Duplicate index.",
                    embedding=[0.2] * 384,
                    embedding_model="test-model",
                )

    def test_deleting_document_deletes_its_chunks(self):
        chunk = DocumentChunk.objects.create(
            document=self.document,
            chunk_index=0,
            page_number=None,
            text="A test chunk.",
            embedding=[0.1] * 384,
            embedding_model="test-model",
        )

        chunk_id = chunk.id

        self.document.delete()

        self.assertFalse(
            DocumentChunk.objects.filter(id=chunk_id).exists()
        )

@override_settings(
    EMBEDDING_MODEL_NAME="test-model",
    EMBEDDING_DIMENSION=384,
    EMBEDDING_BATCH_SIZE=16,
)
class EmbeddingServiceTests(SimpleTestCase):
    """
    Tests embedding service behavior with a mocked model.
    """

    def make_model(self):
        model = Mock()

        model.max_seq_length = 256

        model.tokenizer.return_value = {
            "input_ids": [101, 102, 103],
        }

        return model

    @patch("documents.services.embeddings.get_embedding_model")
    def test_returns_vectors_with_expected_shape(self, mock_get_model):
        model = self.make_model()

        model.encode.return_value = np.ones(
            (2, 384),
            dtype=np.float32,
        )

        mock_get_model.return_value = model

        vectors = embed_texts(
            [
                "First chunk.",
                "Second chunk.",
            ]
        )

        self.assertEqual(len(vectors), 2)
        self.assertEqual(len(vectors[0]), 384)
        self.assertEqual(len(vectors[1]), 384)

        model.encode.assert_called_once_with(
            ["First chunk.", "Second chunk."],
            batch_size=16,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    @patch("documents.services.embeddings.get_embedding_model")
    def test_rejects_input_over_token_limit(self, mock_get_model):
        model = self.make_model()

        model.max_seq_length = 3

        model.tokenizer.return_value = {
            "input_ids": [1, 2, 3, 4],
        }

        mock_get_model.return_value = model

        with self.assertRaises(EmbeddingError):
            embed_texts(["A text that has too many tokens."])

        model.encode.assert_not_called()

    @patch("documents.services.embeddings.get_embedding_model")
    def test_rejects_wrong_embedding_shape(self, mock_get_model):
        model = self.make_model()

        model.encode.return_value = np.ones(
            (1, 3),
            dtype=np.float32,
        )

        mock_get_model.return_value = model

        with self.assertRaises(EmbeddingError):
            embed_texts(["A valid text."])

    @patch("documents.services.embeddings.get_embedding_model")
    def test_rejects_non_finite_values(self, mock_get_model):
        model = self.make_model()

        invalid_vector = np.ones(
            (1, 384),
            dtype=np.float32,
        )

        invalid_vector[0, 0] = np.nan

        model.encode.return_value = invalid_vector
        mock_get_model.return_value = model

        with self.assertRaises(EmbeddingError):
            embed_texts(["A valid text."])

    @patch("documents.services.embeddings.get_embedding_model")
    def test_rejects_empty_input_before_loading_model(
        self,
        mock_get_model,
    ):
        with self.assertRaises(EmbeddingError):
            embed_texts([])

        mock_get_model.assert_not_called()

    @patch("documents.services.embeddings.get_embedding_model")
    def test_rejects_blank_text_before_loading_model(
        self,
        mock_get_model,
    ):
        with self.assertRaises(EmbeddingError):
            embed_texts(["   "])

        mock_get_model.assert_not_called()

class DocumentProcessingAPITests(TestCase):
    """
    Tests the document-processing endpoint with mocked services.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="processing_user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="processing_user_b",
            password="SecurePass@123",
        )

        cls.document_a = Document.objects.create(
            user=cls.user_a,
            file="documents/test_a.txt",
            original_filename="test_a.txt",
            status=Document.Status.UPLOADED,
        )

        cls.document_b = Document.objects.create(
            user=cls.user_b,
            file="documents/test_b.txt",
            original_filename="test_b.txt",
            status=Document.Status.UPLOADED,
        )

    def setUp(self):
        self.client = APIClient()

        self.own_url = reverse(
            "document-process",
            args=[self.document_a.id],
        )

        self.other_url = reverse(
            "document-process",
            args=[self.document_b.id],
        )

    def authenticate_as_user_a(self):
        self.client.force_authenticate(user=self.user_a)

    @patch("documents.services.processing.embed_texts")
    @patch("documents.services.processing.chunk_extraction_result")
    @patch("documents.services.processing.extract_document")
    def test_processes_owned_document(
        self,
        mock_extract,
        mock_chunk,
        mock_embed,
    ):
        self.authenticate_as_user_a()

        mock_extract.return_value = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=1,
                    text="Hotel expenses are reimbursable.",
                )
            ],
            warnings=[],
        )

        mock_chunk.return_value = [
            DocumentChunkData(
                chunk_index=0,
                page_number=1,
                text="Hotel expenses are reimbursable.",
            ),
        ]

        mock_embed.return_value = [
            [0.1] * 384,
        ]

        response = self.client.post(
            self.own_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.data["status"], "ready")
        self.assertEqual(response.data["chunk_count"], 1)

        self.document_a.refresh_from_db()

        self.assertEqual(
            self.document_a.status,
            Document.Status.READY,
        )

        chunk = DocumentChunk.objects.get(
            document=self.document_a,
            chunk_index=0,
        )

        self.assertEqual(chunk.page_number, 1)

        self.assertEqual(
            chunk.text,
            "Hotel expenses are reimbursable.",
        )

        self.assertEqual(len(chunk.embedding), 384)

    @patch("documents.services.processing.extract_document")
    def test_cannot_process_another_users_document(
        self,
        mock_extract,
    ):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.other_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 404)
        mock_extract.assert_not_called()

    @patch("documents.services.processing.extract_document")
    def test_processing_document_returns_conflict(
        self,
        mock_extract,
    ):
        self.authenticate_as_user_a()

        self.document_a.status = Document.Status.PROCESSING
        self.document_a.save(update_fields=["status"])

        response = self.client.post(
            self.own_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 409)
        mock_extract.assert_not_called()

    @patch("documents.services.processing.extract_document")
    def test_ready_document_returns_conflict(
        self,
        mock_extract,
    ):
        self.authenticate_as_user_a()

        self.document_a.status = Document.Status.READY
        self.document_a.save(update_fields=["status"])

        response = self.client.post(
            self.own_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 409)
        mock_extract.assert_not_called()

    @patch("documents.services.processing.embed_texts")
    @patch("documents.services.processing.chunk_extraction_result")
    @patch("documents.services.processing.extract_document")
    def test_embedding_failure_marks_document_failed(
        self,
        mock_extract,
        mock_chunk,
        mock_embed,
    ):
        self.authenticate_as_user_a()

        mock_extract.return_value = ExtractionResult(
            pages=[
                ExtractedPage(
                    page_number=None,
                    text="Example text.",
                )
            ],
            warnings=[],
        )

        mock_chunk.return_value = [
            DocumentChunkData(
                chunk_index=0,
                page_number=None,
                text="Example text.",
            ),
        ]

        mock_embed.side_effect = EmbeddingError(
            "Embedding failed."
        )

        response = self.client.post(
            self.own_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 422)

        self.document_a.refresh_from_db()

        self.assertEqual(
            self.document_a.status,
            Document.Status.FAILED,
        )

        self.assertEqual(
            self.document_a.error_message,
            "Embedding failed.",
        )

        self.assertFalse(
            DocumentChunk.objects.filter(
                document=self.document_a
            ).exists()
        )

    def test_unauthenticated_user_cannot_process(self):
        response = self.client.post(
            self.own_url,
            {},
            format="json",
        )

        self.assertEqual(response.status_code, 403)


class DocumentSearchAPITests(TestCase):
    """
    Tests retrieval ranking and document ownership.
    """

    @classmethod
    def setUpTestData(cls):
        cls.user_a = User.objects.create_user(
            username="search_user_a",
            password="SecurePass@123",
        )

        cls.user_b = User.objects.create_user(
            username="search_user_b",
            password="SecurePass@123",
        )

        cls.document_a = Document.objects.create(
            user=cls.user_a,
            file="documents/search_a.txt",
            original_filename="travel_policy.txt",
            status=Document.Status.READY,
        )

        cls.document_b = Document.objects.create(
            user=cls.user_b,
            file="documents/search_b.txt",
            original_filename="private_policy.txt",
            status=Document.Status.READY,
        )

        cls.processing_document = Document.objects.create(
            user=cls.user_a,
            file="documents/processing.txt",
            original_filename="processing.txt",
            status=Document.Status.PROCESSING,
        )

        # 384-dimensional vectors.
        #
        # Query vector: [1, 0, 0, ...]
        # Chunk 1:      [1, 0, 0, ...] → closest
        # Chunk 2:      [0, 1, 0, ...] → farther
        cls.query_vector = [1.0] + [0.0] * 383
        other_vector = [0.0, 1.0] + [0.0] * 382

        cls.closest_chunk = DocumentChunk.objects.create(
            document=cls.document_a,
            chunk_index=0,
            page_number=3,
            text="Hotel expenses may be reimbursed.",
            embedding=cls.query_vector,
            embedding_model=settings.EMBEDDING_MODEL_NAME,
        )

        cls.farther_chunk = DocumentChunk.objects.create(
            document=cls.document_a,
            chunk_index=1,
            page_number=4,
            text="Flight bookings require approval.",
            embedding=other_vector,
            embedding_model=settings.EMBEDDING_MODEL_NAME,
        )

        cls.private_chunk = DocumentChunk.objects.create(
            document=cls.document_b,
            chunk_index=0,
            page_number=None,
            text="Private information.",
            embedding=cls.query_vector,
            embedding_model=settings.EMBEDDING_MODEL_NAME,
        )

    def setUp(self):
        self.client = APIClient()
        self.search_url = reverse("document-search")

    def authenticate_as_user_a(self):
        self.client.force_authenticate(user=self.user_a)

    @patch("documents.services.retrieval.embed_texts")
    def test_search_returns_ranked_owned_chunks(self, mock_embed):
        self.authenticate_as_user_a()

        mock_embed.return_value = [self.query_vector]

        response = self.client.post(
            self.search_url,
            {
                "question": "What is the hotel policy?",
                "document_ids": [self.document_a.id],
                "top_k": 2,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)

        results = response.data["results"]

        self.assertEqual(len(results), 2)

        self.assertEqual(
            results[0]["chunk_id"],
            self.closest_chunk.id,
        )

        self.assertEqual(
            results[1]["chunk_id"],
            self.farther_chunk.id,
        )

        self.assertEqual(
            results[0]["document_id"],
            self.document_a.id,
        )

        self.assertEqual(results[0]["page_number"], 3)

        self.assertLess(
            results[0]["cosine_distance"],
            results[1]["cosine_distance"],
        )

    @patch("documents.services.retrieval.embed_texts")
    def test_top_k_limits_results(self, mock_embed):
        self.authenticate_as_user_a()

        mock_embed.return_value = [self.query_vector]

        response = self.client.post(
            self.search_url,
            {
                "question": "What is the hotel policy?",
                "document_ids": [self.document_a.id],
                "top_k": 1,
            },
            format="json",
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(len(response.data["results"]), 1)

        self.assertEqual(
            response.data["results"][0]["chunk_id"],
            self.closest_chunk.id,
        )

    @patch("documents.services.retrieval.embed_texts")
    def test_other_users_document_is_rejected_before_embedding(
        self,
        mock_embed,
    ):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.search_url,
            {
                "question": "What is in the document?",
                "document_ids": [self.document_b.id],
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        mock_embed.assert_not_called()

    @patch("documents.services.retrieval.embed_texts")
    def test_mixed_owned_and_unowned_documents_are_rejected(
        self,
        mock_embed,
    ):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.search_url,
            {
                "question": "Search both documents.",
                "document_ids": [
                    self.document_a.id,
                    self.document_b.id,
                ],
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        mock_embed.assert_not_called()

    @patch("documents.services.retrieval.embed_texts")
    def test_unready_document_is_rejected(self, mock_embed):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.search_url,
            {
                "question": "What is in this document?",
                "document_ids": [self.processing_document.id],
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        mock_embed.assert_not_called()

    @patch("documents.services.retrieval.embed_texts")
    def test_duplicate_document_ids_are_rejected(self, mock_embed):
        self.authenticate_as_user_a()

        response = self.client.post(
            self.search_url,
            {
                "question": "What is the policy?",
                "document_ids": [
                    self.document_a.id,
                    self.document_a.id,
                ],
            },
            format="json",
        )

        self.assertEqual(response.status_code, 400)
        self.assertIn("document_ids", response.data)
        mock_embed.assert_not_called()

    @patch("documents.services.retrieval.embed_texts")
    def test_unauthenticated_user_cannot_search(self, mock_embed):
        response = self.client.post(
            self.search_url,
            {
                "question": "What is the policy?",
                "document_ids": [self.document_a.id],
            },
            format="json",
        )

        self.assertEqual(response.status_code, 403)
        mock_embed.assert_not_called()

@override_settings(
    GROQ_API_KEY="test-key",
    GROQ_MODEL="test-model",
)
class GroundedAnswerServiceTests(SimpleTestCase):
    def setUp(self):
        self.chunks = [
            {
                "chunk_id": 12,
                "document_id": 4,
                "filename": "travel_policy.pdf",
                "page_number": 3,
                "chunk_index": 2,
                "text": "Hotel expenses may be reimbursed.",
                "cosine_distance": 0.2,
            }
        ]

    def completion(self, payload):
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content=json.dumps(payload)
                    )
                )
            ]
        )

    @patch("documents.services.answering.Groq")
    def test_valid_answer_returns_server_source_metadata(
        self,
        mock_groq,
    ):
        client = mock_groq.return_value

        client.chat.completions.create.return_value = self.completion(
            {
                "status": "answered",
                "answer": "Hotel expenses may be reimbursed.",
                "source_ids": [12],
            }
        )

        result = generate_grounded_answer(
            question="Are hotel expenses reimbursed?",
            chunks=self.chunks,
        )

        self.assertEqual(result["status"], "answered")
        self.assertEqual(result["sources"][0]["chunk_id"], 12)
        self.assertEqual(
            result["sources"][0]["filename"],
            "travel_policy.pdf",
        ),
        self.assertEqual(
            result["sources"][0]["excerpt"],
            "Hotel expenses may be reimbursed.",)
        self.assertEqual(result["sources"][0]["page_number"], 3)

    @patch("documents.services.answering.Groq")
    def test_unknown_source_id_is_rejected(self, mock_groq):
        client = mock_groq.return_value

        client.chat.completions.create.return_value = self.completion(
            {
                "status": "answered",
                "answer": "An answer.",
                "source_ids": [999],
            }
        )

        with self.assertRaises(GroundedAnswerError):
            generate_grounded_answer(
                question="A question",
                chunks=self.chunks,
            )

    @patch("documents.services.answering.Groq")
    def test_insufficient_evidence_returns_no_sources(
        self,
        mock_groq,
    ):
        client = mock_groq.return_value

        client.chat.completions.create.return_value = self.completion(
            {
                "status": "insufficient_evidence",
                "answer": "Not enough information.",
                "source_ids": [],
            }
        )

        result = generate_grounded_answer(
            question="Who won the cricket world cup?",
            chunks=self.chunks,
        )

        self.assertEqual(
            result["status"],
            "insufficient_evidence",
        )
        self.assertEqual(result["sources"], [])

    @patch("documents.services.answering.Groq")
    def test_no_chunks_does_not_call_provider(self, mock_groq):
        result = generate_grounded_answer(
            question="A question",
            chunks=[],
        )

        self.assertEqual(
            result["status"],
            "insufficient_evidence",
        )
        mock_groq.assert_not_called()

    @patch("documents.services.answering.Groq")
    def test_answer_without_sources_is_rejected(self, mock_groq):
        client = mock_groq.return_value

        client.chat.completions.create.return_value = self.completion(
            {
                "status": "answered",
                "answer": "An unsupported answer.",
                "source_ids": [],
            }
        )

        with self.assertRaises(GroundedAnswerError):
            generate_grounded_answer(
                question="A question",
                chunks=self.chunks,
            )

    @patch("documents.services.answering.Groq")
    def test_duplicate_source_ids_return_one_source(self, mock_groq):
        client = mock_groq.return_value

        client.chat.completions.create.return_value = self.completion(
            {
                "status": "answered",
                "answer": "Hotel expenses may be reimbursed.",
                "source_ids": [12, 12],
            }
        )

        result = generate_grounded_answer(
            question="Are hotel expenses reimbursed?",
            chunks=self.chunks,
        )

        self.assertEqual(result["status"], "answered")
        self.assertEqual(len(result["sources"]), 1)

        self.assertEqual(
            result["sources"][0]["chunk_id"],
            12,
        )

        self.assertEqual(
            result["sources"][0]["excerpt"],
            "Hotel expenses may be reimbursed.",
        )

class TokenChunkingTests(SimpleTestCase):
    @patch("documents.services.token_chunking.count_embedding_tokens")
    @patch("documents.services.token_chunking.get_embedding_model")
    def test_oversized_chunk_is_split_without_losing_text(
        self,
        mock_get_model,
        mock_count_tokens,
    ):
        mock_get_model.return_value = SimpleNamespace(
            max_seq_length=12,
        )

        # Simulate a tokenizer with two special tokens.
        mock_count_tokens.side_effect = lambda text: len(text) + 2

        original_text = "abcdefghijklmnopqrst"

        chunks = [
            DocumentChunkData(
                chunk_index=0,
                page_number=4,
                text=original_text,
            )
        ]

        result = split_chunks_for_embedding(chunks)

        self.assertGreater(len(result), 1)

        # Rejoining the pieces must reproduce the original text.
        self.assertEqual(
            "".join(chunk.text for chunk in result),
            original_text,
        )

        self.assertEqual(
            [chunk.chunk_index for chunk in result],
            list(range(len(result))),
        )

        self.assertTrue(
            all(chunk.page_number == 4 for chunk in result)
        )

        self.assertTrue(
            all(
                len(chunk.text) + 2 <= 12
                for chunk in result
            )
        )

    @patch("documents.services.token_chunking.count_embedding_tokens")
    @patch("documents.services.token_chunking.get_embedding_model")
    def test_short_chunk_is_kept(
        self,
        mock_get_model,
        mock_count_tokens,
    ):
        mock_get_model.return_value = SimpleNamespace(
            max_seq_length=256,
        )

        mock_count_tokens.return_value = 5

        chunks = [
            DocumentChunkData(
                chunk_index=7,
                page_number=None,
                text="A short passage.",
            )
        ]

        result = split_chunks_for_embedding(chunks)

        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].chunk_index, 0)
        self.assertEqual(
            result[0].text,
            "A short passage.",
        )
        self.assertIsNone(result[0].page_number)