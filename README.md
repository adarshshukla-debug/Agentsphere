# AgentSphere AI

AgentSphere is a Django and LangGraph assistant for asking questions about your files, researching the web, and planning trips. Each conversation keeps its own messages, selected documents, and sources so you can revisit an answer and check the evidence behind it.

[Quick start](#quick-start) · [Try it](#try-it) · [Architecture](#architecture) · [API examples](#api-examples) · [Testing](#testing)

## What you can do

| Mode | How it works | Example prompt |
| --- | --- | --- |
| Chat | Start a conversation and ask follow-up questions. | Explain why attention uses a scaling factor. |
| Chat with files | Select processed documents and ask questions using retrieval-augmented generation (RAG). Open **Sources** to inspect excerpts and page numbers when available. | What is our nightly hotel allowance? |
| Web research | Search the web, synthesize results, and save source links with the reply. | Compare dense and hybrid retrieval using published examples. |
| Travel planner | Enter a route, dates, traveler count, and budget. Review a daily itinerary, budget breakdown, and optional destination research. | Plan a relaxed four-day trip to Goa for two people. |

The workspace supports chat search, automatic titles, manual renaming, Markdown export, and light and dark themes. It creates a new conversation when you send the first message.

## Quick start

Use Python, Docker with Docker Compose, and a Groq API key for generated replies. Web research and destination search also use a Tavily API key. The commands below run Django on the host and PostgreSQL in Docker.

### 1. Install the dependencies

From the cloned repository, open a terminal in the directory containing `manage.py`.

**Windows PowerShell**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Configure the environment

Use the repository's environment template if provided. Otherwise, create a local `.env` beside `manage.py` using the example below. Check the variable names against `config/settings.py` and the Compose configuration in your checkout. Replace the example values and keep `.env` out of Git.

```dotenv
SECRET_KEY=replace-with-a-random-django-secret
POSTGRES_DB=agentsphere_db
POSTGRES_USER=agentsphere_user
POSTGRES_PASSWORD=replace-with-a-local-database-password
POSTGRES_HOST=127.0.0.1
POSTGRES_PORT=5433
GROQ_API_KEY=replace-with-your-groq-key
GROQ_MODEL=replace-with-a-model-id-enabled-for-your-account
TAVILY_API_KEY=replace-with-your-tavily-key
```

Generate a Django secret locally with the following command.

```bash
python -c "from django.core.management.utils import get_random_secret_key; print(get_random_secret_key())"
```

### 3. Start PostgreSQL and enable vector search

```bash
docker compose up -d db
docker compose ps
```

Once PostgreSQL is ready, enable the `vector` extension in the application database. Adjust the role and database name if you changed the example values.

```bash
docker compose exec db psql -U agentsphere_user -d agentsphere_db -c "CREATE EXTENSION IF NOT EXISTS vector;"
```

The local setup maps port `5433` on the host to port `5432` in the container. If another PostgreSQL instance runs on your machine, check that Django connects to the instance with pgvector installed.

### 4. Run Django

```bash
python manage.py migrate
python manage.py check
python manage.py createsuperuser
python manage.py runserver
```

For a local demo, sign in with the development account at [Django admin](http://127.0.0.1:8000/admin/), then open [AgentSphere](http://127.0.0.1:8000/) in the same browser. Keep the hostname consistent so the browser sends the same session cookie. Regular users can use the account API.

Django serves the interface from `chat/templates/chat/index.html`. There is no separate frontend build. Opening the HTML directly only previews the interface.

## Try it

Create a file named `travel-policy.txt` with the following sample policy.

```text
Employees may claim hotel costs up to INR 5,000 per night.
Hotel reimbursement requires an itemized receipt.
Employees may claim meals up to INR 1,200 per day.
Alcoholic beverages are not reimbursable.
```

1. Choose **Chat with files** and upload the file.
2. Select **Upload and process**. When the file is ready, select it and choose **Apply selection**.
3. Ask **What is the hotel reimbursement limit per night?**
4. Check that the reply says **INR 5,000 per night** and that **Sources** points to the policy.
5. Ask **What is the limit for meals?** The daily meal allowance should be **INR 1,200**.

To test a different workflow, start a new chat, choose **Plan a trip**, enter the trip details, and send a request. Travel plans cover up to 14 calendar days. Budget allocations are illustrative. The planner does not book travel, take payments, or guarantee prices or availability.

## Architecture

```mermaid
flowchart TD
    UI["Django template and JavaScript"] --> API["Django REST Framework"]
    API --> Auth["Session, CSRF and ownership checks"]
    Auth --> Graph["LangGraph reply workflow"]
    Graph --> Chat["Chat"]
    Graph --> Files["Document retrieval"]
    Graph --> Web["Web research"]
    Graph --> Trip["Travel planning"]
    Files --> Vectors["PostgreSQL and pgvector"]
    Web --> Search["Tavily search"]
    Trip -->|Optional destination research| Search
    Vectors --> Reply["Build reply and collect sources"]
    Search --> Reply
    Trip --> Reply
    Chat --> Reply
    Reply --> Save["Save assistant message, sources and run status"]
```

| Component | Responsibility |
| --- | --- |
| Django and Django REST Framework | User sessions, API validation, conversation ownership, uploads, and persistence |
| LangGraph | Coordinate the reply workflow using the requested mode and conversation context |
| Sentence Transformers | Encode document chunks and questions locally with `all-MiniLM-L6-v2` into 384-dimensional vectors |
| PostgreSQL and pgvector | Store conversations, messages, document chunks, and embeddings for similarity search |
| Groq and Tavily | Generate language model responses and retrieve web evidence, respectively |
| HTML, CSS, and JavaScript | Render Markdown, citation excerpts, web links, itinerary cards, and document processing states |

### How document answers work

During ingestion, AgentSphere extracts text, splits it into chunks, and stores each embedding with the document and chunk metadata. At question time, it embeds the question and ranks chunks from the selected documents by cosine distance. A lower distance means a closer match. A nearest result alone does not establish that a passage answers the question.

The search endpoint exposes the retrieved text and distances. The answer endpoint returns a response with source references. Comparing the two helps distinguish a retrieval problem from a generation problem.

The upload form accepts text-based PDFs, TXT, and Markdown files. Scanned pages need text extraction or OCR before indexing. Embeddings run locally, but relevant excerpts may be sent to the configured language model provider.

## API examples

Requests use a Django session. For a manual API client, call `GET /api/accounts/csrf/`, retain the cookie, and send its value in the `X-CSRFToken` header on writes. Sign in with `POST /api/accounts/login/`, retain the session cookie, and use the current CSRF cookie after login.

### Inspect document retrieval

Send `POST /api/documents/search/` with the ID of a ready document owned by the signed-in user. The IDs throughout these examples are illustrative.

```json
{
  "question": "What is the hotel reimbursement limit per night?",
  "document_ids": [6],
  "top_k": 4
}
```

To generate a cited answer, send the same question and document IDs to `POST /api/documents/answer/` without `top_k`.

### Generate a research reply

First save the user's question with `POST /api/conversations/5/messages/`.

```json
{
  "content": "How does retrieval-augmented generation work?"
}
```

Use the saved message ID in `POST /api/conversations/5/generate-reply/`.

```json
{
  "message_id": 7,
  "mode": "research"
}
```

A completed run returns the assistant message, run ID, status, and a `reused` flag. When `reused` is true, the response refers to an existing completed run.

### Generate a travel plan

Use a saved travel request's message ID with the same generation endpoint. Choose dates appropriate for your trip.

```json
{
  "message_id": 9,
  "mode": "travel",
  "travel_details": {
    "origin": "Ahmedabad",
    "destination": "Goa",
    "start_date": "2027-01-10",
    "end_date": "2027-01-13",
    "travelers": 2,
    "budget": "30000.00",
    "currency": "INR",
    "include_destination_research": true,
    "generate_activity_suggestions": true
  }
}
```

The interface can also request weather and a target currency. Availability depends on the configured providers. Activity suggestions require destination research.

### Other useful endpoints

| Method | Path | Purpose |
| --- | --- | --- |
| GET | `/api/accounts/me/` | Identify the signed-in user |
| GET, POST | `/api/conversations/` | List or create conversations |
| GET, PATCH, DELETE | `/api/conversations/{id}/` | Read, rename, or delete a conversation |
| GET, POST | `/api/conversations/{id}/messages/` | Read the conversation or save a message |
| GET, POST | `/api/documents/` | List files or upload a multipart `file` |
| POST | `/api/documents/{id}/process/` | Process an uploaded file |
| GET, PUT | `/api/conversations/{id}/documents/` | Read or replace the selected document IDs |

## Testing

Run the Django test suite against a development PostgreSQL instance. The test role needs permission to create a test database with the vector extension available.

```bash
python manage.py test --verbosity 2
```

For a focused run, use `python manage.py test accounts chat documents --verbosity 2`. Useful checks include session and CSRF enforcement, ownership isolation, retrieval and citation handling, and reply generation failures.

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| A write returns 403 | Confirm the session and CSRF cookies use the same host. Refresh the CSRF header after login. |
| PostgreSQL reports that `vector` is missing | Check the database host and port, then enable the extension in the database Django actually uses. |
| A document cannot be selected | Check its processing status and expand any error. For token-limit failures, check chunk sizes against the embedding tokenizer before reprocessing. |
| A reply fails after the question is saved | Check the generation run and server logs for provider credentials, model availability, rate limits, or timeouts. |

## Roadmap

- Evaluate hybrid keyword and vector search against the current dense retrieval baseline.
- Add OCR for scanned PDFs and measure extraction quality.
- Evaluate whether travel recommendations follow constraints in selected policy documents.
- Add streaming replies and background processing for large uploads.
