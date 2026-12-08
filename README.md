# Assignment 3 — AgenticAI Streamlit + DRF App

A full-stack GenAI assistant with a **Streamlit** frontend and a **Django REST Framework** backend. Users upload documents, ask questions about their content, and get real-time weather — all through a single chat interface powered by a **LangGraph** agent.

---

## Architecture

```
┌─────────────────────────────┐        ┌──────────────────────────────────────────┐
│   Streamlit Frontend        │  HTTP  │   Django / DRF Backend                   │
│   frontend/app.py           │◄──────►│   backend/                               │
│                             │        │                                          │
│  • Login / Register         │        │  ┌────────────────────────────────────┐  │
│  • Upload PDF / TXT         │        │  │  LangGraph Agent  (api/agent/)     │  │
│  • Chat interface           │        │  │                                    │  │
│  • Source citations         │        │  │  classify_intent (haiku-5-5)       │  │
│  • Intent badge             │        │  │       │                            │  │
└─────────────────────────────┘        │  │   rag │ weather │ both │ general   │  │
                                       │  │       ▼         ▼      ▼           │  │
                                       │  │  retrieve   weather  both_node     │  │
                                       │  │  (FAISS)   (wttr.in) (FAISS +      │  │
                                       │  │                       wttr.in)     │  │
                                       │  │       └─────────────────┘          │  │
                                       │  │             ▼                      │  │
                                       │  │    generate_answer (sonnet-5-5)    │  │
                                       │  └────────────────────────────────────┘  │
                                       │                                          │
                                       │  Token Auth · SQLite · FAISS index       │
                                       └──────────────────────────────────────────┘
```

---

## Features

- **Document upload & ingestion** — PDF and TXT files; text extracted at upload time (pypdf), chunked, embedded, and stored in a FAISS index
- **Multi-document RAG** — queries search across all ingested documents; top-5 chunks surfaced with source citations
- **Real-time weather** — calls [wttr.in](https://wttr.in) mid-conversation when weather intent is detected; no API key required
- **Multi-intent routing** — a single query can ask about both document content and weather (`"both"` path)
- **Conversation history** — multi-turn chat with full history stored in SQLite and passed to the agent on every turn
- **Auth gate** — Token-based authentication; every endpoint requires a valid token
- **End-to-end tests** — 8 automated tests covering all four agent routing paths

---

## LangGraph Agent Flow

```
START
  │
  ▼
classify_intent  ──  claude-haiku-5-5  (fast, cheap, max_tokens=20)
  │
  ├── "rag"     ──► retrieve_docs  ──────────────────────────────────► generate_answer
  │                 (embed_query → FAISS search → DB fetch)                │
  │                                                                         │
  ├── "weather" ──► get_weather  ───────────────────────────────────────► generate_answer
  │                 (extract location → wttr.in API)                        │
  │                                                                         │
  ├── "both"    ──► both_node  ─────────────────────────────────────────► generate_answer
  │                 (retrieve_docs + get_weather)                           │
  │                                                                         │
  └── "general" ──────────────────────────────────────────────────────► generate_answer
                                                                            │
                                                                        claude-sonnet-5-5
                                                                            │
                                                                          END
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Frontend | Streamlit |
| Backend | Django 6.1.3 + Django REST Framework 3.18.3 |
| Agent framework | LangGraph |
| LLMs | claude-haiku-5-5 (classify/extract) · claude-sonnet-5-5 (generate) |
| Embeddings | sentence-transformers `all-MiniLM-L6-v2` (384-dim) |
| Vector store | FAISS (`IndexIDMap` over `IndexFlatIP`, cosine similarity) |
| PDF parsing | pypdf |
| External tool | wttr.in (weather API, no key required) |
| Auth | DRF Token Authentication |
| Database | SQLite (dev) |

---

## Project Structure

```
Assignment3_AgenticAI_Streamlit_DRF_APP/
├── backend/
│   ├── manage.py
│   ├── requirements.txt
│   ├── .env.example
│   ├── backend/
│   │   ├── settings.py
│   │   └── urls.py
│   └── api/
│       ├── models.py          # Document, DocumentChunk, Conversation, Message
│       ├── views.py           # upload, chat, auth endpoints
│       ├── serializers.py
│       ├── urls.py
│       ├── agent/
│       │   ├── graph.py       # LangGraph agent (4-way routing)
│       │   ├── embeddings.py  # sentence-transformers singleton
│       │   └── vector_store.py # FAISS index management
│       └── tests/
│           └── test_e2e.py    # 8 end-to-end tests
└── frontend/
    ├── app.py                 # Streamlit UI
    └── requirements.txt
```

---

## Setup

### Prerequisites

- Python 3.10+
- An [Anthropic API key](https://console.anthropic.com)

### 1. Backend

```bash
cd backend

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env and set ANTHROPIC_API_KEY=your-key-here

# Apply migrations
python manage.py migrate

# Start the server
python manage.py runserver
```

The backend runs at `http://127.0.0.1:8000`.

### 2. Frontend

Open a **second terminal**:

```bash
cd frontend

python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

pip install -r requirements.txt

streamlit run app.py
```

The UI opens at `http://localhost:8501`.

---

## Environment Variables (`backend/.env`)

| Variable | Description |
|---|---|
| `ANTHROPIC_API_KEY` | Your Anthropic API key (required) |
| `SECRET_KEY` | Django secret key |
| `DEBUG` | `True` for development, `False` for production |
| `ALLOWED_HOSTS` | Comma-separated list of allowed hosts |

---

## API Endpoints

| Method | URL | Auth | Description |
|---|---|---|---|
| POST | `/api/auth/register/` | None | Register a new user, returns token |
| POST | `/api/auth/login/` | None | Login, returns token |
| GET | `/api/documents/` | Token | List uploaded documents |
| POST | `/api/documents/` | Token | Upload and ingest a document |
| DELETE | `/api/documents/<id>/` | Token | Delete document and remove its vectors |
| POST | `/api/chat/` | Token | Send a message, get agent response |
| GET | `/api/conversations/` | Token | List conversations |
| GET | `/api/conversations/<id>/messages/` | Token | Get messages in a conversation |

### Chat request / response

**Request**
```json
POST /api/chat/
{
  "query": "What is the shipping address and what is the weather there?",
  "conversation_id": 3
}
```

**Response**
```json
{
  "conversation_id": 3,
  "answer": "The shipping address is 123 Main St, Noida. Current weather: 28°C, partly cloudy.",
  "intent": "both",
  "sources": [
    {
      "document_title": "Invoice_Oct2024.pdf",
      "chunk_index": 2,
      "text": "Ship to: 123 Main St, Noida - 201301..."
    }
  ],
  "message_id": 17
}
```

---

## Running Tests

```bash
cd backend
source venv/bin/activate
python manage.py test api.tests.test_e2e --verbosity=2
```

The suite runs **offline** (all LLM calls and the weather API are mocked). The LangGraph graph itself executes for real in every test.

| Test | Path covered | What it verifies |
|---|---|---|
| `GeneralFlowTest` | `general` | Basic flow, DB persistence |
| `WeatherFlowTest::test_weather_query_invokes_wttr_api` | `weather` | wttr.in called, URL verified |
| `WeatherFlowTest::test_weather_tool_invoked_mid_conversation` | `weather` (turn 2 of 2) | Tool invoked mid-conversation |
| `WeatherFlowTest::test_weather_failure_does_not_crash_agent` | `weather` (error) | Graceful degradation |
| `RAGFlowTest::test_rag_query_returns_sources` | `rag` | FAISS searched, sources in response |
| `RAGFlowTest::test_rag_no_chunks_found_still_returns_200` | `rag` (empty) | No 500 on empty index |
| `BothFlowTest::test_both_invokes_faiss_and_weather_api` | `both` | FAISS + wttr.in both invoked |
| `AuthGateTest` | — | 401 without token |

---

## Usage

1. Open `http://localhost:8501`
2. Register or log in
3. Upload a PDF or TXT file from the sidebar — it is ingested into the vector store immediately
4. Start chatting:
   - Ask about document content → agent uses RAG
   - Ask about weather → agent calls wttr.in live
   - Ask about both in one message → agent runs both tools
   - Ask general knowledge questions → answered directly

Source citations appear as expandable sections below each assistant response.
