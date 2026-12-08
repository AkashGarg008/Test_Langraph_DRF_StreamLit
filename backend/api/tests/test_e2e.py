"""
End-to-end tests for the LangGraph agent.

Each test drives the full pipeline:
  HTTP POST /api/chat/  →  auth  →  conversation  →  LangGraph graph
  →  node(s) execute  →  DB save  →  JSON response

External dependencies are mocked (LLM API, wttr.in, FAISS/embeddings)
so the suite runs offline without a GPU or Anthropic key.  The LangGraph
graph itself — state management, node dispatch, conditional routing — runs
for real in every test.

Run:
    cd backend
    python manage.py test api.tests.test_e2e --verbosity=2
"""

from unittest.mock import MagicMock, patch

from django.contrib.auth.models import User
from django.test import TestCase
from rest_framework.authtoken.models import Token
from rest_framework.test import APIClient

from api.models import Conversation, Document, DocumentChunk, Message


# ── Helpers ────────────────────────────────────────────────────────────────────

def _llm(text: str):
    """Minimal mock of a ChatAnthropic response with a text content block."""
    m = MagicMock()
    m.content = [{"type": "text", "text": text}]
    return m


WTTR_JSON = {
    "current_condition": [{
        "weatherDesc": [{"value": "Partly cloudy"}],
        "temp_C": "22",
        "FeelsLikeC": "21",
        "humidity": "60",
        "windspeedKmph": "12",
    }]
}

ZERO_VEC = [0.0] * 384  # dummy embedding vector (all-MiniLM-L6-v2 is 384-dim)


# ── Base class ─────────────────────────────────────────────────────────────────

class AgentE2EBase(TestCase):
    def setUp(self):
        self.user = User.objects.create_user(username="e2e_user", password="e2e_pass123")
        self.token, _ = Token.objects.get_or_create(user=self.user)
        self.client = APIClient()
        self.client.credentials(HTTP_AUTHORIZATION=f"Token {self.token.key}")

    def chat(self, query: str, conversation_id=None):
        payload = {"query": query}
        if conversation_id:
            payload["conversation_id"] = conversation_id
        return self.client.post("/api/chat/", payload, format="json")


# ── Test cases ─────────────────────────────────────────────────────────────────

class GeneralFlowTest(AgentE2EBase):
    """
    Path: classify → "general" → generate_node → answer
    No external tools are invoked.
    """

    def test_general_query_returns_answer(self):
        fast = MagicMock()
        fast.invoke.return_value = _llm("general")

        main = MagicMock()
        main.invoke.return_value = _llm("The capital of France is Paris.")

        with patch("api.agent.graph._get_fast_llm", return_value=fast), \
             patch("api.agent.graph._get_main_llm", return_value=main):
            resp = self.chat("What is the capital of France?")

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["intent"], "general")
        self.assertIn("Paris", data["answer"])
        self.assertIsNotNone(data["conversation_id"])

        # Both messages persisted to DB
        conv = Conversation.objects.get(pk=data["conversation_id"])
        self.assertEqual(conv.messages.count(), 2)
        roles = list(conv.messages.values_list("role", flat=True))
        self.assertIn("user", roles)
        self.assertIn("assistant", roles)


class WeatherFlowTest(AgentE2EBase):
    """
    Path: classify → "weather" → weather_node (wttr.in) → generate_node → answer
    Primary external-tool test.
    """

    def test_weather_query_invokes_wttr_api(self):
        """Agent calls wttr.in in response to a weather query."""
        fast = MagicMock()
        fast.invoke.side_effect = [
            _llm("weather"),   # classify_node
            _llm("London"),    # weather_node: location extraction
        ]
        main = MagicMock()
        main.invoke.return_value = _llm("London is currently 22°C and partly cloudy.")

        mock_resp = MagicMock()
        mock_resp.json.return_value = WTTR_JSON
        mock_resp.raise_for_status = MagicMock()

        with patch("api.agent.graph._get_fast_llm", return_value=fast), \
             patch("api.agent.graph._get_main_llm", return_value=main), \
             patch("api.agent.graph.http_requests.get", return_value=mock_resp) as mock_get:
            resp = self.chat("What is the current weather in London?")

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["intent"], "weather")
        self.assertIn("22", data["answer"])

        # Confirm the external API was actually called
        mock_get.assert_called_once()
        url_called = mock_get.call_args[0][0]
        self.assertIn("wttr.in", url_called)
        self.assertIn("London", url_called)

    def test_weather_tool_invoked_mid_conversation(self):
        """
        Verifies tool invocation happens mid-conversation (requirement: tool must
        be invoked mid-conversation in response to user intent).

        Turn 1: general question — no tool called.
        Turn 2: weather question — wttr.in invoked on the SAME conversation.
        """
        # --- Turn 1: general ---
        fast1 = MagicMock()
        fast1.invoke.return_value = _llm("general")
        main1 = MagicMock()
        main1.invoke.return_value = _llm("Hello! How can I help?")

        with patch("api.agent.graph._get_fast_llm", return_value=fast1), \
             patch("api.agent.graph._get_main_llm", return_value=main1):
            resp1 = self.chat("Hello, can you help me?")

        self.assertEqual(resp1.status_code, 200)
        conv_id = resp1.json()["conversation_id"]

        # --- Turn 2: weather, same conversation ---
        fast2 = MagicMock()
        fast2.invoke.side_effect = [_llm("weather"), _llm("Delhi")]
        main2 = MagicMock()
        main2.invoke.return_value = _llm("Delhi is currently 35°C, partly cloudy.")

        mock_resp = MagicMock()
        mock_resp.json.return_value = WTTR_JSON
        mock_resp.raise_for_status = MagicMock()

        with patch("api.agent.graph._get_fast_llm", return_value=fast2), \
             patch("api.agent.graph._get_main_llm", return_value=main2), \
             patch("api.agent.graph.http_requests.get", return_value=mock_resp) as mock_get:
            resp2 = self.chat("What's the weather in Delhi?", conversation_id=conv_id)

        self.assertEqual(resp2.status_code, 200)
        data2 = resp2.json()

        # Same conversation — tool was invoked on the second turn
        self.assertEqual(data2["conversation_id"], conv_id)
        self.assertEqual(data2["intent"], "weather")
        mock_get.assert_called_once()
        self.assertIn("wttr.in", mock_get.call_args[0][0])

        # Conversation now holds 4 messages (2 turns × user + assistant)
        conv = Conversation.objects.get(pk=conv_id)
        self.assertEqual(conv.messages.count(), 4)

    def test_weather_failure_does_not_crash_agent(self):
        """If wttr.in is unreachable, the agent still returns an answer (graceful degradation)."""
        fast = MagicMock()
        fast.invoke.side_effect = [_llm("weather"), _llm("SomeCity")]
        main = MagicMock()
        main.invoke.return_value = _llm("I could not fetch the weather right now.")

        mock_resp = MagicMock()
        mock_resp.raise_for_status.side_effect = Exception("connection error")

        with patch("api.agent.graph._get_fast_llm", return_value=fast), \
             patch("api.agent.graph._get_main_llm", return_value=main), \
             patch("api.agent.graph.http_requests.get", return_value=mock_resp):
            resp = self.chat("What's the weather in SomeCity?")

        # Agent should still return 200 — weather_node catches exceptions internally
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(resp.json()["intent"], "weather")


class RAGFlowTest(AgentE2EBase):
    """
    Path: classify → "rag" → retrieve_node (FAISS) → generate_node → answer + sources
    """

    def setUp(self):
        super().setUp()
        self.doc = Document.objects.create(
            user=self.user,
            title="PlayStation Invoice",
            content="The PlayStation 5 is billed to John Doe at 123 Main St, Noida.",
            file_type="txt",
        )
        self.chunk = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            chunk_text="The PlayStation 5 is billed to John Doe at 123 Main St, Noida.",
            faiss_id=1,
        )

    def test_rag_query_returns_sources(self):
        fast = MagicMock()
        fast.invoke.return_value = _llm("rag")

        main = MagicMock()
        main.invoke.return_value = _llm(
            "According to the invoice, the PlayStation is billed to John Doe."
        )

        with patch("api.agent.graph._get_fast_llm", return_value=fast), \
             patch("api.agent.graph._get_main_llm", return_value=main), \
             patch("api.agent.graph.embed_query", return_value=ZERO_VEC), \
             patch("api.agent.graph.search", return_value=[self.chunk.pk]):
            resp = self.chat("To whom is the PlayStation billed?")

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["intent"], "rag")
        self.assertGreater(len(data["sources"]), 0)
        self.assertEqual(data["sources"][0]["document_title"], "PlayStation Invoice")
        self.assertIn("John Doe", data["answer"])

    def test_rag_no_chunks_found_still_returns_200(self):
        """FAISS finds nothing — agent returns a helpful message, not a 500."""
        fast = MagicMock()
        fast.invoke.return_value = _llm("rag")

        main = MagicMock()
        main.invoke.return_value = _llm("No matching documents found. Please ingest documents first.")

        with patch("api.agent.graph._get_fast_llm", return_value=fast), \
             patch("api.agent.graph._get_main_llm", return_value=main), \
             patch("api.agent.graph.embed_query", return_value=ZERO_VEC), \
             patch("api.agent.graph.search", return_value=[]):
            resp = self.chat("What does my document say?")

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["intent"], "rag")
        self.assertEqual(data["sources"], [])


class BothFlowTest(AgentE2EBase):
    """
    Path: classify → "both" → both_node (FAISS + wttr.in) → generate_node → answer + sources

    Tests the multi-intent path introduced to fix the bug where a combined
    document+weather query would skip either RAG or the weather tool.
    """

    def setUp(self):
        super().setUp()
        self.doc = Document.objects.create(
            user=self.user,
            title="Shipping Invoice",
            content="Ship to: Raj Nagar Extension, Ghaziabad, UP - 201017.",
            file_type="txt",
        )
        self.chunk = DocumentChunk.objects.create(
            document=self.doc,
            chunk_index=0,
            chunk_text="Ship to: Raj Nagar Extension, Ghaziabad, UP - 201017.",
            faiss_id=2,
        )

    def test_both_invokes_faiss_and_weather_api(self):
        """Both RAG retrieval AND wttr.in must be called for a combined query."""
        fast = MagicMock()
        fast.invoke.side_effect = [
            _llm("both"),                     # classify_node
            _llm("Raj Nagar Extension"),       # weather_node: location extraction
        ]
        main = MagicMock()
        main.invoke.return_value = _llm(
            "The shipping address is Raj Nagar Extension. Current weather: 22°C, partly cloudy."
        )

        mock_resp = MagicMock()
        mock_resp.json.return_value = WTTR_JSON
        mock_resp.raise_for_status = MagicMock()

        with patch("api.agent.graph._get_fast_llm", return_value=fast), \
             patch("api.agent.graph._get_main_llm", return_value=main), \
             patch("api.agent.graph.embed_query", return_value=ZERO_VEC), \
             patch("api.agent.graph.search", return_value=[self.chunk.pk]), \
             patch("api.agent.graph.http_requests.get", return_value=mock_resp) as mock_get:
            resp = self.chat(
                "What is the shipping address and what is the current weather there?"
            )

        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["intent"], "both")

        # FAISS was queried (sources returned)
        self.assertGreater(len(data["sources"]), 0)
        self.assertEqual(data["sources"][0]["document_title"], "Shipping Invoice")

        # wttr.in was called (external tool invoked)
        mock_get.assert_called_once()
        self.assertIn("wttr.in", mock_get.call_args[0][0])

        # Answer addresses both parts of the query
        self.assertIn("Raj Nagar Extension", data["answer"])


class AuthGateTest(AgentE2EBase):
    """Auth is required — unauthenticated requests must be rejected."""

    def test_unauthenticated_chat_returns_401(self):
        unauth_client = APIClient()  # no token
        resp = unauth_client.post("/api/chat/", {"query": "hello"}, format="json")
        self.assertEqual(resp.status_code, 401)
