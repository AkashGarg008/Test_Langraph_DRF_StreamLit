"""
LangGraph agent with 3-way conditional routing:
  classify_intent
      ├── "rag"     → retrieve_docs → generate_answer → END
      ├── "weather" → get_weather   → generate_answer → END
      └── "general" ───────────────→ generate_answer → END

LLM: langchain-anthropic ChatAnthropic
  - claude-haiku-5-5  for fast intent classification
  - claude-sonnet-5-5 for final answer generation
External tool: wttr.in (no API key required)
"""

import os
import requests as http_requests
from typing import TypedDict

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langgraph.graph import StateGraph, END

from .embeddings import embed_query
from .vector_store import search


# ── State ──────────────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    query: str
    chat_history: list[dict]       # [{"role": "user"|"assistant", "content": "..."}]
    intent: str                    # "rag" | "weather" | "general"
    retrieved_chunks: list[dict]   # [{"text": ..., "document_title": ..., "chunk_index": ...}]
    weather_info: str
    answer: str
    sources: list[dict]            # [{"document_title": ..., "chunk_index": ..., "text": ...}]


# ── LLM singletons ─────────────────────────────────────────────────────────────

_llm_fast = None
_llm_main = None


def _get_fast_llm() -> ChatAnthropic:
    global _llm_fast
    if _llm_fast is None:
        _llm_fast = ChatAnthropic(
            model='claude-haiku-5-5',
            api_key=os.environ.get('ANTHROPIC_API_KEY'),
            max_tokens=20,
        )
    return _llm_fast


def _get_main_llm() -> ChatAnthropic:
    global _llm_main
    if _llm_main is None:
        _llm_main = ChatAnthropic(
            model='claude-sonnet-5-5',
            api_key=os.environ.get('ANTHROPIC_API_KEY'),
            max_tokens=4096,
        )
    return _llm_main


# ── Node: classify intent ───────────────────────────────────────────────────────

def classify_node(state: AgentState) -> dict:
    """Use a fast LLM call to classify query into rag / weather / general."""
    llm = _get_fast_llm()
    prompt = f"""Classify this query into exactly one category:
- rag: the user is asking about content in uploaded documents or stored files
- weather: the user is asking about weather conditions for a specific location
- general: everything else (knowledge, math, greetings, advice, etc.)

Query: {state['query']}

Reply with exactly one word: rag, weather, or general"""

    response = llm.invoke([HumanMessage(content=prompt)])
    intent = response.content.strip().lower().split()[0]
    if intent not in ('rag', 'weather', 'general'):
        intent = 'general'
    return {'intent': intent}


# ── Node: retrieve documents (RAG path) ────────────────────────────────────────

def retrieve_node(state: AgentState) -> dict:
    """Embed the query, search FAISS, fetch matching DocumentChunks from DB."""
    from api.models import DocumentChunk  # import here to avoid circular imports at module load

    query_vec = embed_query(state['query'])
    chunk_ids = search(query_vec, top_k=5)

    if not chunk_ids:
        return {'retrieved_chunks': [], 'sources': []}

    chunks = list(DocumentChunk.objects.select_related('document').filter(id__in=chunk_ids))

    retrieved_chunks = [
        {'text': c.chunk_text, 'document_title': c.document.title, 'chunk_index': c.chunk_index}
        for c in chunks
    ]
    sources = [
        {'document_title': c.document.title, 'chunk_index': c.chunk_index, 'text': c.chunk_text[:400]}
        for c in chunks
    ]

    return {'retrieved_chunks': retrieved_chunks, 'sources': sources}


# ── Node: get weather (weather path) ───────────────────────────────────────────

def weather_node(state: AgentState) -> dict:
    """Extract location from query then call wttr.in for current conditions."""
    # Step 1: extract location name
    llm = _get_fast_llm()
    loc_resp = llm.invoke([
        HumanMessage(content=f"Extract only the city or location name from: '{state['query']}'. Reply with just the location name, nothing else.")
    ])
    location = loc_resp.content.strip().strip('"\'')

    # Step 2: call wttr.in (no API key needed)
    try:
        resp = http_requests.get(
            f'https://wttr.in/{location}?format=j1',
            timeout=10,
            headers={'User-Agent': 'GenAI-Assistant/1.0'},
        )
        resp.raise_for_status()
        data = resp.json()
        cc = data['current_condition'][0]
        weather_info = (
            f"Current weather in {location}: {cc['weatherDesc'][0]['value']}, "
            f"{cc['temp_C']}°C (feels like {cc['FeelsLikeC']}°C), "
            f"humidity {cc['humidity']}%, wind {cc['windspeedKmph']} km/h"
        )
    except Exception as e:
        weather_info = f"Could not fetch weather for '{location}': {e}"

    return {'weather_info': weather_info}


# ── Node: generate final answer ─────────────────────────────────────────────────

def generate_node(state: AgentState) -> dict:
    """Generate the final answer using conversation history + any retrieved context."""
    llm = _get_main_llm()

    # Build system prompt with context
    system_parts = ["You are a helpful, concise AI assistant."]

    if state['intent'] == 'rag' and state.get('retrieved_chunks'):
        docs_text = '\n\n---\n\n'.join(c['text'] for c in state['retrieved_chunks'])
        system_parts.append(
            f"Answer based on the following document excerpts:\n\n{docs_text}\n\n"
            "If the excerpts don't contain enough information, say so clearly."
        )
    elif state['intent'] == 'weather' and state.get('weather_info'):
        system_parts.append(f"Use this real-time weather data:\n{state['weather_info']}")
    elif state['intent'] == 'rag' and not state.get('retrieved_chunks'):
        system_parts.append(
            "No document chunks were found. Tell the user no matching documents exist "
            "and suggest they upload and ingest documents first."
        )

    system = '\n\n'.join(system_parts)

    # Reconstruct message list from chat history
    messages = [SystemMessage(content=system)]
    for msg in state.get('chat_history', [])[-8:]:  # keep last 8 turns
        if msg['role'] == 'user':
            messages.append(HumanMessage(content=msg['content']))
        else:
            messages.append(AIMessage(content=msg['content']))
    messages.append(HumanMessage(content=state['query']))

    response = llm.invoke(messages)
    return {'answer': response.content}


# ── Routing function ────────────────────────────────────────────────────────────

def route_intent(state: AgentState) -> str:
    """Return the edge label matching the detected intent."""
    return state['intent']


# ── Build and compile graph ─────────────────────────────────────────────────────

_builder = StateGraph(AgentState)

_builder.add_node('classify', classify_node)
_builder.add_node('retrieve', retrieve_node)
_builder.add_node('weather', weather_node)
_builder.add_node('generate', generate_node)

_builder.set_entry_point('classify')

# Conditional branching — the core multi-step decision point
_builder.add_conditional_edges(
    'classify',
    route_intent,
    {
        'rag':     'retrieve',
        'weather': 'weather',
        'general': 'generate',
    },
)

_builder.add_edge('retrieve', 'generate')
_builder.add_edge('weather',  'generate')
_builder.add_edge('generate', END)

graph = _builder.compile()


# ── Public API ──────────────────────────────────────────────────────────────────

def run_agent(query: str, chat_history: list[dict]) -> dict:
    """
    Run the agent and return a dict with:
      - answer (str)
      - intent (str)
      - sources (list[dict])
    """
    initial_state: AgentState = {
        'query': query,
        'chat_history': chat_history,
        'intent': '',
        'retrieved_chunks': [],
        'weather_info': '',
        'answer': '',
        'sources': [],
    }
    result = graph.invoke(initial_state)
    return {
        'answer': result['answer'],
        'intent': result['intent'],
        'sources': result.get('sources', []),
    }
