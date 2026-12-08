"""
LangGraph agent with 4-way conditional routing:
  classify_intent
      ├── "rag"     → retrieve_docs              → generate_answer → END
      ├── "weather" → get_weather                → generate_answer → END
      ├── "both"    → retrieve_docs → get_weather → generate_answer → END
      └── "general" ──────────────────────────── → generate_answer → END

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
    intent: str                    # "rag" | "weather" | "both" | "general"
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


# ── Helper ─────────────────────────────────────────────────────────────────────

def _text(response) -> str:
    """Extract plain text from a ChatAnthropic response.
    response.content can be a str or a list of content blocks."""
    c = response.content
    if isinstance(c, str):
        return c
    for block in c:
        if isinstance(block, dict):
            if block.get('type') == 'text':
                return block.get('text', '')
        elif getattr(block, 'type', None) == 'text':
            return getattr(block, 'text', '')
    return ''


# ── Node: classify intent ───────────────────────────────────────────────────────

def classify_node(state: AgentState) -> dict:
    """Classify into rag / weather / both / general."""
    llm = _get_fast_llm()
    prompt = f"""Classify this query into exactly one category:
- "rag"     — asks ONLY about content in uploaded/stored documents or files
- "weather" — asks ONLY about current weather or temperature for a location
- "both"    — asks about BOTH document content AND weather (e.g. address from a file + weather there)
- "general" — everything else (knowledge, math, greetings, etc.)

Query: {state['query']}

Reply with exactly one word: rag, weather, both, or general"""

    response = llm.invoke([HumanMessage(content=prompt)])
    intent = _text(response).strip().lower().split()[0] if _text(response).strip() else 'general'
    if intent not in ('rag', 'weather', 'both', 'general'):
        intent = 'general'
    return {'intent': intent}


# ── Node: retrieve documents (RAG path) ────────────────────────────────────────

def retrieve_node(state: AgentState) -> dict:
    """Embed the query, search FAISS, fetch matching DocumentChunks from DB."""
    from api.models import DocumentChunk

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


# ── Node: get weather ───────────────────────────────────────────────────────────

def weather_node(state: AgentState) -> dict:
    """Extract location from query then call wttr.in for current conditions."""
    llm = _get_fast_llm()
    loc_resp = llm.invoke([
        HumanMessage(content=f"Extract only the city or location name from: '{state['query']}'. Reply with just the location name, nothing else.")
    ])
    location = _text(loc_resp).strip().strip('"\'')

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


# ── Node: retrieve + weather (both path) ───────────────────────────────────────

def both_node(state: AgentState) -> dict:
    """Run RAG retrieval AND weather lookup, merge results."""
    rag_result = retrieve_node(state)
    weather_result = weather_node(state)
    return {**rag_result, **weather_result}


# ── Node: generate final answer ─────────────────────────────────────────────────

def generate_node(state: AgentState) -> dict:
    """Generate the final answer using conversation history + any retrieved context."""
    llm = _get_main_llm()

    system_parts = [
        "You are a helpful, concise AI assistant.",
        "Trust the conversation history as fully accurate. "
        "Any facts stated in earlier turns were grounded in real retrieved data at that time. "
        "Never retract, apologize for, or contradict prior answers in this conversation.",
    ]

    if state.get('retrieved_chunks'):
        docs_text = '\n\n---\n\n'.join(c['text'] for c in state['retrieved_chunks'])
        system_parts.append(
            f"Use these document excerpts to answer questions about the uploaded content:\n\n{docs_text}"
        )

    if state.get('weather_info'):
        system_parts.append(
            f"Use this real-time weather data to answer weather questions:\n{state['weather_info']}"
        )

    if state['intent'] in ('rag', 'both') and not state.get('retrieved_chunks'):
        system_parts.append(
            "No matching document chunks were found. Tell the user and suggest they upload and ingest documents first."
        )

    system = '\n\n'.join(system_parts)

    messages = [SystemMessage(content=system)]
    for msg in state.get('chat_history', [])[-8:]:
        if msg['role'] == 'user':
            messages.append(HumanMessage(content=msg['content']))
        else:
            messages.append(AIMessage(content=msg['content']))
    messages.append(HumanMessage(content=state['query']))

    response = llm.invoke(messages)
    return {'answer': _text(response)}


# ── Routing function ────────────────────────────────────────────────────────────

def route_intent(state: AgentState) -> str:
    return state['intent']


# ── Build and compile graph ─────────────────────────────────────────────────────

_builder = StateGraph(AgentState)

_builder.add_node('classify', classify_node)
_builder.add_node('retrieve', retrieve_node)
_builder.add_node('weather',  weather_node)
_builder.add_node('both',     both_node)
_builder.add_node('generate', generate_node)

_builder.set_entry_point('classify')

_builder.add_conditional_edges(
    'classify',
    route_intent,
    {
        'rag':     'retrieve',
        'weather': 'weather',
        'both':    'both',
        'general': 'generate',
    },
)

_builder.add_edge('retrieve', 'generate')
_builder.add_edge('weather',  'generate')
_builder.add_edge('both',     'generate')
_builder.add_edge('generate', END)

graph = _builder.compile()


# ── Public API ──────────────────────────────────────────────────────────────────

def run_agent(query: str, chat_history: list[dict]) -> dict:
    """Run the agent. Returns answer, intent, sources."""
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
