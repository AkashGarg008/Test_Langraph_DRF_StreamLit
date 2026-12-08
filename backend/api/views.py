import io

from django.contrib.auth import authenticate
from django.contrib.auth.models import User
from rest_framework import status
from rest_framework.authtoken.models import Token
from rest_framework.decorators import api_view, permission_classes
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.response import Response
from django.conf import settings

from .models import Document, DocumentChunk, Conversation, Message
from .serializers import (
    RegisterSerializer, DocumentSerializer, ConversationSerializer, MessageSerializer
)
from .pagination import StandardPagination
from .agent.embeddings import embed_texts
from .agent.vector_store import add_vectors, remove_vectors
from .agent.graph import run_agent


# ── Auth ────────────────────────────────────────────────────────────────────────

@api_view(['POST'])
@permission_classes([AllowAny])
def register(request):
    serializer = RegisterSerializer(data=request.data)
    if serializer.is_valid():
        user = serializer.save()
        token, _ = Token.objects.get_or_create(user=user)
        return Response({'token': token.key, 'username': user.username}, status=status.HTTP_201_CREATED)
    return Response(serializer.errors, status=status.HTTP_400_BAD_REQUEST)


@api_view(['POST'])
@permission_classes([AllowAny])
def login(request):
    username = request.data.get('username', '').strip()
    password = request.data.get('password', '')
    user = authenticate(username=username, password=password)
    if user is None:
        return Response({'error': 'Invalid credentials'}, status=status.HTTP_401_UNAUTHORIZED)
    token, _ = Token.objects.get_or_create(user=user)
    return Response({'token': token.key, 'username': user.username})


# ── Documents ───────────────────────────────────────────────────────────────────

def _extract_text(raw: bytes, content_type: str) -> str:
    """Extract plain text from uploaded bytes. PDFs are parsed; others decoded as UTF-8."""
    if content_type == 'application/pdf':
        try:
            import pypdf
            reader = pypdf.PdfReader(io.BytesIO(raw))
            return '\n'.join(page.extract_text() or '' for page in reader.pages)
        except Exception:
            return ''
    return raw.decode('utf-8', errors='replace')


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    if not text:
        return []
    step = chunk_size - overlap
    return [text[i:i + chunk_size] for i in range(0, len(text), step) if text[i:i + chunk_size].strip()]


@api_view(['POST', 'GET'])
@permission_classes([IsAuthenticated])
def documents(request):
    if request.method == 'POST':
        return _upload_document(request)
    return _list_documents(request)


def _upload_document(request):
    f = request.FILES.get('file')
    if not f:
        return Response({'error': 'file is required'}, status=status.HTTP_400_BAD_REQUEST)

    max_size = getattr(settings, 'MAX_UPLOAD_SIZE', 10 * 1024 * 1024)
    if f.size > max_size:
        return Response({'error': 'File too large (max 10 MB)'}, status=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE)

    allowed = getattr(settings, 'ALLOWED_FILE_TYPES', [])
    if allowed and f.content_type not in allowed:
        return Response({'error': f'File type not allowed: {f.content_type}'}, status=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE)

    raw = f.read()
    content = _extract_text(raw, f.content_type)

    if not content.strip():
        return Response({'error': 'Could not extract text from the file'}, status=status.HTTP_422_UNPROCESSABLE_ENTITY)

    title = request.data.get('title', f.name)
    file_type = 'pdf' if f.content_type == 'application/pdf' else 'txt'
    doc = Document.objects.create(title=title, content=content, file_type=file_type, user=request.user)

    # Ingest into FAISS immediately after upload
    chunks = _chunk_text(content)
    if chunks:
        vectors = embed_texts(chunks)
        chunk_objects = []
        for idx, text in enumerate(chunks):
            obj = DocumentChunk(document=doc, chunk_index=idx, chunk_text=text, faiss_id=0)
            obj.save()
            obj.faiss_id = obj.pk
            obj.save(update_fields=['faiss_id'])
            chunk_objects.append(obj)
        add_vectors(vectors, [obj.pk for obj in chunk_objects])

    return Response({
        **DocumentSerializer(doc).data,
        'chunk_count': len(chunks),
        'message': f'Ingested {len(chunks)} chunks into vector store',
    }, status=status.HTTP_201_CREATED)


def _list_documents(request):
    qs = Document.objects.filter(user=request.user)
    paginator = StandardPagination()
    page = paginator.paginate_queryset(qs, request)
    return paginator.get_paginated_response(DocumentSerializer(page, many=True).data)


@api_view(['DELETE'])
@permission_classes([IsAuthenticated])
def document_detail(request, pk):
    try:
        doc = Document.objects.get(pk=pk, user=request.user)
    except Document.DoesNotExist:
        return Response({'error': 'Not found'}, status=status.HTTP_404_NOT_FOUND)

    # Remove vectors from FAISS before deleting
    chunk_ids = list(doc.chunks.values_list('faiss_id', flat=True))
    if chunk_ids:
        remove_vectors(chunk_ids)

    doc.delete()
    return Response(status=status.HTTP_204_NO_CONTENT)


# ── Chat ────────────────────────────────────────────────────────────────────────

@api_view(['POST'])
@permission_classes([IsAuthenticated])
def chat(request):
    """
    POST /api/chat/
    Body: { "query": "...", "conversation_id": <int|null> }
    Returns: { conversation_id, answer, intent, sources, message_id }
    """
    query = request.data.get('query', '').strip()
    if not query:
        return Response({'error': 'query is required'}, status=status.HTTP_400_BAD_REQUEST)

    conversation_id = request.data.get('conversation_id')

    # Get or create conversation
    if conversation_id:
        try:
            conversation = Conversation.objects.get(pk=conversation_id, user=request.user)
        except Conversation.DoesNotExist:
            return Response({'error': 'Conversation not found'}, status=status.HTTP_404_NOT_FOUND)
    else:
        conversation = Conversation.objects.create(user=request.user, title=query[:60])

    # Build recent chat history (last 10 messages) for agent context
    recent = list(conversation.messages.order_by('-created_at')[:10])[::-1]
    chat_history = [{'role': m.role, 'content': m.content} for m in recent]

    # Save user message
    Message.objects.create(conversation=conversation, role='user', content=query)

    # Run the LangGraph agent
    try:
        result = run_agent(query=query, chat_history=chat_history)
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return Response({'error': f'Agent error: {exc}'}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)

    # Save assistant message
    assistant_msg = Message.objects.create(
        conversation=conversation,
        role='assistant',
        content=result['answer'],
        sources=result['sources'],
        intent=result['intent'],
    )

    # Update conversation title if it's the first message
    if not conversation.title or conversation.title == query[:60]:
        conversation.title = query[:60]
        conversation.save(update_fields=['title', 'updated_at'])

    return Response({
        'conversation_id': conversation.id,
        'answer': result['answer'],
        'intent': result['intent'],
        'sources': result['sources'],
        'message_id': assistant_msg.id,
    }, status=status.HTTP_200_OK)


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def conversation_history(request, conversation_id):
    """GET /api/conversations/<id>/messages/ — all messages in a conversation."""
    try:
        conversation = Conversation.objects.get(pk=conversation_id, user=request.user)
    except Conversation.DoesNotExist:
        return Response({'error': 'Not found'}, status=status.HTTP_404_NOT_FOUND)

    messages = conversation.messages.all()
    return Response({
        'conversation_id': conversation.id,
        'title': conversation.title,
        'messages': MessageSerializer(messages, many=True).data,
    })


@api_view(['GET'])
@permission_classes([IsAuthenticated])
def conversations(request):
    """GET /api/conversations/ — list user's conversations."""
    qs = Conversation.objects.filter(user=request.user)
    paginator = StandardPagination()
    page = paginator.paginate_queryset(qs, request)
    return paginator.get_paginated_response(ConversationSerializer(page, many=True).data)
