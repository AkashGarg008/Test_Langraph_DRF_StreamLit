from django.urls import path
from . import views

urlpatterns = [
    # Auth
    path('api/auth/register/', views.register, name='register'),
    path('api/auth/login/',    views.login,    name='login'),

    # Documents
    path('api/documents/',        views.documents,       name='documents'),
    path('api/documents/<int:pk>/', views.document_detail, name='document-detail'),

    # Chat
    path('api/chat/',                                        views.chat,                 name='chat'),
    path('api/conversations/',                               views.conversations,         name='conversations'),
    path('api/conversations/<int:conversation_id>/messages/', views.conversation_history, name='conversation-history'),
]
