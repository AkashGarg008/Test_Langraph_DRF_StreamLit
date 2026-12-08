"""
GenAI Assistant — Streamlit frontend
Connects to the Django/DRF backend at BACKEND_URL.
"""

import streamlit as st
import requests

BACKEND_URL = 'http://127.0.0.1:8000'

st.set_page_config(page_title='GenAI Assistant', page_icon='🤖', layout='wide')

# ── Session state defaults ──────────────────────────────────────────────────────

for key, default in {
    'token': None,
    'username': None,
    'conversation_id': None,
    'messages': [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def _headers():
    return {'Authorization': f'Token {st.session_state.token}'}


# ── Auth page ───────────────────────────────────────────────────────────────────

def show_auth():
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.title('🤖 GenAI Assistant')
        st.caption('AI-powered chat with document Q&A and real-time weather')
        st.divider()

        tab_login, tab_register = st.tabs(['Login', 'Register'])

        with tab_login:
            with st.form('login_form'):
                username = st.text_input('Username')
                password = st.text_input('Password', type='password')
                submitted = st.form_submit_button('Login', use_container_width=True)

            if submitted:
                resp = requests.post(
                    f'{BACKEND_URL}/api/auth/login/',
                    json={'username': username, 'password': password},
                    timeout=10,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    st.session_state.token = data['token']
                    st.session_state.username = data['username']
                    st.rerun()
                else:
                    st.error('Invalid username or password.')

        with tab_register:
            with st.form('register_form'):
                new_username = st.text_input('Username', key='reg_user')
                new_password = st.text_input('Password (min 6 chars)', type='password', key='reg_pass')
                confirm = st.text_input('Confirm password', type='password', key='reg_confirm')
                submitted_reg = st.form_submit_button('Register', use_container_width=True)

            if submitted_reg:
                if new_password != confirm:
                    st.error('Passwords do not match.')
                elif len(new_password) < 6:
                    st.error('Password must be at least 6 characters.')
                else:
                    resp = requests.post(
                        f'{BACKEND_URL}/api/auth/register/',
                        json={'username': new_username, 'password': new_password},
                        timeout=10,
                    )
                    if resp.status_code == 201:
                        data = resp.json()
                        st.session_state.token = data['token']
                        st.session_state.username = data['username']
                        st.success('Account created!')
                        st.rerun()
                    else:
                        err = resp.json()
                        st.error(str(err))


# ── Sidebar ─────────────────────────────────────────────────────────────────────

def show_sidebar():
    with st.sidebar:
        st.title('🤖 GenAI Assistant')
        st.caption(f'Logged in as **{st.session_state.username}**')

        if st.button('Logout', use_container_width=True):
            for key in ('token', 'username', 'conversation_id', 'messages'):
                st.session_state[key] = None if key != 'messages' else []
            st.rerun()

        st.divider()

        # ── Document upload ──
        st.subheader('📄 Upload Document')
        uploaded_file = st.file_uploader(
            'PDF or TXT',
            type=['pdf', 'txt'],
            label_visibility='collapsed',
            help='Max file size: 10 MB',
        )

        if uploaded_file:
            title = st.text_input('Title (optional)', placeholder=uploaded_file.name)
            if st.button('Upload & Ingest', use_container_width=True):
                with st.spinner('Ingesting...'):
                    resp = requests.post(
                        f'{BACKEND_URL}/api/documents/',
                        headers=_headers(),
                        files={'file': (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)},
                        data={'title': title or uploaded_file.name},
                        timeout=120,
                    )
                if resp.status_code == 201:
                    data = resp.json()
                    st.success(f"✅ Ingested **{data['title']}** — {data['chunk_count']} chunks")
                    st.rerun()
                else:
                    st.error(f"Upload failed: {resp.json().get('error', resp.text)}")

        st.divider()

        # ── Uploaded documents list ──
        st.subheader('📚 My Documents')
        try:
            resp = requests.get(f'{BACKEND_URL}/api/documents/', headers=_headers(), timeout=10)
            if resp.status_code == 200:
                docs = resp.json().get('results', [])
                if docs:
                    for doc in docs:
                        col_a, col_b = st.columns([4, 1])
                        with col_a:
                            st.caption(f"**{doc['title']}** · {doc['chunk_count']} chunks")
                        with col_b:
                            if st.button('🗑', key=f"del_{doc['id']}", help='Delete'):
                                requests.delete(
                                    f"{BACKEND_URL}/api/documents/{doc['id']}/",
                                    headers=_headers(),
                                    timeout=10,
                                )
                                st.rerun()
                else:
                    st.caption('No documents yet. Upload one above.')
        except Exception:
            st.caption('Could not load documents.')

        st.divider()

        # ── Conversation history ──
        st.subheader('💬 Conversations')
        if st.button('+ New conversation', use_container_width=True):
            st.session_state.conversation_id = None
            st.session_state.messages = []
            st.rerun()

        try:
            resp = requests.get(f'{BACKEND_URL}/api/conversations/', headers=_headers(), timeout=10)
            if resp.status_code == 200:
                convos = resp.json().get('results', [])
                for conv in convos[:10]:
                    label = conv['title'] or f"Conversation {conv['id']}"
                    is_active = conv['id'] == st.session_state.conversation_id
                    btn_label = f"{'▶ ' if is_active else ''}{label[:35]}"
                    if st.button(btn_label, key=f"conv_{conv['id']}", use_container_width=True):
                        # Load this conversation
                        msg_resp = requests.get(
                            f"{BACKEND_URL}/api/conversations/{conv['id']}/messages/",
                            headers=_headers(),
                            timeout=10,
                        )
                        if msg_resp.status_code == 200:
                            st.session_state.conversation_id = conv['id']
                            msgs = msg_resp.json().get('messages', [])
                            st.session_state.messages = [
                                {'role': m['role'], 'content': m['content'], 'sources': m.get('sources', []), 'intent': m.get('intent', '')}
                                for m in msgs
                            ]
                            st.rerun()
        except Exception:
            pass


# ── Chat intent badge ────────────────────────────────────────────────────────────

_INTENT_BADGE = {
    'rag':     '📄 Document Q&A',
    'weather': '🌤 Weather',
    'both':    '📄🌤 Doc + Weather',
    'general': '💬 General',
}


# ── Main chat interface ──────────────────────────────────────────────────────────

def show_chat():
    show_sidebar()

    st.title('💬 Chat')

    if not st.session_state.conversation_id:
        st.caption('Start a new conversation or select one from the sidebar.')
    else:
        st.caption(f'Conversation #{st.session_state.conversation_id}')

    # Display message history
    for msg in st.session_state.messages:
        with st.chat_message(msg['role']):
            st.markdown(msg['content'])

            # Show intent badge + source citations for assistant messages
            if msg['role'] == 'assistant':
                intent = msg.get('intent', '')
                sources = msg.get('sources', [])

                cols = st.columns([3, 1]) if intent else [st]
                if intent:
                    cols[1].markdown(f"`{_INTENT_BADGE.get(intent, intent)}`")

                if sources:
                    with st.expander(f'📚 {len(sources)} source(s) used'):
                        for i, src in enumerate(sources, 1):
                            st.markdown(f"**{i}. {src.get('document_title', 'Unknown')}** — chunk {src.get('chunk_index', '?')}")
                            st.code(src.get('text', '')[:350], language=None)

    # Chat input
    if prompt := st.chat_input('Ask anything — about your documents, weather, or general questions...'):
        # Append and render user message immediately
        st.session_state.messages.append({'role': 'user', 'content': prompt, 'sources': [], 'intent': ''})
        with st.chat_message('user'):
            st.markdown(prompt)

        # Call backend
        with st.chat_message('assistant'):
            with st.spinner('Thinking...'):
                try:
                    resp = requests.post(
                        f'{BACKEND_URL}/api/chat/',
                        headers={**_headers(), 'Content-Type': 'application/json'},
                        json={
                            'query': prompt,
                            'conversation_id': st.session_state.conversation_id,
                        },
                        timeout=120,
                    )
                except requests.exceptions.ConnectionError:
                    st.error('Cannot connect to backend. Is the server running on port 8000?')
                    st.stop()

            if resp.status_code == 200:
                data = resp.json()
                answer = data['answer']
                intent = data.get('intent', '')
                sources = data.get('sources', [])

                st.session_state.conversation_id = data['conversation_id']

                st.markdown(answer)

                if intent:
                    st.markdown(f"`{_INTENT_BADGE.get(intent, intent)}`")

                if sources:
                    with st.expander(f'📚 {len(sources)} source(s) used'):
                        for i, src in enumerate(sources, 1):
                            st.markdown(f"**{i}. {src.get('document_title', 'Unknown')}** — chunk {src.get('chunk_index', '?')}")
                            st.code(src.get('text', '')[:350], language=None)

                # Persist to session state
                st.session_state.messages.append({
                    'role': 'assistant',
                    'content': answer,
                    'sources': sources,
                    'intent': intent,
                })
            else:
                try:
                    err = resp.json().get('error', resp.text)
                except Exception:
                    err = resp.text or f'Server error (HTTP {resp.status_code})'
                st.error(f'Error: {err}')


# ── Entry point ─────────────────────────────────────────────────────────────────

if st.session_state.token:
    show_chat()
else:
    show_auth()
