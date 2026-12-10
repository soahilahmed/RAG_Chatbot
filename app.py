
import streamlit as st

from document_loader import load_document
from text_splitter import split_documents
from embeddings import get_embedding_model
from vector_store import create_vector_store

from rag_pipeline import (
    ask_question,
    get_suggested_questions
)


# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="DocuMind AI",
    page_icon="🧠",
    layout="wide"
)



# --------------------------------
# 2. Custom CSS
# --------------------------------

st.markdown("""
<style>

.stApp {
    background: #212121 !important;
    color: #f5f5f5 !important;
}

[data-testid="stAppViewContainer"] {
    background: #212121 !important;
}

[data-testid="stHeader"] {
    background: #212121 !important;
}

#MainMenu, footer {
    visibility: hidden;
}

.block-container {
    max-width: 900px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #171717 !important;
    border-right: 1px solid #303030;
}

section[data-testid="stSidebar"] * {
    color: #f5f5f5 !important;
}

/* Main text */

.stMarkdown,
.stMarkdown p,
.stMarkdown span,
.stMarkdown li,
.stMarkdown h1,
.stMarkdown h2,
.stMarkdown h3,
[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] span {
    color: #f5f5f5 !important;
}

/* Chat messages */

[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none;
    padding: 12px 5px;
    color: #f5f5f5 !important;
}

/* Chat input */

[data-testid="stChatInput"] {
    background: #303030 !important;
    border: 1px solid #555555 !important;
    border-radius: 18px !important;
}

[data-testid="stChatInput"] textarea {
    color: #ffffff !important;
    background: transparent !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #bbbbbb !important;
}

/* Buttons */

.stButton button {
    background: #303030 !important;
    color: #ffffff !important;
    border: 1px solid #484848;
    border-radius: 12px;
    transition: 0.2s;
}

.stButton button:hover {
    background: #414141 !important;
    border-color: #888888;
    color: #ffffff !important;
}

/* Welcome screen */

.welcome-title {
    text-align: center;
    font-size: 30px;
    font-weight: 600;
    margin-top: 120px;
    color: #ffffff !important;
}

.welcome-subtitle {
    text-align: center;
    color: #bbbbbb !important;
    margin-bottom: 35px;
}

/* Sources expander */

[data-testid="stExpander"] {
    background: #292929 !important;
    border: 1px solid #555555;
    border-radius: 10px;
    color: #ffffff !important;
}

[data-testid="stExpander"] summary,
[data-testid="stExpander"] p {
    color: #ffffff !important;
}

/* Fix bottom chat area */

[data-testid="stBottom"] {
    background: #212121 !important;
}

[data-testid="stBottom"] > div {
    background: #212121 !important;
}

[data-testid="stChatInput"] {
    background: #303030 !important;
    border: 1px solid #666666 !important;
    border-radius: 18px !important;
}

[data-testid="stChatInput"] > div {
    background: #303030 !important;
    border-radius: 18px !important;
}

[data-testid="stChatInput"] textarea {
    background: #303030 !important;
    color: #ffffff !important;
    -webkit-text-fill-color: #ffffff !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #bbbbbb !important;
    -webkit-text-fill-color: #bbbbbb !important;
}

/* Fix file upload area */

[data-testid="stFileUploaderDropzone"] {
    background: #303030 !important;
    border: 1px dashed #777777 !important;
}

[data-testid="stFileUploaderDropzone"] * {
    color: #ffffff !important;
}

[data-testid="stFileUploaderDropzone"] button {
    background: #444444 !important;
    color: #ffffff !important;
    border: 1px solid #777777 !important;
}

/* Fix sidebar white area */

section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] {
    background: #303030 !important;
}

section[data-testid="stSidebar"] input,
section[data-testid="stSidebar"] textarea {
    background: #303030 !important;
    color: #ffffff !important;
}

/* Fix bottom toolbar */

[data-testid="stBottom"] * {
    color: #ffffff;
}


</style>
""", unsafe_allow_html=True)

# --------------------------------
# 3. Session State
# --------------------------------

defaults = {
    "vector_db": None,
    "messages": [],
    "uploaded_names": [],
    "suggestions": [],
    "pending_question": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# --------------------------------
# 4. Load Embeddings
# --------------------------------

@st.cache_resource
def load_embeddings():

    return get_embedding_model()


# --------------------------------
# 5. Process Documents
# --------------------------------

def process_files(files):

    all_documents = []

    for file in files:

        docs = load_document(file)

        all_documents.extend(docs)

    chunks = split_documents(all_documents)

    embedding_model = load_embeddings()

    vector_db = create_vector_store(
        chunks,
        embedding_model
    )

    st.session_state.vector_db = vector_db

    st.session_state.uploaded_names = [
        file.name for file in files
    ]

    # Generate document-specific suggestions
    st.session_state.suggestions = (
        get_suggested_questions(vector_db)
    )

    # Clear old chat for new documents
    st.session_state.messages = []


# --------------------------------
# 6. Display Sources
# --------------------------------

def show_sources(sources):

    if sources:

        with st.expander("📚 View document sources"):

            for i, source in enumerate(sources, start=1):

                st.markdown(
                    f"**{i}. {source['source']}**"
                )

                st.caption(
                    f"Page / Sheet / Slide: {source['page']}"
                )

                st.write(
                    source["content"][:300]
                )

                st.divider()


# --------------------------------
# 7. Ask AI
# --------------------------------

def generate_answer(question):

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:

        result = ask_question(
            question,
            st.session_state.vector_db
        )

        st.session_state.messages.append({
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"]
        })

    except Exception as e:

        st.session_state.messages.append({
            "role": "assistant",
            "content": f"Error: {e}",
            "sources": []
        })


# --------------------------------
# 8. Sidebar
# --------------------------------

with st.sidebar:

    st.markdown("## 🧠 DocuMind AI")

    st.caption("Your personal document assistant")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):

        st.session_state.messages = []
        st.session_state.pending_question = None
        st.rerun()

    st.divider()

    st.markdown("### 📁 Uploaded Documents")

    if st.session_state.uploaded_names:

        for name in st.session_state.uploaded_names:

            st.caption(f"📄 {name}")

    else:

        st.caption("No documents uploaded yet.")

    st.divider()

    if st.session_state.vector_db is not None:

        st.success("Documents ready")

    else:

        st.caption("Upload a document using the chatbox.")

    st.divider()

    st.caption("Gemini • LangChain • FAISS")


# --------------------------------
# 9. Welcome Screen
# --------------------------------

if not st.session_state.messages:

    st.markdown(
        '<div class="welcome-title">'
        'How can I help you today?'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="welcome-subtitle">'
        'Upload a document and start asking questions.'
        '</div>',
        unsafe_allow_html=True
    )


# --------------------------------
# 10. Chat History
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            show_sources(
                message.get("sources", [])
            )


# --------------------------------
# 11. AI Suggested Questions
# --------------------------------

if (
    st.session_state.vector_db is not None
    and not st.session_state.messages
    and st.session_state.suggestions
):

    st.markdown("#### ✨ You can ask")

    suggestions = st.session_state.suggestions

    for i in range(0, len(suggestions), 2):

        cols = st.columns(2)

        for j, col in enumerate(cols):

            index = i + j

            if index < len(suggestions):

                with col:

                    if st.button(
                        suggestions[index],
                        key=f"suggestion_{index}",
                        use_container_width=True
                    ):

                        st.session_state.pending_question = (
                            suggestions[index]
                        )


# --------------------------------
# 12. Chat Input with File Upload
# --------------------------------

chat_input = st.chat_input(
    "Message DocuMind...",
    accept_file="multiple",
    file_type=[
        "pdf",
        "txt",
        "docx",
        "xlsx",
        "xls",
        "csv",
        "pptx",
        "md",
        "json"
    ]
)


# --------------------------------
# 13. Handle Chat Input
# --------------------------------

if chat_input:

    question = chat_input.text.strip()
    uploaded_files = chat_input.files

    # Process attached documents
    if uploaded_files:

        try:

            with st.spinner("Reading and processing documents..."):

                process_files(uploaded_files)

            st.toast("Documents processed successfully!")

        except Exception as e:

            st.error(f"Document processing error: {e}")

            st.stop()

    # Ask question if user entered text
    if question:

        if st.session_state.vector_db is None:

            st.session_state.messages.append({
                "role": "assistant",
                "content": (
                    "Please upload a document first, "
                    "then ask your question."
                ),
                "sources": []
            })

        else:

            with st.spinner("Thinking..."):

                generate_answer(question)

    st.rerun()


# --------------------------------
# 14. Handle Suggestion Click
# --------------------------------

if st.session_state.pending_question:

    question = st.session_state.pending_question

    st.session_state.pending_question = None

    with st.spinner("Thinking..."):

        generate_answer(question)

    st.rerun()
