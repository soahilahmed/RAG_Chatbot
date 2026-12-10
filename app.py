
import streamlit as st

from document_loader import load_document
from text_splitter import split_documents
from embeddings import get_embedding_model
from vector_store import create_vector_store
from rag_pipeline import ask_question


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

/* App background */
.stApp {
    background: #212121;
    color: #eeeeee;
}

/* Hide Streamlit branding */
#MainMenu, footer {
    visibility: hidden;
}

/* Main content */
.block-container {
    max-width: 850px;
    padding-top: 2rem;
    padding-bottom: 7rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #171717;
    border-right: 1px solid #303030;
}

/* Chat messages */
[data-testid="stChatMessage"] {
    background: transparent;
    border: none;
    padding: 12px 5px;
}

/* Chat input */
[data-testid="stChatInput"] {
    background: #303030;
    border: 1px solid #555555;
    border-radius: 18px;
}

/* Chat input text */
[data-testid="stChatInput"] textarea {
    color: white !important;
}

/* Sidebar buttons */
.stButton button {
    border-radius: 10px;
    border: 1px solid #444444;
    background: #252525;
    color: white;
}

.stButton button:hover {
    border-color: #888888;
    background: #333333;
}

/* Expander */
[data-testid="stExpander"] {
    border: 1px solid #444444;
    border-radius: 10px;
}

/* Welcome heading */
.welcome-title {
    text-align: center;
    font-size: 30px;
    font-weight: 600;
    margin-top: 150px;
    color: #eeeeee;
}

.welcome-subtitle {
    text-align: center;
    color: #999999;
    font-size: 15px;
}

/* Small status text */
.status-text {
    color: #999999;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------
# 3. Session State
# --------------------------------

if "vector_db" not in st.session_state:
    st.session_state.vector_db = None

if "messages" not in st.session_state:
    st.session_state.messages = []

if "uploaded_names" not in st.session_state:
    st.session_state.uploaded_names = []


# --------------------------------
# 4. Embedding Model
# --------------------------------

@st.cache_resource
def load_embeddings():
    return get_embedding_model()


# --------------------------------
# 5. Process Uploaded Documents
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


# --------------------------------
# 6. Show Sources
# --------------------------------

def show_sources(sources):

    if sources:

        with st.expander("📚 View sources"):

            for i, source in enumerate(sources, 1):

                st.markdown(
                    f"**{i}. {source['source']}**"
                )

                st.caption(
                    f"Page: {source['page']}"
                )

                st.write(
                    source["content"][:250]
                )

                st.divider()


# --------------------------------
# 7. Sidebar
# --------------------------------

with st.sidebar:

    st.markdown("## 🧠 DocuMind AI")

    st.caption("Your document assistant")

    st.divider()

    if st.button("＋ New Chat", use_container_width=True):

        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### 📄 Your Documents")

    if st.session_state.uploaded_names:

        for name in st.session_state.uploaded_names:
            st.caption(f"📄 {name}")

    else:

        st.caption("No documents uploaded.")

    st.divider()

    st.caption("Gemini • LangChain • FAISS")


# --------------------------------
# 8. Main Chat Area
# --------------------------------

if not st.session_state.messages:

    st.markdown(
        '<div class="welcome-title">How can I help you today?</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="welcome-subtitle">'
        'Upload a document or ask a question about your files.'
        '</div>',
        unsafe_allow_html=True
    )


# --------------------------------
# 9. Display Chat History
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message["role"] == "assistant":

            show_sources(
                message.get("sources", [])
            )


# --------------------------------
# 10. Chat Input + Attachment
# --------------------------------

prompt = st.chat_input(
    "Ask anything...",
    accept_file="multiple",
    file_type=["pdf", "txt"]
)


if prompt:

    question = prompt.text.strip()
    files = prompt.files

    # Process attached files
    if files:

        try:

            with st.spinner("Reading your documents..."):

                process_files(files)

            st.session_state.messages.append({
                "role": "assistant",
                "content": (
                    "Your document is ready! "
                    "You can now ask questions about it."
                ),
                "sources": []
            })

        except Exception as e:

            st.error(f"Document processing error: {e}")

            st.stop()

    # Ask question if text is provided
    if question:

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        if st.session_state.vector_db is None:

            st.session_state.messages.append({
                "role": "assistant",
                "content": (
                    "Please attach and upload a PDF or TXT "
                    "document before asking document-based questions."
                ),
                "sources": []
            })

        else:

            try:

                with st.spinner("Thinking..."):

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

    st.rerun()
