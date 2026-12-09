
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
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------
# 2. Custom CSS
# --------------------------------

st.markdown("""
<style>

/* Main background */
.stApp {
    background: linear-gradient(
        135deg,
        #0b1020,
        #11182b,
        #17142c
    );
    color: #ffffff;
}

/* Hide default Streamlit decoration */
#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    background: transparent;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: #101729;
    border-right: 1px solid #28324a;
}

/* Main content spacing */
.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1150px;
}

/* Main heading */
.main-title {
    font-size: 38px;
    font-weight: 800;
    background: linear-gradient(
        90deg,
        #ffffff,
        #a78bfa,
        #60a5fa
    );
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 5px;
}

/* Subtitle */
.subtitle {
    color: #aab4ca;
    font-size: 15px;
}

/* Welcome card */
.welcome-card {
    background: linear-gradient(
        135deg,
        rgba(99, 102, 241, 0.15),
        rgba(139, 92, 246, 0.08)
    );
    border: 1px solid rgba(167, 139, 250, 0.25);
    border-radius: 18px;
    padding: 25px;
    margin-top: 20px;
    animation: fadeIn 0.8s ease;
}

/* Upload card */
.upload-card {
    background: rgba(30, 41, 59, 0.65);
    border: 1px dashed #8b75d7;
    border-radius: 16px;
    padding: 20px;
    text-align: center;
}

/* Buttons */
.stButton > button {
    background: linear-gradient(
        90deg,
        #7c3aed,
        #4f46e5
    );
    color: white;
    border: none;
    border-radius: 10px;
    padding: 10px 20px;
    font-weight: 600;
    transition: all 0.3s ease;
}

.stButton > button:hover {
    transform: translateY(-2px);
    box-shadow: 0 5px 20px rgba(124, 58, 237, 0.4);
    border: none;
}

/* Chat input */
.stChatInput textarea {
    background: #1b2540 !important;
    color: white !important;
    border: 1px solid #51418a !important;
    border-radius: 14px !important;
}

/* Chat message */
[data-testid="stChatMessage"] {
    background: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.12);
    border-radius: 15px;
    padding: 12px;
    margin-bottom: 12px;
    animation: fadeIn 0.4s ease;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: rgba(30, 41, 59, 0.5);
    border: 1px dashed #7863bd;
    border-radius: 14px;
    padding: 12px;
}

/* Metric card */
.info-card {
    background: #1b2540;
    border: 1px solid #303b59;
    border-radius: 12px;
    padding: 15px;
}

/* Animation */
@keyframes fadeIn {
    from {
        opacity: 0;
        transform: translateY(10px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Animated loading dots */
.loading-dots {
    display: inline-flex;
    gap: 5px;
}

.loading-dots span {
    width: 8px;
    height: 8px;
    background: #a78bfa;
    border-radius: 50%;
    animation: bounce 0.7s infinite alternate;
}

.loading-dots span:nth-child(2) {
    animation-delay: 0.2s;
}

.loading-dots span:nth-child(3) {
    animation-delay: 0.4s;
}

@keyframes bounce {
    to {
        transform: translateY(-7px);
        opacity: 0.5;
    }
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
# 4. Load Embedding Model Once
# --------------------------------

@st.cache_resource
def load_embeddings():
    return get_embedding_model()


# --------------------------------
# 5. Sidebar
# --------------------------------

with st.sidebar:

    st.markdown("""
    <h2 style="color:#c4b5fd;">
        🧠 DocuMind AI
    </h2>
    <p style="color:#94a3b8;">
        Intelligent Document Assistant
    </p>
    """, unsafe_allow_html=True)

    st.divider()

    st.markdown("### ➕ New Chat")

    if st.button("Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.markdown("### 📁 Upload Documents")

    uploaded_files = st.file_uploader(
        "Choose PDF or TXT files",
        type=["pdf", "txt"],
        accept_multiple_files=True,
        help="Upload one or multiple documents."
    )

    if st.button(
        "⚡ Process Documents",
        use_container_width=True
    ):

        if not uploaded_files:
            st.warning("Please upload a document first.")

        else:

            try:

                with st.spinner("Processing your documents..."):

                    all_documents = []

                    # Load all uploaded files
                    for file in uploaded_files:
                        docs = load_document(file)
                        all_documents.extend(docs)

                    # Split documents into chunks
                    chunks = split_documents(all_documents)

                    # Load embedding model
                    embedding_model = load_embeddings()

                    # Create FAISS database
                    vector_db = create_vector_store(
                        chunks,
                        embedding_model
                    )

                    # Save database in session
                    st.session_state.vector_db = vector_db

                    st.session_state.uploaded_names = [
                        file.name for file in uploaded_files
                    ]

                    # Reset old conversation for new documents
                    st.session_state.messages = []

                st.success("Documents processed successfully!")

            except Exception as e:
                st.error(f"Processing error: {e}")

    st.divider()

    st.markdown("### 📚 Uploaded Files")

    if st.session_state.uploaded_names:

        for name in st.session_state.uploaded_names:
            st.markdown(f"📄 {name}")

    else:
        st.caption("No documents processed yet.")

    st.divider()

    st.caption("Powered by LangChain • FAISS • Gemini")


# --------------------------------
# 6. Main Header
# --------------------------------

st.markdown(
    '<div class="main-title">DocuMind AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Your intelligent assistant for understanding documents.'
    '</div>',
    unsafe_allow_html=True
)

st.write("")


# --------------------------------
# 7. Document Status
# --------------------------------

if st.session_state.vector_db is not None:

    st.success("🟢 Your documents are ready. Ask your questions!")

else:

    st.markdown("""
    <div class="welcome-card">
        <h2 style="color:white;">
            Welcome! 👋
        </h2>
        <p style="color:#cbd5e1;">
            Upload your PDF or TXT documents from the sidebar
            to start an intelligent conversation with your files.
        </p>
        <p style="color:#a78bfa;">
            ✨ Ask questions • 🔍 Find information • 📖 Understand documents
        </p>
    </div>
    """, unsafe_allow_html=True)


# --------------------------------
# 8. Welcome Suggestions
# --------------------------------

if (
    st.session_state.vector_db is not None
    and not st.session_state.messages
):

    st.markdown("### ✨ Try asking something")

    col1, col2 = st.columns(2)

    with col1:

        if st.button(
            "📖 Summarize this document",
            use_container_width=True
        ):
            st.session_state.messages.append({
                "role": "user",
                "content": "Summarize this document."
            })

            st.rerun()

    with col2:

        if st.button(
            "🔍 What are the main topics?",
            use_container_width=True
        ):
            st.session_state.messages.append({
                "role": "user",
                "content": "What are the main topics in this document?"
            })

            st.rerun()


# --------------------------------
# 9. Display Chat History
# --------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Show sources for assistant messages
        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                with st.expander("📚 View Document Sources"):

                    for i, source in enumerate(sources, start=1):

                        st.markdown(
                            f"**Source {i}: {source['source']}**"
                        )

                        st.caption(
                            f"Page: {source['page']}"
                        )

                        st.write(
                            source["content"][:500]
                        )

                        st.divider()


# --------------------------------
# 10. Chat Input
# --------------------------------

if st.session_state.vector_db is not None:

    question = st.chat_input(
        "Ask anything about your documents..."
    )

    if question:

        # Save user question
        st.session_state.messages.append({
            "role": "user",
            "content": question
        })

        # Display user message
        with st.chat_message("user"):
            st.markdown(question)

        # Generate AI answer
        with st.chat_message("assistant"):

            with st.spinner("🧠 Thinking and searching documents..."):

                try:

                    result = ask_question(
                        question,
                        st.session_state.vector_db
                    )

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    # Show sources
                    if sources:

                        with st.expander("📚 View Document Sources"):

                            for i, source in enumerate(
                                sources,
                                start=1
                            ):

                                st.markdown(
                                    f"**Source {i}: {source['source']}**"
                                )

                                st.caption(
                                    f"Page: {source['page']}"
                                )

                                st.write(
                                    source["content"][:500]
                                )

                                st.divider()

                    # Save assistant response
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources
                    })

                except Exception as e:

                    st.error(f"AI Error: {e}")

else:

    st.info(
        "👈 Upload and process a document to start chatting."
    )


# --------------------------------
# 11. Footer
# --------------------------------

st.markdown("""
<br><br>
<div style="
    text-align:center;
    color:#64748b;
    font-size:12px;
    padding:15px;
">
    DocuMind AI | Built with Python, Streamlit,
    LangChain, FAISS and Gemini
</div>
""", unsafe_allow_html=True)
