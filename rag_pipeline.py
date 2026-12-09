
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Gemini LLM initialize
llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite"
)

# Prompt template
prompt = PromptTemplate(
    template="""
You are a document-based AI assistant.

Answer the user's question using ONLY the provided context.

If the answer is not available in the context, say:
"I could not find this information in the uploaded document."

Context:
{context}

Question:
{question}

Answer:
""",
    input_variables=["context", "question"]
)


# Function to ask questions
def ask_question(question, vector_db):

    # Search relevant chunks from FAISS
    docs = vector_db.similarity_search(
        question,
        k=3
    )

    if not docs:
        return {
            "answer": "No relevant information found.",
            "sources": []
        }

    # Combine retrieved text
    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Create final prompt
    final_prompt = prompt.format(
        context=context,
        question=question
    )

    # Generate answer using Gemini
    response = llm.invoke(final_prompt)

    # Collect source information
    sources = []

    for doc in docs:
        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "content": doc.page_content
        })

    return {
        "answer": response.text,
        "sources": sources
    }
