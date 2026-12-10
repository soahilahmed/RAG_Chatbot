
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

load_dotenv()


# --------------------------------
# 1. Gemini Model
# --------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.3
)


# --------------------------------
# 2. Prompt Template
# --------------------------------

prompt = PromptTemplate(
    template="""
You are DocuMind, a helpful document-based AI assistant.

Answer the user's question using ONLY the provided context.

IMPORTANT RULES:

1. Give a direct answer.
2. Do not start with "Based on the provided context".
3. Keep answers short and easy to understand.
4. For simple questions, answer in 1 to 3 sentences.
5. Use bullet points only when needed.
6. Give examples only if available in the context.
7. Do not repeat information.
8. Do not add unnecessary introductions.
9. Never invent information.
10. If the answer is not available, reply exactly:
"I could not find this information in the uploaded document."

Context:
{context}

Question:
{question}

Direct Answer:
""",
    input_variables=["context", "question"]
)


# --------------------------------
# 3. Ask Question Function
# --------------------------------

def ask_question(question, vector_db):

    # Search relevant chunks from FAISS
    docs = vector_db.similarity_search(
        question,
        k=3
    )

    # If no documents found
    if not docs:

        return {
            "answer": "I could not find this information in the uploaded document.",
            "sources": []
        }

    # Combine retrieved document text
    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Create final prompt
    final_prompt = prompt.format(
        context=context,
        question=question
    )

    # --------------------------------
    # 4. Generate Gemini Response
    # --------------------------------

    response = llm.invoke(final_prompt)

    # Extract only readable text
    if isinstance(response.content, list):

        answer = "\n".join(
            block["text"]
            for block in response.content
            if isinstance(block, dict)
            and block.get("type") == "text"
        )

    else:

        answer = str(response.content)

    # --------------------------------
    # 5. Collect Document Sources
    # --------------------------------

    sources = []

    for doc in docs:

        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "content": doc.page_content
        })

    # --------------------------------
    # 6. Return Answer and Sources
    # --------------------------------

    return {
        "answer": answer.strip(),
        "sources": sources
    }
