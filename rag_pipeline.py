
# from dotenv import load_dotenv
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.prompts import PromptTemplate

# load_dotenv()


# # --------------------------------
# # 1. Gemini Model
# # --------------------------------

# llm = ChatGoogleGenerativeAI(
#     model="gemini-3.5-flash-lite",
#     temperature=0.3
# )


# # --------------------------------
# # 2. Prompt Template
# # --------------------------------

# prompt = PromptTemplate(
#     template="""
# You are DocuMind, a helpful document-based AI assistant.

# Answer the user's question using ONLY the provided context.

# IMPORTANT RULES:

# 1. Give a direct answer.
# 2. Do not start with "Based on the provided context".
# 3. Keep answers short and easy to understand.
# 4. For simple questions, answer in 1 to 3 sentences.
# 5. Use bullet points only when needed.
# 6. Give examples only if available in the context.
# 7. Do not repeat information.
# 8. Do not add unnecessary introductions.
# 9. Never invent information.
# 10. If the answer is not available, reply exactly:
# "I could not find this information in the uploaded document."

# Context:
# {context}

# Question:
# {question}

# Direct Answer:
# """,
#     input_variables=["context", "question"]
# )


# # --------------------------------
# # 3. Ask Question Function
# # --------------------------------

# def ask_question(question, vector_db):

#     # Search relevant chunks from FAISS
#     docs = vector_db.similarity_search(
#         question,
#         k=3
#     )

#     # If no documents found
#     if not docs:

#         return {
#             "answer": "I could not find this information in the uploaded document.",
#             "sources": []
#         }

#     # Combine retrieved document text
#     context = "\n\n".join(
#         doc.page_content for doc in docs
#     )

#     # Create final prompt
#     final_prompt = prompt.format(
#         context=context,
#         question=question
#     )

#     # --------------------------------
#     # 4. Generate Gemini Response
#     # --------------------------------

#     response = llm.invoke(final_prompt)

#     # Extract only readable text
#     if isinstance(response.content, list):

#         answer = "\n".join(
#             block["text"]
#             for block in response.content
#             if isinstance(block, dict)
#             and block.get("type") == "text"
#         )

#     else:

#         answer = str(response.content)

#     # --------------------------------
#     # 5. Collect Document Sources
#     # --------------------------------

#     sources = []

#     for doc in docs:

#         sources.append({
#             "source": doc.metadata.get("source", "Unknown"),
#             "page": doc.metadata.get("page", "Unknown"),
#             "content": doc.page_content
#         })

#     # --------------------------------
#     # 6. Return Answer and Sources
#     # --------------------------------

#     return {
#         "answer": answer.strip(),
#         "sources": sources
#     }




# from dotenv import load_dotenv
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.prompts import PromptTemplate

# load_dotenv()

import os
import streamlit as st

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Streamlit Cloud API key
try:
    if "GOOGLE_API_KEY" in st.secrets:
        os.environ["GOOGLE_API_KEY"] = st.secrets["GOOGLE_API_KEY"]
except Exception:
    pass


# --------------------------------
# 1. Gemini Model
# --------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0.3
)


# --------------------------------
# 2. Extract Gemini Response
# --------------------------------

def extract_text(response):

    content = response.content

    if isinstance(content, list):

        parts = []

        for block in content:

            if isinstance(block, dict):

                if block.get("type") == "text":
                    parts.append(block.get("text", ""))

        return "\n".join(parts).strip()

    return str(content).strip()


# --------------------------------
# 3. Convert Roman Urdu Question
# --------------------------------

def convert_search_query(question):

    search_prompt = f"""
Convert this question into a short English search query.

Understand Roman Urdu and spelling mistakes.
Keep the original meaning.
Return only the English search query.
Do not answer the question.

Question: {question}

English search query:
"""

    try:

        response = llm.invoke(search_prompt)

        return extract_text(response)

    except Exception:

        return question


# --------------------------------
# 4. Answer Prompt
# --------------------------------

answer_prompt = PromptTemplate(
    template="""
You are DocuMind, a document-based AI assistant.

Answer using ONLY the provided context.

Language rules:
- English question: answer in English.
- Roman Urdu question: answer in Roman Urdu.
- Urdu question: answer in Urdu.

Other rules:
- Give direct and simple answers.
- Keep simple answers within 1 to 3 sentences.
- Use bullet points only when needed.
- Do not repeat information.
- Do not invent information.
- If information is missing, say:
"I could not find this information in the uploaded document."

Context:
{context}

Original question:
{question}

Answer:
""",
    input_variables=["context", "question"]
)


# --------------------------------
# 5. Ask Question
# --------------------------------

def ask_question(question, vector_db):

    # Convert question for document search
    search_query = convert_search_query(question)

    # Search FAISS
    docs = vector_db.similarity_search(
        search_query,
        k=4
    )

    if not docs:

        return {
            "answer": "I could not find this information in the uploaded document.",
            "sources": []
        }

    # Combine document content
    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    # Create prompt
    final_prompt = answer_prompt.format(
        context=context,
        question=question
    )

    # Generate answer
    response = llm.invoke(final_prompt)

    answer = extract_text(response)

    # Collect sources
    sources = []

    for doc in docs:

        sources.append({
            "source": doc.metadata.get("source", "Unknown"),
            "page": doc.metadata.get("page", "Unknown"),
            "content": doc.page_content
        })

    return {
        "answer": answer,
        "sources": sources
    }


# --------------------------------
# 6. Generate AI Suggestions
# --------------------------------

def get_suggested_questions(vector_db):

    # Retrieve document content
    docs = vector_db.similarity_search(
        "main topics important concepts key information",
        k=5
    )

    if not docs:
        return []

    context = "\n\n".join(
        doc.page_content for doc in docs
    )

    suggestion_prompt = f"""
You are DocuMind AI.

Read the document and generate exactly 3 useful questions.

Rules:
- Questions must be related to document content.
- Keep questions short and clear.
- Avoid duplicate questions.
- Return only questions.
- Put each question on a separate line.
- Do not add explanations.

Document:
{context}

Questions:
"""

    try:

        response = llm.invoke(suggestion_prompt)

        text = extract_text(response)

        questions = []

        for line in text.split("\n"):

            line = line.strip()

            line = line.lstrip("0123456789.-*•) ")

            if line:

                questions.append(line)

        return questions[:3]

    except Exception as e:

        print("Suggestion Error:", e)

        return [
            "Summarize this document?",
            "What are the main topics?",
            "Explain the important concepts?"
        ]
