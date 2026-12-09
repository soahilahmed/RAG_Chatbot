
from langchain_community.vectorstores import FAISS
import os


DB_PATH = "faiss_index"


# Create vector database
def create_vector_store(chunks, embeddings):

    vector_db = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )

    return vector_db


# Save vector database
def save_vector_store(vector_db):

    vector_db.save_local(DB_PATH)

    print("FAISS database saved successfully!")


# Load existing database
def load_vector_store(embeddings):

    if not os.path.exists(DB_PATH):
        return None

    vector_db = FAISS.load_local(
        DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )

    return vector_db
