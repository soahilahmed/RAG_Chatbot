
from document_loader import load_document
from text_splitter import split_documents
from embeddings import get_embedding_model

from vector_store import (
    create_vector_store,
    save_vector_store,
    load_vector_store
)


# Step 1: Load PDF
with open("test.pdf", "rb") as f:

    class UploadedFile:
        name = "test.pdf"

        def getvalue(self):
            return f.read()

    documents = load_document(UploadedFile())


# Step 2: Chunking
chunks = split_documents(documents)


# Step 3: Embeddings
embeddings = get_embedding_model()


# Step 4: Create FAISS database
vector_db = create_vector_store(
    chunks,
    embeddings
)


# Step 5: Save database
save_vector_store(vector_db)


# Step 6: Load database
loaded_db = load_vector_store(embeddings)


print("Database loaded successfully!")


# Step 7: Test semantic search
query = "What is Machine Learning?"

results = loaded_db.similarity_search(query, k=3)


for result in results:

    print("\nRetrieved Text:")
    print(result.page_content)

    print("Metadata:")
    print(result.metadata)
