
from document_loader import load_document
from text_splitter import split_documents

with open("test.pdf", "rb") as f:
    class UploadedFile:
        name = "test.pdf"

        def getvalue(self):
            return f.read()

    uploaded_file = UploadedFile()

    documents = load_document(uploaded_file)

chunks = split_documents(documents)

print("Total Chunks:", len(chunks))

for i, chunk in enumerate(chunks):
    print(f"\nChunk {i+1}:")
    print(chunk.page_content[:200])
    print("Metadata:", chunk.metadata)
