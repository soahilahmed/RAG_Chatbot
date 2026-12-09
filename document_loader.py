
from pypdf import PdfReader
from langchain_core.documents import Document
from io import BytesIO


def load_document(uploaded_file):

    file_name = uploaded_file.name

    documents = []

    # PDF file loading
    if file_name.lower().endswith(".pdf"):

        pdf = PdfReader(BytesIO(uploaded_file.getvalue()))

        for page_number, page in enumerate(pdf.pages):

            text = page.extract_text() or ""

            if text.strip():

                doc = Document(
                    page_content=text,
                    metadata={
                        "source": file_name,
                        "page": page_number + 1
                    }
                )

                documents.append(doc)

    # TXT file loading
    elif file_name.lower().endswith(".txt"):

        text = uploaded_file.getvalue().decode("utf-8")

        doc = Document(
            page_content=text,
            metadata={
                "source": file_name,
                "page": 1
            }
        )

        documents.append(doc)

    else:
        raise ValueError("Only PDF and TXT files are supported.")

    if not documents:
        raise ValueError("No readable text found in document.")

    return documents
