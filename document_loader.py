
from io import BytesIO
import csv
import json

from pypdf import PdfReader
from docx import Document as WordDocument
from openpyxl import load_workbook
from pptx import Presentation
from langchain_core.documents import Document


def load_document(file):

    file_name = file.name
    extension = file_name.lower().split(".")[-1]
    file_data = file.getvalue()

    documents = []

    # --------------------------------
    # PDF
    # --------------------------------

    if extension == "pdf":

        reader = PdfReader(BytesIO(file_data))

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_name,
                            "page": page_number
                        }
                    )
                )

    # --------------------------------
    # TXT and Markdown
    # --------------------------------

    elif extension in ["txt", "md"]:

        text = file_data.decode("utf-8", errors="replace")

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_name,
                    "page": 1
                }
            )
        )

    # --------------------------------
    # Word DOCX
    # --------------------------------

    elif extension == "docx":

        word_file = WordDocument(BytesIO(file_data))

        content = []

        # Read paragraphs
        for paragraph in word_file.paragraphs:

            if paragraph.text.strip():
                content.append(paragraph.text)

        # Read tables
        for table in word_file.tables:

            for row in table.rows:

                row_text = " | ".join(
                    cell.text.strip() for cell in row.cells
                )

                if row_text.strip():
                    content.append(row_text)

        text = "\n".join(content)

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_name,
                    "page": 1
                }
            )
        )

    # --------------------------------
    # Excel XLSX
    # --------------------------------

    elif extension == "xlsx":

        workbook = load_workbook(
            BytesIO(file_data),
            read_only=True,
            data_only=True
        )

        for sheet in workbook.worksheets:

            rows = []

            for row in sheet.iter_rows(values_only=True):

                values = [
                    str(value)
                    for value in row
                    if value is not None
                ]

                if values:
                    rows.append(" | ".join(values))

            text = "\n".join(rows)

            if text.strip():

                documents.append(
                    Document(
                        page_content=(
                            f"Sheet: {sheet.title}\n{text}"
                        ),
                        metadata={
                            "source": file_name,
                            "page": sheet.title
                        }
                    )
                )

        workbook.close()

    # --------------------------------
    # Old Excel XLS
    # --------------------------------

    elif extension == "xls":

        import pandas as pd

        sheets = pd.read_excel(
            BytesIO(file_data),
            sheet_name=None,
            header=None
        )

        for sheet_name, dataframe in sheets.items():

            text = dataframe.fillna("").to_string(
                index=False,
                header=False
            )

            if text.strip():

                documents.append(
                    Document(
                        page_content=(
                            f"Sheet: {sheet_name}\n{text}"
                        ),
                        metadata={
                            "source": file_name,
                            "page": sheet_name
                        }
                    )
                )

    # --------------------------------
    # CSV
    # --------------------------------

    elif extension == "csv":

        text = file_data.decode(
            "utf-8-sig",
            errors="replace"
        )

        rows = list(csv.reader(text.splitlines()))

        content = "\n".join(
            " | ".join(row) for row in rows
        )

        documents.append(
            Document(
                page_content=content,
                metadata={
                    "source": file_name,
                    "page": 1
                }
            )
        )

    # --------------------------------
    # PowerPoint PPTX
    # --------------------------------

    elif extension == "pptx":

        presentation = Presentation(BytesIO(file_data))

        for slide_number, slide in enumerate(
            presentation.slides,
            start=1
        ):

            slide_text = []

            for shape in slide.shapes:

                if hasattr(shape, "text") and shape.text.strip():
                    slide_text.append(shape.text)

                # Read table content
                if shape.has_table:

                    for row in shape.table.rows:

                        row_text = " | ".join(
                            cell.text for cell in row.cells
                        )

                        slide_text.append(row_text)

            text = "\n".join(slide_text)

            if text.strip():

                documents.append(
                    Document(
                        page_content=text,
                        metadata={
                            "source": file_name,
                            "page": slide_number
                        }
                    )
                )

    # --------------------------------
    # JSON
    # --------------------------------

    elif extension == "json":

        data = json.loads(
            file_data.decode("utf-8-sig")
        )

        text = json.dumps(
            data,
            indent=2,
            ensure_ascii=False
        )

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source": file_name,
                    "page": 1
                }
            )
        )

    else:

        raise ValueError(
            f"Unsupported file format: .{extension}"
        )

    # Check extracted content
    documents = [
        doc for doc in documents
        if doc.page_content.strip()
    ]

    if not documents:

        raise ValueError(
            "No readable text found in this file."
        )

    return documents
