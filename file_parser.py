from typing import Optional
from io import BytesIO

import PyPDF2
from docx import Document


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract text from a PDF file."""
    pdf_reader = PyPDF2.PdfReader(BytesIO(file_bytes))
    text = ""
    for page in pdf_reader.pages:
        text += page.extract_text() + "\n"
    return text.strip()


def extract_text_from_docx(file_bytes: bytes) -> str:
    """Extract text from a Word document (.docx)."""
    doc = Document(BytesIO(file_bytes))
    text = ""
    for paragraph in doc.paragraphs:
        text += paragraph.text + "\n"
    return text.strip()


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Extract text from a plain text file."""
    return file_bytes.decode("utf-8").strip()


def extract_text_from_file(file_bytes: bytes, file_name: str) -> Optional[str]:
    """Extract text from a file based on its extension."""
    file_name_lower = file_name.lower()
    
    if file_name_lower.endswith(".pdf"):
        return extract_text_from_pdf(file_bytes)
    elif file_name_lower.endswith(".docx"):
        return extract_text_from_docx(file_bytes)
    elif file_name_lower.endswith(".txt"):
        return extract_text_from_txt(file_bytes)
    else:
        return None
