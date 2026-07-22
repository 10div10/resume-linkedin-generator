"""
PDF text extraction utility.
Handles digitally-native resumes (most common case). If a resume is a scanned
image PDF, pdfplumber will return empty/near-empty text -- see the OCR note
at the bottom of this file for that edge case.
"""

import pdfplumber
from io import BytesIO


def extract_text_from_pdf(file_bytes: bytes) -> str:
    """Extract raw text from a PDF's bytes, page by page."""
    text_parts = []
    with pdfplumber.open(BytesIO(file_bytes)) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)
    text = "\n".join(text_parts).strip()

    if not text:
        raise ValueError(
            "No extractable text found. This PDF may be a scanned image "
            "-- OCR would be required (see extract_text_with_ocr below)."
        )
    return text


def extract_text_with_ocr(file_bytes: bytes) -> str:
    """
    Fallback for scanned/image-only PDFs.
    Requires: pip install pytesseract pdf2image
    and the system packages: tesseract-ocr, poppler-utils
    (brew install tesseract poppler   -- on macOS)
    """
    import pytesseract
    from pdf2image import convert_from_bytes

    images = convert_from_bytes(file_bytes)
    text_parts = [pytesseract.image_to_string(img) for img in images]
    return "\n".join(text_parts).strip()
