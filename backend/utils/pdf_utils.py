import fitz  # PyMuPDF


def extract_pages_text(pdf_path: str):
    doc = fitz.open(pdf_path)
    try:
        for i, page in enumerate(doc):
            # 'text' gives readable paragraphs with newlines
            text = page.get_text("text")
            yield i+1, text
    finally:
        doc.close()
